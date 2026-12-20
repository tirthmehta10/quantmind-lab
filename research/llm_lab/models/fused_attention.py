"""
The attention of models/attention.py, computed by PyTorch's fused kernel.

Phase 3.6 option for long contexts (GPTConfig(attention="sdpa")). The
hand-written heads stay the default and the version to learn from; this file
exists so that the long-context measurements in
docs/evaluation/CONTEXT_WINDOW_EXPLAINED.md can compare the two on the same
weights. Same parameters, same names (heads.<i>.query/key/value, proj), so a
model trained with one loads into the other.

What changes is how the work is done:

    hand-written   per head: scores = q k^T / sqrt(hs)       (B, T, T)
                             mask with a stored (T_max, T_max) buffer
                             softmax, dropout, weights v
    fused          all heads at once: F.scaled_dot_product_attention(q, k, v,
                   is_causal=True) on (B, H, T, hs); the causal mask is
                   implied, so no buffer, and the backend may avoid keeping
                   the (T, T) matrix at all

Shapes: x (B, T, D) -> q, k, v (B, H, T, hs) -> out (B, H, T, hs) -> (B, T, D).
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

from research.llm_lab.models.attention import MultiHeadAttention, rotate


class FusedMultiHeadAttention(MultiHeadAttention):
    """MultiHeadAttention's weights, PyTorch's fused causal attention."""

    def __init__(self, n_embd: int, n_head: int, block_size: int, dropout: float = 0.0, rope: bool = False) -> None:
        super().__init__(n_embd, n_head, block_size, dropout, rope=rope, mask=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, D = x.shape
        H, hs = self.n_head, self.head_size
        split = lambda w: (x @ w.T).view(B, T, H, hs).transpose(1, 2)                   # (B, T, D) -> (B, H, T, hs)
        q = split(torch.cat([h.query.weight for h in self.heads]))                       # the heads' own weights, stacked: (D, D)
        k = split(torch.cat([h.key.weight for h in self.heads]))
        v = split(torch.cat([h.value.weight for h in self.heads]))
        if self.rope:
            cos, sin = self.heads[0].rope_cos[:T], self.heads[0].rope_sin[:T]
            q, k = rotate(q, cos, sin), rotate(k, cos, sin)
        out = F.scaled_dot_product_attention(q, k, v, is_causal=True, dropout_p=self.p if self.training else 0.0)  # (B, H, T, hs)
        return self.dropout(self.proj(out.transpose(1, 2).reshape(B, T, D)))             # (B, T, D)
