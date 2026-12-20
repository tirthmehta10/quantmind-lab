"""
Causal self-attention, written out by hand (no nn.MultiheadAttention, no
F.scaled_dot_product_attention) so every step is visible.

Why attention exists
--------------------
The Phase 1 bigram model predicts from the current character only. Attention
lets every position look back at all earlier positions and pull in whatever
information is useful, with the model learning *where* to look.

Shapes (B batch, T time, D = n_embd model width, hs = head size, H heads):

    x          (B, T, D)
    q = x Wq   (B, T, hs)     "what am I looking for?"
    k = x Wk   (B, T, hs)     "what do I contain?"
    v = x Wv   (B, T, hs)     "what do I hand over if chosen?"
    scores = q kᵀ / √hs        (B, T, T)   scores[b, i, j]: how much position i wants j
    mask out j > i             (future positions get -inf)
    weights = softmax(scores)  (B, T, T)   each row sums to 1
    out = weights v            (B, T, hs)  weighted average of the chosen values

Multi-head: H heads with hs = D / H run side by side, their outputs are
concatenated back to (B, T, D), then mixed by an output projection.

Two options added in Phase 3.6 for long contexts (both off by default, so
the original model is unchanged and every saved checkpoint still loads):

  fused        models/fused_attention.py: the same weights, all heads in one
               call to PyTorch's fused kernel, kept out of this file so that
               this file stays written out by hand. No (T, T) mask buffer per
               head: at T = 2,048 the version here keeps 4 M floats (16 MB)
               of mask in EVERY head of EVERY layer, and materialises a
               (B, T, T) score matrix per head.
  rope=True    rotary position embeddings (Su et al., 2021): q and k are
               rotated by an angle that grows with the position, so q_i . k_j
               depends on i - j only. Pair (x_2m, x_2m+1) at position p:
                   theta_m = 10000^(-2m / hs)
                   x_2m'   = x_2m cos(p theta_m) - x_2m+1 sin(p theta_m)
                   x_2m+1' = x_2m sin(p theta_m) + x_2m+1 cos(p theta_m)
               The model then needs no learned table of positions.
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


def rope_tables(block_size: int, head_size: int, base: float = 10000.0) -> tuple[torch.Tensor, torch.Tensor]:
    """cos and sin of p * theta_m for every position p < block_size and pair m < head_size / 2: (T_max, hs / 2) each."""
    if head_size % 2:
        raise ValueError("rotary embeddings need an even head size")
    theta = base ** (-torch.arange(0, head_size, 2, dtype=torch.float32) / head_size)      # (hs/2,)
    angles = torch.arange(block_size, dtype=torch.float32)[:, None] * theta[None, :]       # (T_max, hs/2)
    return angles.cos(), angles.sin()


def rotate(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """Rotate each pair of features of x (..., T, hs) by its position's angle. cos, sin: (T, hs/2)."""
    even, odd = x[..., 0::2], x[..., 1::2]                                                   # (..., T, hs/2) each
    out = torch.stack((even * cos - odd * sin, even * sin + odd * cos), dim=-1)              # (..., T, hs/2, 2)
    return out.flatten(-2)                                                                   # (..., T, hs)


class Head(nn.Module):
    """One head of causal self-attention."""

    def __init__(self, n_embd: int, head_size: int, block_size: int, dropout: float = 0.0, rope: bool = False,
                 mask: bool = True) -> None:
        super().__init__()
        self.head_size = head_size
        # Three learned projections, (D -> hs) each, without biases (as in
        # nanoGPT-style models). What each bias would have done:
        #   key bias b:    adds q_i·b to every score in row i; softmax ignores a
        #                  constant added to a whole row, so it changes nothing.
        #   query bias b:  adds b·k_j, a fixed preference for certain keys that
        #                  does not depend on who is asking. Not redundant, just
        #                  a small capacity we leave out.
        #   value bias b:  every output gets the same +b (weights sum to 1), which
        #                  the output projection's own bias already provides.
        self.query = nn.Linear(n_embd, head_size, bias=False)
        self.key = nn.Linear(n_embd, head_size, bias=False)
        self.value = nn.Linear(n_embd, head_size, bias=False)
        # Lower-triangular ones: mask[i, j] = 1 when j <= i (allowed to look).
        # A buffer, not a parameter: moves with .to(device), is never trained.
        if mask:                                              # the fused path needs none (Phase 3.6)
            self.register_buffer("mask", torch.tril(torch.ones(block_size, block_size)))
        self.rope = rope
        if rope:                                              # not saved: recomputed from the sizes
            cos, sin = rope_tables(block_size, head_size)
            self.register_buffer("rope_cos", cos, persistent=False)
            self.register_buffer("rope_sin", sin, persistent=False)
        self.dropout = nn.Dropout(dropout)
        self.last_weights: torch.Tensor | None = None  # for inspection / demos

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, _ = x.shape
        q = self.query(x)                                     # (B, T, hs)
        k = self.key(x)                                       # (B, T, hs)
        v = self.value(x)                                     # (B, T, hs)
        if self.rope:                                         # rotate q and k by their positions (Phase 3.6 option)
            q, k = rotate(q, self.rope_cos[:T], self.rope_sin[:T]), rotate(k, self.rope_cos[:T], self.rope_sin[:T])

        scores = q @ k.transpose(-2, -1)                      # (B, T, hs) @ (B, hs, T) -> (B, T, T)
        scores = scores / math.sqrt(self.head_size)           # keep variance ~1 so softmax isn't saturated
        scores = scores.masked_fill(self.mask[:T, :T] == 0, float("-inf"))  # hide the future
        weights = F.softmax(scores, dim=-1)                   # (B, T, T); each row sums to 1
        self.last_weights = weights.detach()
        weights = self.dropout(weights)                       # randomly drop some links while training
        return weights @ v                                    # (B, T, T) @ (B, T, hs) -> (B, T, hs)


class MultiHeadAttention(nn.Module):
    """H heads in parallel, concatenated, then an output projection D -> D."""

    def __init__(self, n_embd: int, n_head: int, block_size: int, dropout: float = 0.0, rope: bool = False,
                 mask: bool = True) -> None:
        super().__init__()
        if n_embd % n_head != 0:
            raise ValueError(f"n_embd ({n_embd}) must be divisible by n_head ({n_head})")
        head_size = n_embd // n_head
        self.rope, self.n_head, self.head_size, self.p = rope, n_head, head_size, dropout
        self.heads = nn.ModuleList(Head(n_embd, head_size, block_size, dropout, rope=rope, mask=mask) for _ in range(n_head))
        self.proj = nn.Linear(n_embd, n_embd)   # mixes what the different heads found
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = torch.cat([head(x) for head in self.heads], dim=-1)  # H × (B, T, hs) -> (B, T, D)
        return self.dropout(self.proj(out))                        # (B, T, D)
