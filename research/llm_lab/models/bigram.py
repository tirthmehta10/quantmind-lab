"""
A bigram next-token prediction model: the smallest real language model.

"Bigram" means the prediction for the next token depends only on the current
token. Given "AAP" it looks only at "P" to guess what comes next. That is a
deliberate limitation: Phase 2 adds self-attention so each position can look
back at all the earlier ones. The two pieces built here (token embedding and
output head) are reused unchanged by the transformer.

Shapes, with B = batch size, T = sequence length (block size),
V = vocabulary size, D = embedding size:

    idx      (B, T)       integer token ids
      | token_embedding: look up row idx[b, t] of a (V, D) table
    x        (B, T, D)    one learned vector per token
      | lm_head: x @ W + b, with W (D, V) and b (V,)
    logits   (B, T, V)    an unnormalised score for every possible next token

    softmax over the last axis turns logits into probabilities:
        p[b, t, v] = exp(logits[b, t, v]) / sum_j exp(logits[b, t, j])

    loss = mean over all B*T positions of  -log p[b, t, target[b, t]]
         (cross-entropy: small when the model gives the true next token a
          high probability; log(V) when it guesses uniformly)

Parameters: V*D (embedding) + D*V + V (head).
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class BigramLanguageModel(nn.Module):
    def __init__(self, vocab_size: int, embed_dim: int = 32) -> None:
        super().__init__()
        self.vocab_size = vocab_size
        self.embed_dim = embed_dim
        self.token_embedding = nn.Embedding(vocab_size, embed_dim)  # (V, D)
        self.lm_head = nn.Linear(embed_dim, vocab_size)             # W (D, V), b (V,)

    def forward(
        self, idx: torch.Tensor, targets: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """
        idx:     (B, T) token ids
        targets: (B, T) the token that actually came next at each position
        returns  logits (B, T, V), and the scalar loss when targets are given
        """
        x = self.token_embedding(idx)      # (B, T, D)
        logits = self.lm_head(x)           # (B, T, V)

        loss = None
        if targets is not None:
            B, T, V = logits.shape
            # cross_entropy wants (N, V) scores and (N,) class ids, so flatten
            # the batch and time axes into one axis of N = B*T predictions.
            loss = F.cross_entropy(logits.view(B * T, V), targets.view(B * T))
        return logits, loss

    @torch.no_grad()
    def generate(
        self,
        idx: torch.Tensor,
        max_new_tokens: int,
        temperature: float = 1.0,
        generator: torch.Generator | None = None,
    ) -> torch.Tensor:
        """
        Extend each row of idx (B, T) by max_new_tokens sampled tokens.

        Each step: score the last position, turn scores into probabilities,
        draw one token, append it, repeat. Temperature < 1 sharpens the
        distribution (safer, more repetitive); > 1 flattens it (more random).
        """
        if temperature <= 0:
            raise ValueError("temperature must be positive")
        for _ in range(max_new_tokens):
            logits, _ = self(idx[:, -1:])                 # (B, 1, V): only the last token matters
            probs = F.softmax(logits[:, -1, :] / temperature, dim=-1)  # (B, V)
            next_id = torch.multinomial(probs, num_samples=1, generator=generator)  # (B, 1)
            idx = torch.cat([idx, next_id], dim=1)        # (B, T+1)
        return idx

    def num_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())
