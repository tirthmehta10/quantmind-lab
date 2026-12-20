"""
QuantMind Nano GPT: a decoder-only transformer built from the pieces in
attention.py plus positional embeddings, a feed-forward network, layer norm
and residual connections.

    idx (B, T) token ids
      │ token embedding (V, D)        what each character is
      │ + position embedding (T_max, D)   where it is
      ▼ dropout
    x (B, T, D)
      │ ┌─────────────── Block × L ───────────────┐
      │ │ x = x + Attention(LayerNorm(x))          │  tokens exchange information
      │ │ x = x + FeedForward(LayerNorm(x))        │  each token thinks on its own
      │ └──────────────────────────────────────────┘
      ▼ final LayerNorm
      ▼ lm_head (D -> V)
    logits (B, T, V)   → cross-entropy against the next character, as in Phase 1

The embedding + lm_head pair is exactly the Phase 1 bigram model. A GPT with
zero blocks and no position embedding *is* that bigram model; the blocks are
what let a prediction depend on more than one character.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.utils.checkpoint

from research.llm_lab.models.attention import MultiHeadAttention
from research.llm_lab.models.fused_attention import FusedMultiHeadAttention


@dataclass
class GPTConfig:
    vocab_size: int = 65
    block_size: int = 64      # context length: the most characters it can look back over
    n_embd: int = 128         # D: width of every token vector
    n_head: int = 4           # H: attention heads per block (head size = D / H)
    n_layer: int = 4          # L: transformer blocks
    ff_dim: int = 512         # hidden width of the feed-forward network (4 × D is standard)
    dropout: float = 0.1
    # Phase 3.6 options for long contexts. The defaults are the original model, so every saved checkpoint still loads.
    attention: str = "manual"     # manual: the hand-written heads | sdpa: the same weights through F.scaled_dot_product_attention
    position: str = "learned"     # learned: a (block_size, D) table | rope: rotary embeddings in q and k, no table
    tie_weights: bool = False     # lm_head shares the token embedding's (V, D) matrix: V x D fewer parameters
    checkpoint: bool = False      # recompute each block's activations in the backward pass: less memory, more time


class FeedForward(nn.Module):
    """Per-token two-layer MLP: D -> ff_dim -> D with a GELU in between."""

    def __init__(self, n_embd: int, ff_dim: int, dropout: float) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_embd, ff_dim),   # (B, T, D)  -> (B, T, ff)
            nn.GELU(),                   # smooth non-linearity; without it two Linears collapse into one
            nn.Linear(ff_dim, n_embd),   # (B, T, ff) -> (B, T, D)
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class Block(nn.Module):
    """Pre-norm transformer block: communicate (attention), then compute (MLP)."""

    def __init__(self, cfg: GPTConfig) -> None:
        super().__init__()
        self.ln1 = nn.LayerNorm(cfg.n_embd)
        attention = FusedMultiHeadAttention if cfg.attention == "sdpa" else MultiHeadAttention
        self.attn = attention(cfg.n_embd, cfg.n_head, cfg.block_size, cfg.dropout, rope=cfg.position == "rope")
        self.ln2 = nn.LayerNorm(cfg.n_embd)
        self.ffwd = FeedForward(cfg.n_embd, cfg.ff_dim, cfg.dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Residual connections: each sub-layer *adds* a correction to x rather
        # than replacing it, so the gradient has a direct path back to the input.
        x = x + self.attn(self.ln1(x))    # (B, T, D)
        x = x + self.ffwd(self.ln2(x))    # (B, T, D)
        return x


def _compatible_state(module, state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys, error_msgs) -> None:
    """
    Runs before load_state_dict copies anything (Phase 3.6).

    1. Hand-written and fused attention share every weight; only the causal
       mask buffers differ (the fused kernel needs none). A state saved by one
       loads into the other: masks the model does not keep are dropped, and a
       state with no masks at all gets the model's own (they are fixed, never
       trained). A state with SOME masks missing is left alone, so the usual
       "missing key" error still fires.
    2. A tied model keeps one matrix for token_embedding and lm_head. Loading
       a state where the two differ would silently keep whichever came last,
       so it is refused.
    """
    own = {name for name, _ in module.named_buffers() if name.endswith(".mask")}
    given = [key for key in state_dict if key.startswith(prefix) and key.endswith(".mask")]
    for key in given:
        if key[len(prefix):] not in own:
            del state_dict[key]
    if own and not given:
        buffers = dict(module.named_buffers())
        for name in own:
            state_dict[prefix + name] = buffers[name]
    if module.cfg.tie_weights:
        emb, head = state_dict.get(prefix + "token_embedding.weight"), state_dict.get(prefix + "lm_head.weight")
        if emb is not None and head is not None and not torch.equal(emb, head):
            error_msgs.append("this model ties lm_head to the token embedding, but the state holds two different matrices")


class QuantMindNanoGPT(nn.Module):
    def __init__(self, cfg: GPTConfig) -> None:
        super().__init__()
        if cfg.attention not in ("manual", "sdpa") or cfg.position not in ("learned", "rope"):
            raise ValueError(f"unknown attention {cfg.attention!r} or position {cfg.position!r}")
        self.cfg = cfg
        self.token_embedding = nn.Embedding(cfg.vocab_size, cfg.n_embd)      # (V, D)
        if cfg.position == "learned":
            self.position_embedding = nn.Embedding(cfg.block_size, cfg.n_embd)   # (T_max, D)
        self.drop = nn.Dropout(cfg.dropout)
        self.blocks = nn.ModuleList(Block(cfg) for _ in range(cfg.n_layer))
        self.ln_f = nn.LayerNorm(cfg.n_embd)
        self.lm_head = nn.Linear(cfg.n_embd, cfg.vocab_size)                 # (D -> V)
        self.apply(self._init_weights)
        if cfg.tie_weights:
            self.lm_head.weight = self.token_embedding.weight                # one (V, D) matrix to read tokens in and to score them out
        self.register_load_state_dict_pre_hook(_compatible_state)

    @staticmethod
    def _init_weights(module: nn.Module) -> None:
        # Small random weights (std 0.02) and zero biases, as in GPT-2. With
        # them the initial logits are near zero, softmax is near uniform, and
        # the step-0 loss is close to ln(V) = 4.17, the "knows nothing" value.
        if isinstance(module, (nn.Linear, nn.Embedding)):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
        if isinstance(module, nn.Linear) and module.bias is not None:
            nn.init.zeros_(module.bias)

    def forward(
        self, idx: torch.Tensor, targets: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        B, T = idx.shape
        if T > self.cfg.block_size:
            raise ValueError(f"sequence length {T} exceeds block_size {self.cfg.block_size}")
        x = self.token_embedding(idx)                              # (B, T, D)
        if self.cfg.position == "learned":
            positions = torch.arange(T, device=idx.device)         # (T,) = 0, 1, ..., T-1
            x = x + self.position_embedding(positions)             # (B, T, D) + (T, D) broadcasts
        x = self.drop(x)
        for block in self.blocks:
            if self.cfg.checkpoint and self.training:
                x = torch.utils.checkpoint.checkpoint(block, x, use_reentrant=False)   # recomputed in the backward pass
            else:
                x = block(x)                                       # (B, T, D)
        logits = self.lm_head(self.ln_f(x))                        # (B, T, V)

        loss = None
        if targets is not None:
            loss = F.cross_entropy(logits.view(B * T, -1), targets.view(B * T))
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

        Each step feeds the most recent block_size tokens, reads the prediction
        at the LAST position only, samples one token and appends it. Dropout is
        switched off while sampling (and the previous mode restored after), so
        a model that is mid-training still samples from its real prediction.
        """
        if temperature <= 0:
            raise ValueError("temperature must be positive")
        was_training = self.training
        self.eval()
        for _ in range(max_new_tokens):
            context = idx[:, -self.cfg.block_size:]               # never feed more than block_size
            logits, _ = self(context)                             # (B, t, V)
            probs = F.softmax(logits[:, -1, :] / temperature, dim=-1)  # (B, V): only the last position
            next_id = torch.multinomial(probs, 1, generator=generator)  # (B, 1)
            idx = torch.cat([idx, next_id], dim=1)
        self.train(was_training)
        return idx

    def num_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def config_dict(self) -> dict:
        return asdict(self.cfg)


def expected_parameter_count(cfg: GPTConfig) -> dict[str, int]:
    """The parameter count written out by hand, piece by piece (tested against the model)."""
    V, D, T, L, F_ = cfg.vocab_size, cfg.n_embd, cfg.block_size, cfg.n_layer, cfg.ff_dim
    per_block = {
        "ln1 (gain + bias)": 2 * D,
        "attention q, k, v (no bias)": 3 * D * D,
        "attention output projection": D * D + D,
        "ln2 (gain + bias)": 2 * D,
        "feed-forward D->ff": D * F_ + F_,
        "feed-forward ff->D": F_ * D + D,
    }
    parts = {
        "token embedding": V * D,
        "position embedding": T * D if cfg.position == "learned" else 0,       # rotary embeddings have no parameters
        f"{L} blocks × {sum(per_block.values()):,}": L * sum(per_block.values()),
        "final layer norm": 2 * D,
        "lm_head": (0 if cfg.tie_weights else D * V) + V,                       # tied: only the bias is its own
    }
    parts["total"] = sum(parts.values())
    return {"per_block": per_block, **parts}
