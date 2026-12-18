"""
Measuring a language model on a corpus: bits per byte, error bars, copying.

BITS PER BYTE. Phase 2 compared models by loss in nats per token. That only
works when every model uses the same tokens. A byte model spreads the word
" revenue" over 8 predictions and a BPE model makes 1, so the byte model's
loss per token is far lower and the comparison means nothing. The fix is to
divide by something that does not depend on the tokenizer, the size of the
text in bytes:

    bits per byte = (sum over all tokens of -ln p(token | context)) / (ln 2 * bytes of text)

It is the size, in bits, that the model would compress one byte of the text
to. 8.0 is "no model" (every byte equally likely); zip-style compressors reach
about 2 to 3 on English; good language models go below 1. Lower is better, and
two models with different tokenizers can be compared directly as long as they
are scored on the same text. Example: 1,000 bytes that a BPE model encodes as
250 tokens at 2.77 nats per token cost 250 * 2.77 / 0.693 = 1,000 bits, so
1.00 bit per byte; a byte model needs a loss of 0.693 nats per token to match.

EVERY TOKEN ONCE. The stream is [EOT] chunk [EOT] chunk [EOT] ...; each token
after the first is predicted exactly once from the tokens before it. The
model sees at most T tokens, so the stream is covered by overlapping windows:
the first window scores all of its T targets, each later window moves on by
`stride` and scores only its last `stride` targets, which therefore have at
least T - stride tokens of context. (Scoring separate, non-overlapping
windows instead would make every model look worse than it is, because the
first tokens of each window would be predicted from almost nothing.)

ERROR BARS. Chunks of one company resemble each other, so the unit that is
resampled is the COMPANY, not the chunk or the token: draw companies with
replacement, recompute bits per byte, repeat, and report the middle 95%.
Treating 500 chunks from 60 companies as 500 independent measurements would
give error bars several times too narrow. Two models scored on the same text
are compared with the same draws ("paired"), which cancels the part of the
noise they share: some companies are simply harder for every model.

COPYING. A 10-K is full of sentences that other 10-Ks also contain, so even
text the model has never seen overlaps with its training text. The copy rate
of a text is the share of its 50-byte windows that occur somewhere in the
training text. It is read against that natural rate: a model whose samples
copy far more than real unseen filings do is reciting, not writing.

Shapes: n tokens in a stream segment, T context length, b windows per batch,
K chunks, V vocabulary size.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F

LN2 = math.log(2)


# ----------------------------------------------------------- token losses
def window_plan(n: int, block_size: int, stride: int) -> tuple[np.ndarray, np.ndarray, int]:
    """
    Windows that score each target position 1 .. n-1 exactly once.

    Returns (starts, first, T). Window k reads inputs at positions
    starts[k] .. starts[k]+T-1, predicts positions starts[k]+1 .. starts[k]+T,
    and is scored only from position first[k] on.
    """
    if n < 2:
        raise ValueError("need at least two tokens: one to condition on and one to predict")
    T = min(block_size, n - 1)
    if not 1 <= stride <= T:
        raise ValueError("stride must be between 1 and the window length")
    starts, first, last = [0], [1], T
    while last < n - 1:
        new_last = min(last + stride, n - 1)
        starts.append(new_last - T)
        first.append(last + 1)
        last = new_last
    return np.asarray(starts, dtype=np.int64), np.asarray(first, dtype=np.int64), T


@torch.no_grad()
def gpt_token_nll(model, segment: np.ndarray, block_size: int, stride: int | None = None, batch_size: int = 64,
                  device: str | torch.device = "cpu") -> np.ndarray:
    """
    nll[j] = -ln P(segment[j] | up to block_size tokens before it), j = 1 .. n-1; nll[0] = 0.
    segment: (n,) token ids.  Returns (n,) float64. The model is left in eval mode.
    """
    model.eval()
    n = len(segment)
    starts, first, T = window_plan(n, block_size, stride or max(1, min(block_size, n - 1) // 2))
    nll = np.zeros(n, dtype=np.float64)
    offsets = np.arange(T)                                         # (T,)
    for i in range(0, len(starts), batch_size):
        idx = starts[i:i + batch_size, None] + offsets             # (b, T) input positions
        x = torch.from_numpy(segment[idx].astype(np.int64)).to(device)          # (b, T)
        y = torch.from_numpy(segment[idx + 1].astype(np.int64)).to(device)      # (b, T) the token after each input
        logits, _ = model(x)                                       # (b, T, V)
        loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), y.reshape(-1), reduction="none")
        loss = loss.reshape(idx.shape).cpu().numpy().astype(np.float64)         # (b, T)
        keep = (idx + 1) >= first[i:i + batch_size, None]          # (b, T): targets this window is responsible for
        nll[(idx + 1)[keep]] = loss[keep]
    return nll


def ngram_token_nll(model, segment: np.ndarray, order: int | None = None, discount: float | None = None) -> np.ndarray:
    """The same quantity for an n-gram model (models/ngram_sparse.py). Returns (n,) with nll[0] = 0."""
    nll = np.zeros(len(segment), dtype=np.float64)
    nll[1:] = -model.log_probs(np.asarray(segment, dtype=np.int64), order, discount)
    return nll


def uniform_token_nll(vocab_size: int):
    """The model that knows nothing: every token costs ln V."""
    def score(segment: np.ndarray) -> np.ndarray:
        nll = np.full(len(segment), math.log(vocab_size))
        nll[0] = 0.0
        return nll
    return score


# ------------------------------------------------------------------ scores
@dataclass
class Score:
    """Per-chunk totals for one model on one view of a split. All arrays are (K,)."""
    chunk_nll: np.ndarray          # nats: sum of -ln p over the chunk's tokens (its closing EOT included)
    chunk_tokens: np.ndarray
    chunk_bytes: np.ndarray
    chunk_cik: np.ndarray

    @property
    def bits_per_byte(self) -> float:
        return float(self.chunk_nll.sum() / (LN2 * self.chunk_bytes.sum()))

    @property
    def loss_per_token(self) -> float:
        return float(self.chunk_nll.sum() / self.chunk_tokens.sum())

    def by_company(self) -> tuple[np.ndarray, np.ndarray]:
        """(nats, bytes) summed per company: the units the bootstrap resamples."""
        _, inverse = np.unique(self.chunk_cik, return_inverse=True)
        return np.bincount(inverse, weights=self.chunk_nll), np.bincount(inverse, weights=self.chunk_bytes)

    def subset(self, keep: np.ndarray) -> "Score":
        """The same score on some of the chunks only. keep: (K,) bool."""
        return Score(self.chunk_nll[keep], self.chunk_tokens[keep], self.chunk_bytes[keep], self.chunk_cik[keep])

    def summary(self, draws: int = 2000, seed: int = 0) -> dict:
        low, high = bootstrap_interval(self, draws, seed)
        return {"bits_per_byte": round(self.bits_per_byte, 4), "ci95": [round(low, 4), round(high, 4)],
                "loss_per_token": round(self.loss_per_token, 4), "tokens": int(self.chunk_tokens.sum()),
                "bytes": int(self.chunk_bytes.sum()), "chunks": len(self.chunk_nll),
                "companies": len(np.unique(self.chunk_cik))}


def score_stream(view, token_nll) -> Score:
    """
    Score every chunk of a TokenStream view. token_nll(segment) -> (n,) is one
    of the functions above with its model filled in.
    """
    sums = []
    for shard, segment in zip(np.unique(view.chunk_shard), view.segments()):
        nll = token_nll(segment)                                   # (n,)
        counts = view.chunk_tokens[view.chunk_shard == shard]
        edges = np.concatenate([[1], 1 + np.cumsum(counts)])       # chunk k is positions edges[k] .. edges[k+1]-1
        if edges[-1] != len(nll):
            raise ValueError("the chunk index does not match the token file")
        sums.append(np.add.reduceat(nll, edges[:-1]))
    return Score(np.concatenate(sums), view.chunk_tokens.copy(), view.chunk_bytes.copy(), view.chunk_cik.copy())


def _draws(n_companies: int, draws: int, seed: int) -> np.ndarray:
    return np.random.default_rng(seed).integers(0, n_companies, size=(draws, n_companies))


def bootstrap_interval(score: Score, draws: int = 2000, seed: int = 0) -> tuple[float, float]:
    """95% interval for bits per byte, resampling companies with replacement."""
    nats, size = score.by_company()
    idx = _draws(len(nats), draws, seed)                            # (draws, companies)
    values = nats[idx].sum(axis=1) / (LN2 * size[idx].sum(axis=1))
    low, high = np.percentile(values, [2.5, 97.5])
    return float(low), float(high)


def paired_difference(a: Score, b: Score, draws: int = 2000, seed: int = 0) -> dict:
    """
    bits per byte of a minus b on the SAME text, with a 95% interval from the
    same company draws for both. An interval that excludes 0 means the
    difference is larger than the company-to-company noise.
    """
    if not (np.array_equal(a.chunk_bytes, b.chunk_bytes) and np.array_equal(a.chunk_cik, b.chunk_cik)):
        raise ValueError("the two scores are not on the same chunks")
    nats_a, size = a.by_company()
    nats_b, _ = b.by_company()
    idx = _draws(len(size), draws, seed)
    values = (nats_a[idx].sum(axis=1) - nats_b[idx].sum(axis=1)) / (LN2 * size[idx].sum(axis=1))
    low, high = np.percentile(values, [2.5, 97.5])
    return {"difference": round(a.bits_per_byte - b.bits_per_byte, 4), "ci95": [round(float(low), 4), round(float(high), 4)],
            "a_better": bool(high < 0), "b_better": bool(low > 0)}


# ----------------------------------------------------------------- copying
def to_symbols(tokenizer, ids) -> np.ndarray:
    """Token ids -> the bytes they stand for, as numbers 0..255, with 256 for an end-of-text marker. (n_bytes,) uint16"""
    n = len(tokenizer.token_bytes)
    parts = [np.frombuffer(tokenizer.token_bytes[i], dtype=np.uint8).astype(np.uint16) if i < n
             else np.array([256], dtype=np.uint16) for i in ids]
    return np.concatenate(parts) if parts else np.empty(0, dtype=np.uint16)


def window_hashes(symbols: np.ndarray, width: int = 50, boundary: int | None = 256) -> np.ndarray:
    """
    One 64-bit hash per window of `width` consecutive symbols.
    hash(i) = sum_k symbols[i+k] * m_k  (mod 2^64), with fixed odd multipliers m_k.
    Windows that contain `boundary` straddle two chunks and are dropped.
    Returns (number of kept windows,) uint64. Equal windows always get equal hashes.
    """
    data = np.asarray(symbols).astype(np.uint64)
    count = len(data) - width + 1
    if count <= 0:
        return np.empty(0, dtype=np.uint64)
    multipliers = np.random.default_rng(20261213).integers(0, 2**62, size=width, dtype=np.uint64) * np.uint64(2) + np.uint64(1)
    hashes = np.zeros(count, dtype=np.uint64)
    for k in range(width):                                          # `width` passes over the data, no big temporary
        hashes += data[k:k + count] * multipliers[k]               # unsigned arithmetic wraps around: that is the mod
    if boundary is not None:
        hits = np.concatenate([[0], np.cumsum(data == boundary)])   # hits[i] = boundaries before position i
        hashes = hashes[hits[width:width + count] == hits[:count]]
    return hashes


def copy_rate(sample_hashes: np.ndarray, sorted_train_hashes: np.ndarray) -> float:
    """Share of the sample's windows that also occur in the training text (binary search in the sorted hashes)."""
    if len(sample_hashes) == 0 or len(sorted_train_hashes) == 0:
        return float("nan")
    where = np.minimum(np.searchsorted(sorted_train_hashes, sample_hashes), len(sorted_train_hashes) - 1)
    return float((sorted_train_hashes[where] == sample_hashes).mean())


def chunk_window_hits(view, sorted_train_hashes: np.ndarray, width: int = 50) -> tuple[np.ndarray, np.ndarray]:
    """
    copy_rate, chunk by chunk. For every chunk of a BYTE view: how many windows
    of `width` bytes it has, and how many of those also occur in the training
    text. Both (K,) int64, in the order of view.chunk_cik. A chunk shorter than
    `width` has no windows. Summed over the chunks, hits / windows is exactly
    copy_rate() of the whole view, because a window never crosses a chunk border.
    """
    windows, hits = [], []
    for shard, segment in zip(np.unique(view.chunk_shard), view.segments()):
        counts = view.chunk_tokens[view.chunk_shard == shard]
        edges = np.concatenate([[1], 1 + np.cumsum(counts)])       # chunk k is positions edges[k] .. edges[k+1]-1; the last is its EOT
        if edges[-1] != len(segment):
            raise ValueError("the chunk index does not match the token file")
        for start, stop in zip(edges[:-1], edges[1:]):
            found = window_hashes(segment[start:stop - 1], width, boundary=None)
            windows.append(len(found))
            if len(found) and len(sorted_train_hashes):
                where = np.minimum(np.searchsorted(sorted_train_hashes, found), len(sorted_train_hashes) - 1)
                hits.append(int((sorted_train_hashes[where] == found).sum()))
            else:
                hits.append(0)
    return np.asarray(windows, dtype=np.int64), np.asarray(hits, dtype=np.int64)


@torch.no_grad()
def greedy_continue(model, prompts: torch.Tensor, n_new: int) -> torch.Tensor:
    """
    Continue each prompt with the model's single most likely token, n_new times.
    prompts: (S, P) on the model's device.  Returns the (S, n_new) new tokens.
    """
    model.eval()
    idx = prompts
    for _ in range(n_new):
        logits, _ = model(idx[:, -model.cfg.block_size:])           # (S, t, V)
        idx = torch.cat([idx, logits[:, -1, :].argmax(dim=-1, keepdim=True)], dim=1)
    return idx[:, prompts.size(1):]


@torch.no_grad()
def sample(model, start: torch.Tensor, n_new: int, generator: torch.Generator, temperature: float = 1.0) -> torch.Tensor:
    """
    Draw n_new tokens from the model's own distribution after each row of start (S, P).
    The random draw is made on the CPU with a CPU generator, so the same seed
    gives the same stream of random numbers whatever device the model is on.
    Returns the (S, n_new) new tokens.
    """
    model.eval()
    idx = start
    for _ in range(n_new):
        logits, _ = model(idx[:, -model.cfg.block_size:])           # (S, t, V)
        probs = F.softmax(logits[:, -1, :].float().cpu() / temperature, dim=-1)     # (S, V)
        idx = torch.cat([idx, torch.multinomial(probs, 1, generator=generator).to(idx.device)], dim=1)
    return idx[:, start.size(1):]


def recall_probe(model, view, prompt_tokens: int, new_tokens: int, max_chunks: int = 32,
                 device: str | torch.device = "cpu") -> dict:
    """
    Give the model the first `prompt_tokens` of a chunk and let it continue
    greedily. How much of the chunk's real continuation does it reproduce?
    On training chunks a high figure is recitation; on unseen chunks the same
    figure shows how predictable such text is anyway. Report both.
    """
    need = prompt_tokens + new_tokens
    prompts, truths = [], []
    for shard, segment in zip(np.unique(view.chunk_shard), view.segments()):
        position = 1
        for n in view.chunk_tokens[view.chunk_shard == shard]:
            if n - 1 >= need and len(prompts) < max_chunks:          # n counts the chunk's closing EOT
                piece = np.asarray(segment[position:position + need], dtype=np.int64)
                prompts.append(piece[:prompt_tokens])
                truths.append(piece[prompt_tokens:])
            position += int(n)
    if not prompts:
        return {"chunks": 0}
    out = greedy_continue(model, torch.from_numpy(np.stack(prompts)).to(device), new_tokens).cpu().numpy()
    same = out == np.stack(truths)                                   # (S, new_tokens)
    run = np.where(same.all(axis=1), new_tokens, same.argmin(axis=1))    # tokens right before the first mistake
    return {"chunks": len(prompts), "prompt_tokens": prompt_tokens, "new_tokens": new_tokens,
            "token_match": round(float(same.mean()), 4), "mean_run_before_first_error": round(float(run.mean()), 2),
            "fully_reproduced": int(same.all(axis=1).sum())}
