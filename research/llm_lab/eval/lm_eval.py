"""
Evaluation that is identical for every model, so comparisons are fair.

full_split_loss / per_token_losses
    Score EVERY token of a split exactly once, deterministically (no random
    batches). The split is cut into consecutive chunks of block_size; inside a
    chunk each prediction sees all earlier characters of that chunk. Every
    model (neural bigram, count n-gram, GPT) is scored on exactly the same set
    of (context, target) positions, so their numbers are directly comparable.

paired_bootstrap
    How sure are we that model A is better than model B, given how small the
    validation text is? Resample the validation positions many times and look
    at how much the difference in mean loss moves.

memorisation checks
    A model with ~800K parameters can store a 3.2K-character training text
    almost verbatim. Low training loss then means "remembered", not
    "understood". These checks measure that directly:
      * ngram_overlap: what fraction of generated 20-character windows appear
        word-for-word in the training text (copying), and the longest copied span
      * completion_accuracy: given the start of a training sentence vs. an unseen
        validation sentence, does the model continue it correctly?
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F


def _chunks(data: torch.Tensor, block_size: int):
    """Consecutive (x, y) chunks that cover every next-token prediction in `data` exactly once."""
    for start in range(0, len(data) - 1, block_size):
        y = data[start + 1 : start + block_size + 1]        # (t,) targets; the last chunk may be shorter
        x = data[start : start + len(y)]                    # (t,) inputs
        yield x, y


@torch.no_grad()
def full_split_loss(model, data: torch.Tensor, block_size: int, device="cpu") -> dict[str, float]:
    """Mean cross-entropy (nats/char) over every next-token prediction in `data`."""
    was_training = model.training
    model.eval()                                            # dropout off: the score must not be random
    total, count = 0.0, 0
    for x, y in _chunks(data, block_size):
        logits, _ = model(x.unsqueeze(0).to(device))        # (1, t, V)
        total += F.cross_entropy(logits[0], y.to(device), reduction="sum").item()
        count += len(y)
    model.train(was_training)
    loss = total / count
    return {"loss": loss, "perplexity": math.exp(loss), "tokens": count}


@torch.no_grad()
def per_token_losses(model, data: torch.Tensor, block_size: int, device="cpu") -> torch.Tensor:
    """
    The same positions as full_split_loss, but one loss per prediction:
    a (len(data) - 1,) tensor whose mean is full_split_loss(...)["loss"].
    Needed to compare two models position by position (paired_bootstrap).
    """
    was_training = model.training
    model.eval()
    out = []
    for x, y in _chunks(data, block_size):
        logits, _ = model(x.unsqueeze(0).to(device))        # (1, t, V)
        out.append(F.cross_entropy(logits[0], y.to(device), reduction="none").cpu())
    model.train(was_training)
    return torch.cat(out)


def paired_bootstrap(
    a: torch.Tensor,
    b: torch.Tensor,
    groups: torch.Tensor | None = None,
    n_boot: int = 10_000,
    seed: int = 0,
) -> dict[str, float]:
    """
    Uncertainty of mean(a) - mean(b), where a and b are two models' losses on
    the SAME positions (from per_token_losses).

    "Paired" matters: both models find the same characters easy or hard, so
    we resample the per-position differences d = a - b, not a and b
    separately. Each of n_boot rounds draws len(d) positions with replacement
    and records the mean of d; the 2.5% and 97.5% quantiles of those means
    are a 95% confidence interval. If it excludes 0, the gap is larger than
    the noise from having so few validation characters.

    groups: optional (N,) integer id per position, e.g. which sentence it is
    in. Whole groups are then resampled instead of single characters.
    Characters inside one sentence are not independent (get the word right
    and all its letters are easy), so counting each character as a separate
    observation can make the interval too narrow. Resampling sentences guards
    against that, but with only a handful of sentences that interval is
    rough as well. Trust a gap only when both intervals exclude 0.
    """
    if a.shape != b.shape:
        raise ValueError("a and b must score the same positions")
    d = (a - b).double()                                     # (N,)
    gen = torch.Generator().manual_seed(seed)
    if groups is None:
        pick = torch.randint(0, len(d), (n_boot, len(d)), generator=gen)     # (n_boot, N)
        means = d[pick].mean(dim=1)                                           # (n_boot,)
        units = len(d)
    else:
        ids = groups.unique()
        sums = torch.stack([d[groups == g].sum() for g in ids])               # (G,) summed difference per group
        sizes = torch.stack([(groups == g).sum() for g in ids]).double()      # (G,) characters per group
        pick = torch.randint(0, len(ids), (n_boot, len(ids)), generator=gen)  # (n_boot, G)
        means = sums[pick].sum(dim=1) / sizes[pick].sum(dim=1)                # (n_boot,)
        units = len(ids)
    low, high = torch.quantile(means, torch.tensor([0.025, 0.975], dtype=torch.double)).tolist()
    return {
        "mean_diff": d.mean().item(),
        "ci_low": low,
        "ci_high": high,
        "share_a_better": (means < 0).double().mean().item(),
        "resampled_units": units,
    }


def ngram_overlap(generated: str, train_text: str, n: int = 20) -> dict[str, float]:
    """How much of `generated` is copied verbatim from the training text."""
    windows = [generated[i : i + n] for i in range(len(generated) - n + 1)]
    copied = sum(1 for w in windows if w in train_text)
    longest = 0
    for i in range(len(generated)):  # longest substring of generated that appears in train_text
        lo, hi = longest + 1, len(generated) - i
        while lo <= hi and generated[i : i + lo] in train_text:
            longest = lo
            lo += 1
    return {
        f"copied_{n}gram_fraction": copied / len(windows) if windows else 0.0,
        "longest_copied_span": longest,
    }


@torch.no_grad()
def completion_accuracy(model, tokenizer, sentence: str, prompt_chars: int, device="cpu") -> float:
    """
    Feed the first `prompt_chars` characters, then greedily predict the rest
    one character at a time, always conditioning on the TRUE previous text
    (teacher forcing). Returns the fraction of characters predicted exactly.
    """
    was_training = model.training
    model.eval()
    ids = tokenizer.encode(sentence)
    block = model.cfg.block_size if hasattr(model, "cfg") else 10**9
    correct = 0
    for t in range(prompt_chars, len(ids)):
        context = torch.tensor([ids[max(0, t - block) : t]], device=device)   # (1, <=block)
        logits, _ = model(context)
        correct += int(logits[0, -1].argmax().item() == ids[t])
    model.train(was_training)
    return correct / max(1, len(ids) - prompt_chars)
