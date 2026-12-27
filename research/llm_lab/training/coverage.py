"""
What a pretraining run reads, known before it starts: replay its training-window sampler without a model.

    .venv-research/bin/python -m research.llm_lab.training.coverage                       # the Phase 4 config
    .venv-research/bin/python -m research.llm_lab.training.coverage --out research/llm_lab/artifacts/eval/phase_4b/coverage.json

WHY. TokenStream.batch draws every training window at a uniformly random
position, with replacement. "3,355 updates x 8,192 tokens = one pass" is
therefore a statement about a COUNT: the run processes as many tokens as the
train view holds, but some positions are drawn twice or more and others never.
Which ones depends only on data_seed, so it can be known exactly before the
run, by replaying the generator's draws.

THE DRAWS. batch(B, T, g) makes two calls on g, in this order:

    shard = multinomial(usable, B, replacement=True, generator=g)    (B,) the shard of each window
    u     = rand(B, generator=g, dtype=float64)                        (B,) start = floor(u x usable[shard])

where usable[s] = length[s] - T - 1 is the number of valid starts in shard s.
Window b covers positions start .. start + T of its shard: x is the first T
of them, y (the targets) the last T. replay_starts makes the same two calls on
a generator seeded the same way. In pretrain.train nothing else draws from that
generator, so the replayed windows are the run's windows; test_coverage.py
checks them against batch() token for token, and main() checks the first
updates of the real view the same way before it counts anything.

THE EXPECTATION. A target position is covered by a window when the window
starts in the T positions before it: probability T / usable per draw. With W =
updates x B draws, the number of times one position is a target is
Binomial(W, T / usable), close to Poisson(lam) with lam = W x T / usable, the
tokens processed per usable position. Never covered: e^-lam. At lam = 1: 36.8%
never, 36.8% once, 18.4% twice, 8.0% three times or more. Positions within T
of a shard's start can only be reached by fewer starts, so they are covered a
little less often.

GROUPED DRAWS (Phase 4C). A run with train.draw_size = m x B calls batch(draw_size,
T, g) once every m updates and serves its windows B at a time, in order
(pretrain.WindowSource). run_windows(..., draw_size=...) replays that: the
draws are those of a run with batch_size = draw_size, cut into updates of B.
So the run with B = 1 and draw_size = 4 has exactly the windows of the run with
B = 4, in the same order, and therefore exactly its coverage.

THE FINGERPRINT. fingerprint() chains SHA-256 over the T + 1 tokens of every
replayed window, in order, as pretrain.chain does over the windows a run
reads. The chain a run reports equals the chain of its replay when the run
read exactly the replayed windows.

SHAPES. S shards; n_s tokens in shard s; W windows of T + 1 tokens.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
import torch

from research.llm_lab.tokenizer.bpe import BPETokenizer

LAB = Path(__file__).resolve().parents[1]
VERIFY_UPDATES = 20             # updates of the real view rebuilt from replayed starts and compared with batch()


def shard_lengths(view) -> np.ndarray:
    """(S,) tokens in each shard of the view: its leading end-of-text plus its chunks (public API: segments())."""
    return np.asarray([len(segment) for segment in view.segments()], dtype=np.int64)


def replay_starts(usable: np.ndarray, batch_size: int, generator: torch.Generator) -> tuple[np.ndarray, np.ndarray]:
    """
    The (shard, start) of each window of one batch() call, from the same two
    draws batch() makes on the same generator.   returns (B,), (B,) int64
    """
    weights = torch.from_numpy(np.clip(usable, 0, None).astype(np.float64))
    shard = torch.multinomial(weights, batch_size, replacement=True, generator=generator).numpy()
    u = torch.rand(batch_size, generator=generator, dtype=torch.float64).numpy()
    return shard.astype(np.int64), np.floor(u * usable[shard]).astype(np.int64)


def target_counts(lengths: np.ndarray, windows: list[tuple[int, int]], block_size: int) -> list[np.ndarray]:
    """
    How many times each position of each shard is a target (a y token).
    A window starting at `start` has targets start + 1 .. start + T, so one +1
    at start + 1 and one -1 at start + T + 1 of a difference array, summed at
    the end. returns [(n_s,) int32 per shard]; position 0 (the shard's leading
    end-of-text) is never a target.
    """
    diffs = [np.zeros(int(n) + 1, dtype=np.int32) for n in lengths]     # (n_s + 1,) each
    for shard, start in windows:
        diffs[shard][start + 1] += 1
        diffs[shard][start + 1 + block_size] -= 1
    return [np.cumsum(d[:-1], dtype=np.int32) for d in diffs]


def run_windows(view, batch_size: int, block_size: int, updates: int, data_seed: int,
                draw_size: int | None = None) -> list[tuple[int, int]]:
    """
    Every (shard, start) the run reads, in order: updates x batch_size windows. With draw_size (a multiple of
    batch_size) the sampler draws draw_size windows at a time and the run takes them batch_size per update.
    """
    draw = draw_size or batch_size
    if draw % batch_size:
        raise ValueError(f"draw_size {draw} is not a multiple of batch_size {batch_size}")
    usable = shard_lengths(view) - block_size - 1                          # (S,)
    if (usable <= 0).all():
        raise ValueError(f"no shard holds {block_size + 1} tokens")
    generator = torch.Generator().manual_seed(data_seed)                     # as pretrain.train seeds its window stream
    total = updates * batch_size
    windows = []
    for _ in range(-(-total // draw)):                                       # whole draws, the last one perhaps partly used
        shard, start = replay_starts(usable, draw, generator)
        windows += list(zip(shard.tolist(), start.tolist()))
    return windows[:total]


def fingerprint(view, windows: list[tuple[int, int]], block_size: int, digest: str = "") -> str:
    """The chain pretrain.chain builds over these windows' tokens, in order: sha256(h || T + 1 tokens as int64)."""
    import hashlib
    segments = view.segments()
    for shard, start in windows:
        tokens = np.asarray(segments[shard][start:start + block_size + 1], dtype=np.int64)    # (T + 1,)
        digest = hashlib.sha256(bytes.fromhex(digest) + tokens.tobytes()).hexdigest()
    return digest


def verify_against_batch(view, batch_size: int, block_size: int, updates: int, data_seed: int) -> int:
    """Rebuild the first `updates` batches from replayed starts and compare them with batch(), token for token."""
    usable = shard_lengths(view) - block_size - 1
    a, b = torch.Generator().manual_seed(data_seed), torch.Generator().manual_seed(data_seed)
    segments = view.segments()
    for update in range(updates):
        x, y = view.batch(batch_size, block_size, a)                         # (B, T) each
        shard, start = replay_starts(usable, batch_size, b)
        rebuilt = np.stack([np.asarray(segments[s][p:p + block_size + 1], dtype=np.int64) for s, p in zip(shard, start)])
        if not (np.array_equal(rebuilt[:, :-1], x.numpy()) and np.array_equal(rebuilt[:, 1:], y.numpy())):
            raise AssertionError(f"update {update}: the replayed windows are not the windows batch() draws")
    return updates


def verify_source(view, batch_size: int, block_size: int, updates: int, data_seed: int, draw_size: int | None = None) -> int:
    """
    The first `updates` updates of the driver's own window source (pretrain.WindowSource), rebuilt from the
    replayed (shard, start) of run_windows and compared token for token. Returns the updates checked.
    """
    from research.llm_lab.training import pretrain as pt                   # the driver imports nothing from here
    source = pt.WindowSource(view, batch_size, block_size, draw_size, torch.Generator().manual_seed(data_seed))
    windows = run_windows(view, batch_size, block_size, updates, data_seed, draw_size)
    segments = view.segments()
    for update in range(updates):
        x, y = source.next()                                                 # (B, T) each
        part = windows[update * batch_size:(update + 1) * batch_size]
        rebuilt = np.stack([np.asarray(segments[s][p:p + block_size + 1], dtype=np.int64) for s, p in part])
        if not (np.array_equal(rebuilt[:, :-1], x.numpy()) and np.array_equal(rebuilt[:, 1:], y.numpy())):
            raise AssertionError(f"update {update}: the window source does not read the replayed windows")
    if source.fingerprint != fingerprint(view, windows, block_size):
        raise AssertionError("the window source's fingerprint differs from the replay's")
    return updates


def chunk_spans(view) -> list[np.ndarray]:
    """Per shard: (k_s + 1,) boundaries of its chunks; chunk j spans positions [b[j], b[j+1]). Position 0 is the leading EOT."""
    out = []
    for s in np.unique(view.chunk_shard):
        counts = view.chunk_tokens[view.chunk_shard == s].astype(np.int64)   # (k_s,) closing EOT included
        out.append(np.concatenate([[1], 1 + np.cumsum(counts)]))
    return out


def chunk_shares(view, times: list[np.ndarray]) -> np.ndarray:
    """(K,) share of each chunk's positions (its closing EOT included) that are a target at least once, in view order."""
    shares = []
    for t, spans in zip(times, chunk_spans(view)):
        hit = (t > 0).astype(np.int64)
        shares.append(np.add.reduceat(hit, spans[:-1]) / np.diff(spans))     # (k_s,)
    order = np.concatenate([np.nonzero(view.chunk_shard == s)[0] for s in np.unique(view.chunk_shard)])
    out = np.empty(len(order))
    out[order] = np.concatenate(shares)                                   # spans go shard by shard; the view's arrays may not
    return out


def coverage(view, batch_size: int, block_size: int, updates: int, data_seed: int,
             byte_lengths: np.ndarray | None = None, draw_size: int | None = None) -> dict:
    """
    What the run's targets cover in the view: positions, bytes of text, chunks
    and companies, against the Poisson expectation. byte_lengths (V,): bytes of
    text per token id (0 for end-of-text), for the byte figures.
    """
    lengths = shard_lengths(view)                                          # (S,)
    windows = run_windows(view, batch_size, block_size, updates, data_seed, draw_size)
    times = target_counts(lengths, windows, block_size)                    # [(n_s,)]
    targets = np.concatenate([t[1:] for t in times])                       # every targetable position, all shards
    processed = updates * batch_size * block_size
    usable = int((lengths - block_size - 1).sum())
    lam = processed / usable
    hist = np.bincount(np.minimum(targets, 4), minlength=5)                # 0, 1, 2, 3, 4 or more
    poisson = [math.exp(-lam) * lam ** k / math.factorial(k) for k in range(4)]
    out = {
        "updates": updates, "batch_size": batch_size, "draw_size": draw_size or batch_size, "block_size": block_size,
        "data_seed": data_seed,
        "windows": len(windows), "tokens_processed": processed, "view_tokens": int(lengths.sum()),
        "targetable_positions": int(len(targets)), "usable_starts": usable, "lambda": round(lam, 5),
        "passes_by_count": round(processed / int(lengths.sum()), 5),
        "covered_positions": int((targets > 0).sum()), "covered_share": round(float((targets > 0).mean()), 5),
        "expected_covered_share": round(1 - math.exp(-lam), 5),
        "times_targeted": {"0": int(hist[0]), "1": int(hist[1]), "2": int(hist[2]), "3": int(hist[3]), "4_or_more": int(hist[4])},
        "times_targeted_share": {k: round(int(v) / len(targets), 5) for k, v in zip(("0", "1", "2", "3", "4_or_more"), hist)},
        "poisson_share": {"0": round(poisson[0], 5), "1": round(poisson[1], 5), "2": round(poisson[2], 5), "3": round(poisson[3], 5),
                          "4_or_more": round(1 - sum(poisson), 5)},
        "max_times_targeted": int(targets.max()),
    }
    # chunks and companies: a chunk is "touched" when at least one of its tokens is a target
    chunk_share = chunk_shares(view, times)                                # (K,) in view order
    touched, full = chunk_share > 0, chunk_share == 1
    ciks = view.chunk_cik
    companies = np.unique(ciks)
    out.update({
        "chunks": int(len(touched)), "chunks_touched": int(touched.sum()), "chunks_fully_covered": int(full.sum()),
        "chunks_untouched": int((~touched).sum()), "companies": int(len(companies)),
        "companies_touched": int(len(np.unique(ciks[touched]))),
        "company_covered_share_min": round(float(min(chunk_share[ciks == c].mean() for c in companies)), 4),
    })
    if byte_lengths is not None:
        segments = view.segments()
        covered_bytes = total_bytes = 0
        for s, t in enumerate(times):
            b = np.asarray(byte_lengths)[np.asarray(segments[s], dtype=np.int64)]   # (n_s,) bytes of text per position
            covered_bytes += int(b[1:][t[1:] > 0].sum())
            total_bytes += int(b[1:].sum())
        out.update({"view_text_bytes": total_bytes, "covered_text_bytes": covered_bytes,
                    "covered_text_share": round(covered_bytes / total_bytes, 5)})
    return out


def token_types(view, vocab_size: int) -> dict:
    """How many of the vocabulary's ids occur in the view at all."""
    counts = np.zeros(vocab_size, dtype=np.int64)
    for segment in view.segments():
        counts += np.bincount(np.asarray(segment, dtype=np.int64), minlength=vocab_size)
    return {"vocab_size": vocab_size, "ids_used": int((counts > 0).sum()), "ids_unused": int((counts == 0).sum())}


def main(argv=None) -> int:
    from research.llm_lab.training import pretrain as pt                   # the driver's own config and data views

    ap = argparse.ArgumentParser(description="Replay a pretraining run's window sampler and report what it covers.")
    ap.add_argument("--config", default=str(pt.DEFAULT_CONFIG))
    ap.add_argument("--steps", type=int, help="updates to replay (default: train.steps)")
    ap.add_argument("--out", type=Path, help="write the JSON here")
    args = ap.parse_args(argv)
    model_cfg, cfg = pt.load_config(args.config)
    updates = cfg.steps if args.steps is None else args.steps
    root = pt.lab_path(cfg.dataset)
    tokenizer = BPETokenizer.load(root / "tokenizers" / f"{cfg.tokenizer}.json")
    view = pt.TokenStream(root / "tokens" / cfg.tokenizer / "train", cfg.train_bytes)       # the train view pretrain.open_data opens
    checked = verify_against_batch(view, cfg.batch_size, model_cfg.block_size, VERIFY_UPDATES, cfg.data_seed)
    checked_source = verify_source(view, cfg.batch_size, model_cfg.block_size, VERIFY_UPDATES, cfg.data_seed, cfg.draw_size)
    byte_lengths = np.asarray([len(b) for b in tokenizer.token_bytes] + [0] * len(tokenizer.special_tokens))
    windows = run_windows(view, cfg.batch_size, model_cfg.block_size, updates, cfg.data_seed, cfg.draw_size)
    result = {"config": str(args.config), "verified_updates": checked, "verified_source_updates": checked_source,
              **coverage(view, cfg.batch_size, model_cfg.block_size, updates, cfg.data_seed, byte_lengths, cfg.draw_size),
              "fingerprint": fingerprint(view, windows, model_cfg.block_size),
              "token_types": token_types(view, model_cfg.vocab_size)}
    print(f"{updates:,} updates x {cfg.batch_size} windows x {model_cfg.block_size:,} tokens = {result['tokens_processed']:,} tokens "
          f"processed over a view of {result['view_tokens']:,} ({result['passes_by_count']} passes by count)")
    print(f"targets cover {result['covered_positions']:,} positions = {result['covered_share']:.2%} "
          f"(Poisson expectation {result['expected_covered_share']:.2%}); never {result['times_targeted_share']['0']:.2%}, "
          f"once {result['times_targeted_share']['1']:.2%}, twice {result['times_targeted_share']['2']:.2%}, "
          f"3 times {result['times_targeted_share']['3']:.2%}, 4+ {result['times_targeted_share']['4_or_more']:.2%}")
    print(f"text bytes covered {result['covered_text_bytes']:,} of {result['view_text_bytes']:,} ({result['covered_text_share']:.2%}); "
          f"chunks touched {result['chunks_touched']:,} of {result['chunks']:,}; companies touched {result['companies_touched']} "
          f"of {result['companies']}; replay checked against batch() for {checked} updates and against the driver's "
          f"window source for {checked_source}")
    print(f"fingerprint of the {result['windows']:,} windows, in order: {result['fingerprint']}")
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(result, indent=1) + "\n", encoding="utf-8")
        print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
