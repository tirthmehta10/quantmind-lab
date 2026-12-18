"""
Bigram (Phase 1) vs count n-grams vs QuantMind Nano GPT (Phase 2), on identical data.

    .venv-research/bin/python -m research.llm_lab.eval.compare_models
    .venv-research/bin/python -m research.llm_lab.eval.compare_models \
        --gpt research/llm_lab/artifacts/checkpoints/nano_gpt_small/best.pt \
        --out research/llm_lab/artifacts/eval/phase2_comparison_small.json

All models use the same tokenizer and the same 90/10 split, and are scored
by eval.lm_eval.full_split_loss on the same positions. Models that look at
fewer characters (the bigram, a 3-gram) are given the same chunks and simply
use less of them.

Columns:
  neural bigram     the Phase 1 checkpoint as it was saved (last step, no selection)
  count 2-gram      the same model family, by counting (models/ngram.py)
  count n-gram      the order with the lowest dev loss (eval/baseline_study.py)
  GPT best / final  best-validation checkpoint and last-step checkpoint of one run

Memorisation is measured three ways:
  1. the train/val loss gap
  2. sentence recall: prompt with the first 15 characters of a sentence,
     decode greedily to the end of the line, and check for an exact copy.
     Training sentences vs unseen validation sentences
  3. copying in free generation: share of generated 20-character windows found
     verbatim in the training text, and the longest copied span

This script looks at ONE training run, whose "best" checkpoint was chosen
with the validation text. For numbers that are fair to quote (several seeds,
stopping step chosen on a separate dev split) use eval/baseline_study.py.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from research.llm_lab.data.dataset import load_corpus, prepare, train_val_split
from research.llm_lab.eval.baseline_study import DEFAULT_CONFIG as STUDY_CONFIG
from research.llm_lab.eval.baseline_study import count_ngram_study, dev_chosen
from research.llm_lab.eval.lm_eval import completion_accuracy, full_split_loss, ngram_overlap
from research.llm_lab.models.bigram import BigramLanguageModel
from research.llm_lab.training.train_gpt import ARTIFACTS, load_checkpoint

PROMPTS = ["The ", "Investors ", "Gold "]
RECALL_PROMPT_CHARS = 15


def load_bigram(path: Path) -> BigramLanguageModel:
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    model = BigramLanguageModel(ckpt["vocab_size"], ckpt["config"]["embed_dim"])
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    return model


@torch.no_grad()
def greedy_line(model, tokenizer, prompt: str, max_chars: int = 120, block_size: int = 10**9) -> str:
    ids = tokenizer.encode(prompt)
    newline = tokenizer.stoi.get("\n")
    for _ in range(max_chars):
        logits, _ = model(torch.tensor([ids[-block_size:]]))
        nxt = int(logits[0, -1].argmax())
        if nxt == newline:
            break
        ids.append(nxt)
    return tokenizer.decode(ids)


def split_sentences(text: str, cut: int) -> tuple[list[str], list[str]]:
    """Lines lying wholly in the training part, and wholly in the validation part."""
    train, val, pos = [], [], 0
    for line in text.split("\n"):
        end = pos + len(line)
        if line:
            if end < cut:
                train.append(line)
            elif pos >= cut:
                val.append(line)
        pos = end + 1
    return train, val


def evaluate(name, model, tokenizer, text, train_data, val_data, block_size, train_lines, val_lines, seed):
    train_text = text[: len(train_data)]
    row = {"model": name, "parameters": model.num_parameters()}
    row["train"] = full_split_loss(model, train_data, block_size)
    row["val"] = full_split_loss(model, val_data, block_size)
    row["gap"] = row["val"]["loss"] - row["train"]["loss"]

    def recall(lines):
        hits = 0
        for line in lines:
            out = greedy_line(model, tokenizer, line[:RECALL_PROMPT_CHARS], block_size=block_size)
            hits += out == line
        return hits / len(lines)

    row["exact_recall_train_sentences"] = recall(train_lines)
    row["exact_recall_val_sentences"] = recall(val_lines)
    row["next_char_accuracy_train"] = sum(
        completion_accuracy(model, tokenizer, s, 10) for s in train_lines) / len(train_lines)
    row["next_char_accuracy_val"] = sum(
        completion_accuracy(model, tokenizer, s, 10) for s in val_lines) / len(val_lines)

    samples = {}
    for i, prompt in enumerate(PROMPTS):
        gen = torch.Generator().manual_seed(seed + i)
        ids = model.generate(torch.tensor([tokenizer.encode(prompt)]), 300, 0.8, gen)
        sample = tokenizer.decode(ids[0].tolist())
        samples[prompt] = {"text": sample, **ngram_overlap(sample, train_text, 20)}
    row["samples"] = samples
    row["mean_copied_20gram_fraction"] = sum(s["copied_20gram_fraction"] for s in samples.values()) / len(samples)
    row["max_longest_copied_span"] = max(s["longest_copied_span"] for s in samples.values())
    return row


def main(argv=None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--gpt", default=str(ARTIFACTS / "checkpoints" / "nano_gpt" / "best.pt"))
    parser.add_argument("--bigram", default=str(ARTIFACTS / "checkpoints" / "char_bigram" / "model.pt"))
    parser.add_argument("--seed", type=int, default=1337)
    parser.add_argument("--out", default=str(ARTIFACTS / "eval" / "phase2_comparison.json"))
    args = parser.parse_args(argv)

    torch.set_grad_enabled(False)
    text = load_corpus()
    tokenizer, data = prepare()
    train_data, val_data = train_val_split(data, 0.9)
    train_lines, val_lines = split_sentences(text, len(train_data))
    T = load_checkpoint(args.gpt, "cpu").cfg.block_size

    def row_for(name, model):
        return evaluate(name, model, tokenizer, text, train_data, val_data, T, train_lines, val_lines, args.seed)

    def gpt_row(path):
        step = torch.load(path, map_location="cpu", weights_only=False)["step"]
        label = "best" if Path(path).name == "best.pt" else "final"
        return row_for(f"GPT {label} (step {step})", load_checkpoint(path, "cpu"))

    # Count models: alpha (and, for the second one, the order) chosen on the dev
    # part of train, then counted again on all of train. Val plays no part.
    study = json.loads(Path(STUDY_CONFIG).read_text())
    counted = count_ngram_study(train_data, val_data, tokenizer.vocab_size, T, study["count_ngram"]["orders"],
                                study["count_ngram"]["alphas"], study["dev_fraction"])
    count_bigram = next(row for row in counted if row["order"] == 2)
    count_best = dev_chosen(counted)

    rows = [
        row_for("neural bigram", load_bigram(Path(args.bigram))),
        row_for(count_bigram["name"], count_bigram["model"]),
        row_for(count_best["name"], count_best["model"]),
        gpt_row(args.gpt),
    ]
    last = Path(args.gpt).with_name("last.pt")
    if last.exists():
        rows.append(gpt_row(last))

    print(f"{len(train_lines)} training sentences, {len(val_lines)} unseen validation sentences")
    print(f"count models: alpha {count_bigram['alpha']:g} (2-gram) and {count_best['alpha']:g} ({count_best['name']}), chosen on dev\n")
    print(f"{'':40s}" + "".join(f"{r['model']:>23s}" for r in rows))
    lines = [
        ("parameters (stored counts)", lambda r: f"{r['parameters']:,}"),
        ("train loss (nats/char)", lambda r: f"{r['train']['loss']:.4f}"),
        ("val loss (nats/char)", lambda r: f"{r['val']['loss']:.4f}"),
        ("val perplexity", lambda r: f"{r['val']['perplexity']:.2f}"),
        ("generalisation gap (val - train)", lambda r: f"{r['gap']:.4f}"),
        ("next-char accuracy, train sentences", lambda r: f"{r['next_char_accuracy_train']:.1%}"),
        ("next-char accuracy, val sentences", lambda r: f"{r['next_char_accuracy_val']:.1%}"),
        ("exact sentence recall, train", lambda r: f"{r['exact_recall_train_sentences']:.1%}"),
        ("exact sentence recall, val", lambda r: f"{r['exact_recall_val_sentences']:.1%}"),
        ("generated 20-grams copied from train", lambda r: f"{r['mean_copied_20gram_fraction']:.1%}"),
        ("longest copied span in samples (chars)", lambda r: f"{r['max_longest_copied_span']}"),
    ]
    for label, fmt in lines:
        print(f"{label:40s}" + "".join(f"{fmt(r):>23s}" for r in rows))
    for r in rows:
        print(f"\n--- {r['model']} samples (temperature 0.8) ---")
        for prompt, s in r["samples"].items():
            print(repr(s["text"][:220]))

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(rows, indent=1))
    print(f"\nsaved {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
