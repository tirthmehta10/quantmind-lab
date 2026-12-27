"""
Talk to a trained QuantMind Nano GPT in the terminal.

Nothing is trained here. The weights come from a saved checkpoint and the
vocabulary from the tokenizer file saved by the same run, so it starts in
about a second:

    .venv-research/bin/python -m research.llm_lab.demos.playground
    .venv-research/bin/python -m research.llm_lab.demos.playground --which last
    .venv-research/bin/python -m research.llm_lab.demos.playground --prompt "The VIX " --tokens 120 --seed 0
    .venv-research/bin/python -m research.llm_lab.demos.playground --pretrained     # the Phase 4B BPE GPT

--pretrained loads the BPE checkpoints of training/pretrain.py instead; that
mode lives in demos/playground_bpe.py (top-k, token inspection, best against
final, and every completion labelled as an unverified model generation).

What happens to a prompt (T characters in, N new characters out):

    "Gold "  --tokenizer.encode-->  ids (1, T)
             --model.generate---->  ids (1, T + N)   N times: read the newest block_size ids,
                                                     take the prediction at the LAST position (V,),
                                                     divide the logits by the temperature,
                                                     softmax, sample one id, append it
             --tokenizer.decode-->  text

Temperature divides the logits before the softmax. Below 1 the distribution
gets sharper (safer, more repetitive); above 1 it gets flatter (more varied,
more mistakes); close to 0 the top character always wins.

After each completion the playground reports the longest run of new characters
that also appears word for word in the training text. That one number is the
honest reading of the output: `best.pt` (step 200) invents letter patterns,
while `last.pt` (step 2,000) recites its 3 KB of training text.

A .pt file is loaded with weights_only=True, so it can hold tensors and plain
values but cannot run code.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import torch
import torch.nn.functional as F

from research.llm_lab.data.dataset import load_corpus
from research.llm_lab.demos import playground_bpe
from research.llm_lab.eval.lm_eval import ngram_overlap
from research.llm_lab.models.gpt import GPTConfig, QuantMindNanoGPT
from research.llm_lab.tokenizer.char_tokenizer import CharTokenizer
from research.llm_lab.training.train_gpt import ARTIFACTS

HELP = """\
  any text       continue it (spaces count: "The " and "The" are different prompts)
  empty line     start a new line of text from nothing
  /next TEXT     the 5 most likely next characters after TEXT, with probabilities
  /temp X        temperature, above 0 (now {temperature})
  /tokens N      new characters per completion (now {tokens})
  /seed N        repeat the same sample every time; /seed off for a new one each time (now {seed})
  /info          which checkpoint and model are loaded
  /quit          leave (Ctrl-D works too)"""


@dataclass
class Session:
    model: QuantMindNanoGPT
    tokenizer: CharTokenizer
    checkpoint: Path
    tokenizer_path: Path
    step: int                      # training step the weights were saved at
    val_loss: float                # validation loss at that step
    train_text: str                # the text the model was trained on, for the copy check
    tokens: int = 200
    temperature: float = 0.8
    seed: int | None = None        # None: a different sample every time


def default_paths(run: str = "nano_gpt", which: str = "best", artifacts_dir: str | Path = ARTIFACTS) -> tuple[Path, Path]:
    """Where `train_gpt` saved a run: (checkpoint, tokenizer)."""
    artifacts_dir = Path(artifacts_dir)
    return artifacts_dir / "checkpoints" / run / f"{which}.pt", artifacts_dir / "tokenizers" / f"{run}.json"


def tokenizer_beside(checkpoint: str | Path) -> Path:
    """The tokenizer saved by the run that wrote this checkpoint (<artifacts>/checkpoints/<run>/<name>.pt)."""
    checkpoint = Path(checkpoint).resolve()
    return checkpoint.parent.parent.parent / "tokenizers" / f"{checkpoint.parent.name}.json"


def load_session(checkpoint: str | Path, tokenizer_path: str | Path) -> Session:
    """Read the weights and the vocabulary from disk. No training, no data batches."""
    checkpoint, tokenizer_path = Path(checkpoint), Path(tokenizer_path)
    for path, what in ((checkpoint, "checkpoint"), (tokenizer_path, "tokenizer")):
        if not path.exists():
            raise FileNotFoundError(
                f"{what} not found: {path}\n"
                "Create both files once with: .venv-research/bin/python -m research.llm_lab.training.train_gpt\n"
                "or point at existing ones with --checkpoint PATH and --tokenizer PATH")
    ckpt = torch.load(checkpoint, map_location="cpu", weights_only=True)
    model = QuantMindNanoGPT(GPTConfig(**ckpt["model_config"]))
    model.load_state_dict(ckpt["state_dict"])
    model.eval()                                             # dropout off
    tokenizer = CharTokenizer.load(tokenizer_path)
    if tokenizer.vocab_size != model.cfg.vocab_size:
        raise ValueError(
            f"tokenizer has {tokenizer.vocab_size} tokens but the model was trained with {model.cfg.vocab_size}: "
            "they come from different runs")
    text = load_corpus()
    train_fraction = ckpt.get("train_config", {}).get("train_fraction", 0.9)
    return Session(model, tokenizer, checkpoint, tokenizer_path, int(ckpt.get("step", -1)),
                   float(ckpt.get("val_loss", float("nan"))), text[: int(len(text) * train_fraction)])


def _short(path: Path) -> str:
    """The path relative to the current folder when it is inside it: shorter to read."""
    try:
        return str(path.resolve().relative_to(Path.cwd()))
    except ValueError:
        return str(path)


def describe(session: Session) -> str:
    cfg = session.model.cfg
    seed = "off (a new sample each time)" if session.seed is None else str(session.seed)
    return (
        f"  checkpoint  {_short(session.checkpoint)}  (step {session.step}, validation loss {session.val_loss:.4f})\n"
        f"  model       {session.model.num_parameters():,} parameters: {cfg.n_layer} blocks, {cfg.n_head} heads, "
        f"width {cfg.n_embd}, reads the last {cfg.block_size} characters\n"
        f"  tokenizer   {_short(session.tokenizer_path)}  ({session.tokenizer.vocab_size} tokens)\n"
        f"  settings    {session.tokens} new characters, temperature {session.temperature}, seed {seed}")


def _ids(session: Session, prompt: str) -> torch.Tensor:
    """prompt -> ids (1, T). An empty prompt becomes one newline: the start of a fresh line."""
    return torch.tensor([session.tokenizer.encode(prompt if prompt else "\n")])


def unknown_characters(session: Session, prompt: str) -> list[str]:
    """Characters the tokenizer has never seen. They are all read as the same <unk> token."""
    return sorted({c for c in prompt if c not in session.tokenizer.stoi})


def complete(session: Session, prompt: str, tokens: int | None = None,
             temperature: float | None = None, seed: int | None = None) -> str:
    """The new text only: `tokens` characters sampled after `prompt`."""
    tokens = session.tokens if tokens is None else tokens
    temperature = session.temperature if temperature is None else temperature
    seed = session.seed if seed is None else seed
    ids = _ids(session, prompt)                                              # (1, T)
    generator = None if seed is None else torch.Generator().manual_seed(seed)
    out = session.model.generate(ids, tokens, temperature, generator)       # (1, T + tokens)
    return session.tokenizer.decode(out[0, ids.shape[1]:].tolist())


@torch.no_grad()
def next_chars(session: Session, prompt: str, k: int = 5) -> list[tuple[str, float]]:
    """The k most likely next characters after `prompt` and their probabilities (temperature 1)."""
    ids = _ids(session, prompt)[:, -session.model.cfg.block_size:]          # (1, <= block_size)
    logits, _ = session.model(ids)                                           # (1, T, V)
    probs = F.softmax(logits[0, -1], dim=-1)                                 # (V,): the last position only
    top = torch.topk(probs, k)
    return [(session.tokenizer.decode([i]), p) for p, i in zip(top.values.tolist(), top.indices.tolist())]


def copied_span(session: Session, generated: str) -> int:
    """Length of the longest piece of `generated` that appears word for word in the training text."""
    return int(ngram_overlap(generated, session.train_text)["longest_copied_span"])


def _show_completion(session: Session, prompt: str, write: Callable[[str], None]) -> None:
    unknown = unknown_characters(session, prompt)
    if unknown:
        write(f"  note: not in the vocabulary, read as <unk>: {' '.join(repr(c) for c in unknown)}")
    new = complete(session, prompt)
    write(prompt + new)
    write(f"  [longest run copied word for word from the training text: {copied_span(session, new)} of {len(new)} new characters]")


def _show_next(session: Session, prompt: str, write: Callable[[str], None]) -> None:
    write(f"  most likely next characters after {prompt!r}:")
    for char, p in next_chars(session, prompt):
        write(f"    {char!r:6} {p:6.1%}")


def _number(kind: type, argument: str, command: str):
    try:
        return kind(argument)
    except ValueError:
        example = "0.8" if kind is float else "100"
        raise ValueError(f"{command} needs a number, for example: {command} {example}") from None


def repl(session: Session, read: Callable[[str], str] = input, write: Callable[[str], None] = print) -> None:
    """The interactive loop. `read` and `write` are parameters so a test can drive it without a terminal."""
    write("QuantMind Nano GPT playground: loaded from disk, nothing is trained")
    write(describe(session))
    write("Type some text and press Enter. /help lists the commands, /quit leaves.")
    while True:
        try:
            line = read("\n> ")
        except (EOFError, KeyboardInterrupt):
            write("")
            return
        command, _, argument = line.partition(" ")
        try:
            if not line.startswith("/"):
                _show_completion(session, line, write)
            elif command in ("/quit", "/exit"):
                return
            elif command == "/help":
                write(HELP.format(temperature=session.temperature, tokens=session.tokens,
                                  seed="off" if session.seed is None else session.seed))
            elif command == "/info":
                write(describe(session))
            elif command == "/next":
                _show_next(session, argument, write)
            elif command == "/temp":
                value = _number(float, argument, command)
                if value <= 0:
                    raise ValueError("temperature must be above 0")
                session.temperature = value
                write(f"  temperature {value}")
            elif command == "/tokens":
                value = _number(int, argument, command)
                if value < 1:
                    raise ValueError("tokens must be at least 1")
                session.tokens = value
                write(f"  {value} new characters per completion")
            elif command == "/seed":
                session.seed = None if argument.strip() == "off" else _number(int, argument, command)
                write(f"  seed {'off' if session.seed is None else session.seed}")
            else:
                write(f"  unknown command {command!r}; /help lists the commands")
        except ValueError as error:                          # a bad number: say so and keep going
            write(f"  {error}")
        except KeyboardInterrupt:                            # Ctrl-C while generating: back to the prompt
            write("  interrupted")


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Generate text from a saved Nano GPT checkpoint. Nothing is trained.")
    parser.add_argument("--run", default="nano_gpt", help="run name under artifacts/checkpoints (nano_gpt, nano_gpt_small)")
    parser.add_argument("--which", default=None,
                        help="character runs: best (lowest validation loss, the default) or last (the final step, memorised "
                             "for nano_gpt); with --pretrained: a comma list of best, final, latest or step numbers "
                             "(default best,final)")
    parser.add_argument("--checkpoint", help="path to a .pt file; overrides --run and --which")
    parser.add_argument("--tokenizer", help="path to the tokenizer JSON (default: the one saved by the same run)")
    parser.add_argument("--prompt", help="print one completion of this text and exit")
    parser.add_argument("--next", action="store_true", help="with --prompt: print the most likely next characters instead")
    parser.add_argument("--tokens", type=int, default=None,
                        help="new characters per completion (default 200); with --pretrained new tokens (default 60)")
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--seed", type=int, default=None, help="fix the sample (default: a new one each time)")
    parser.add_argument("--pretrained", action="store_true", help="the Phase 4B BPE GPT (checkpoints of training/pretrain.py)")
    parser.add_argument("--run-dir", default=str(playground_bpe.RUN), help="with --pretrained: the run's checkpoint folder")
    parser.add_argument("--top-k", type=int, default=40,
                        help="with --pretrained: sample from the k most likely tokens; 0 for all, 1 for greedy (default 40)")
    parser.add_argument("--tokenize", action="store_true", help="with --pretrained --prompt: show the prompt's tokens")
    parser.add_argument("--compare", action="store_true", help="with --pretrained --prompt: best and final, same settings")
    parser.add_argument("--device", default="cpu", choices=("cpu", "mps"), help="with --pretrained (default cpu)")
    args = parser.parse_args(argv)
    if (args.tokens is not None and args.tokens < 1) or args.temperature <= 0 or args.top_k < 0:
        parser.error("--tokens must be at least 1, --temperature above 0 and --top-k 0 or more")
    if args.pretrained:
        return playground_bpe.run(args)
    if args.which not in (None, "best", "last"):
        parser.error("--which is best or last for a character run")
    args.which, args.tokens = args.which or "best", 200 if args.tokens is None else args.tokens

    checkpoint, tokenizer_path = default_paths(args.run, args.which)
    if args.checkpoint:
        checkpoint, tokenizer_path = Path(args.checkpoint), tokenizer_beside(args.checkpoint)
    if args.tokenizer:
        tokenizer_path = Path(args.tokenizer)
    try:
        session = load_session(checkpoint, tokenizer_path)
    except (FileNotFoundError, ValueError) as error:
        print(error)
        return 1
    session.tokens, session.temperature, session.seed = args.tokens, args.temperature, args.seed

    if args.prompt is None:
        repl(session)
    elif args.next:
        _show_next(session, args.prompt, print)
    else:
        _show_completion(session, args.prompt, print)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
