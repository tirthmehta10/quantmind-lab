"""
The playground for the pretrained BPE GPT (Phase 4B checkpoints of training/pretrain.py). No external API.

    .venv-research/bin/python -m research.llm_lab.demos.playground --pretrained
    .venv-research/bin/python -m research.llm_lab.demos.playground --pretrained --prompt "Net income decreased because" --seed 0
    .venv-research/bin/python -m research.llm_lab.demos.playground --pretrained --prompt "Net sales" --next
    .venv-research/bin/python -m research.llm_lab.demos.playground --pretrained --prompt "Net sales" --tokenize
    .venv-research/bin/python -m research.llm_lab.demos.playground --pretrained --prompt "Net sales" --compare --seed 0

One sampled token (P prompt tokens, T the window, V = 4,096):

    ids (1, t)  --model-->  logits (1, t, V)  --last position-->  (V,)  / temperature
                --top-k-->  all but the k largest set to -inf  --softmax-->  probabilities  --draw-->  one id

The draw uses a CPU generator, so a seed repeats a completion exactly. Top-k 1
is greedy decoding. Generation stops at end-of-text: past it the model would
start an unrelated document.

WHAT THE OUTPUT IS. A language model trained on 10-K text writes text that
reads like a 10-K. It has no company, no year and no database behind a
sentence, so every figure it writes is invented. Each completion is printed
with that label, and with the numbers it contains listed as unverified.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import torch
import torch.nn.functional as F

from research.llm_lab.models.gpt import GPTConfig, QuantMindNanoGPT
from research.llm_lab.tokenizer.bpe import BPETokenizer
from research.llm_lab.training import checkpointing as ck

LAB = Path(__file__).resolve().parents[1]
RUN = LAB / "artifacts" / "checkpoints" / "pretrain_nano_2048"
TOKENIZER = LAB / "artifacts" / "datasets" / "pretrain" / "v1" / "tokenizers" / "bpe4096.json"
NUMBER = re.compile(r"\$?\d[\d,]*(?:\.\d+)?%?(?:\s(?:million|billion|thousand))?")
HELP = """\
  any text        continue it
  /next TEXT      the 10 most likely next tokens after TEXT (temperature 1, no top-k)
  /tokenize TEXT  the token ids and pieces of TEXT
  /compare TEXT   continue TEXT with best and final, same settings and seed
  /use NAME       switch checkpoint: {names}
  /temp X         temperature above 0 (now {temperature})
  /topk K         sample from the K most likely tokens; 0 for all, 1 for greedy (now {top_k})
  /tokens N       new tokens per completion (now {tokens})
  /seed N|off     repeat a completion exactly, or a new one each time (now {seed})
  /info           the loaded checkpoints
  /quit           leave (Ctrl-D works too)"""


@dataclass
class Session:
    models: dict[str, QuantMindNanoGPT]          # name -> model, in eval mode
    info: dict[str, dict]                        # name -> path, step, dev scores
    tokenizer: BPETokenizer
    tokenizer_path: Path
    active: str = "best"
    tokens: int = 60
    temperature: float = 0.8
    top_k: int | None = 40
    seed: int | None = None
    device: torch.device = field(default_factory=lambda: torch.device("cpu"))


def checkpoint_paths(run: Path = RUN, which: tuple[str, ...] = ("best", "final")) -> dict[str, Path]:
    """best.pt; final: latest.pt, the run's most recent state (else the highest kept step_<n>.pt); a number: step_<n>.pt."""
    out = {}
    for name in which:
        if name == "final":
            kept = sorted(run.glob("step_*.pt"))
            out[name] = run / "latest.pt" if (run / "latest.pt").exists() or not kept else kept[-1]
        elif name.isdigit():
            out[f"step {int(name)}"] = run / f"step_{int(name):06d}.pt"
        else:
            out[name] = run / f"{name}.pt"
    return out


def load_session(paths: dict[str, Path], tokenizer_path: Path | None = None, device: str = "cpu") -> Session:
    """Read the checkpoints (safe loader: tensors and plain values only) and the tokenizer they were trained with."""
    models, info, tokenizer_path = {}, {}, Path(tokenizer_path or TOKENIZER)
    for name, path in paths.items():
        if not path.exists():
            raise FileNotFoundError(f"{name} checkpoint not found: {path}\nTrain it first (training/pretrain.py) or pass --checkpoint")
        payload = ck.load(path)
        ck.check_tokenizer(payload, tokenizer_path)                    # refuses a tokenizer file other than the run's
        model = QuantMindNanoGPT(GPTConfig(**payload["model_config"]))
        model.load_state_dict(payload["state_dict"])
        models[name] = model.to(device).eval()
        dev = (payload.get("metrics") or {}).get("dev") or {}
        info[name] = {"path": path, "step": int(payload["step"]), "dev_loss": dev.get("dev_loss"),
                      "dev_bits_per_byte": dev.get("dev_bits_per_byte")}
    tokenizer = BPETokenizer.load(tokenizer_path)
    return Session(models, info, tokenizer, tokenizer_path, active=next(iter(models)), device=torch.device(device))


@torch.no_grad()
def sample(model, ids: list[int], n_new: int, temperature: float, top_k: int | None, seed: int | None,
           stop: int | None = None) -> tuple[list[int], bool]:
    """n_new token ids after `ids`, drawn one at a time (see the module notes). Returns (new ids, stopped at `stop`)."""
    if temperature <= 0:
        raise ValueError("temperature must be above 0")
    device = next(model.parameters()).device
    generator = torch.Generator().manual_seed(seed) if seed is not None else None
    idx = torch.tensor([ids], device=device)                                     # (1, P)
    new = []
    for _ in range(n_new):
        logits = model(idx[:, -model.cfg.block_size:])[0][0, -1].float().cpu() / temperature   # (V,)
        if top_k:
            floor = torch.topk(logits, min(top_k, logits.numel())).values[-1]
            logits = logits.masked_fill(logits < floor, float("-inf"))
        token = int(torch.multinomial(F.softmax(logits, dim=-1), 1, generator=generator))
        if token == stop:
            return new, True
        new.append(token)
        idx = torch.cat([idx, torch.tensor([[token]], device=device)], dim=1)
    return new, False


def numbers_in(text: str) -> list[str]:
    return [m.group(0).rstrip(",") for m in NUMBER.finditer(text)]


def label(text: str) -> str:
    numbers = numbers_in(text)
    tail = f"; its {len(numbers)} number(s) were generated, not looked up: {', '.join(numbers)}" if numbers else ""
    return f"  [unverified model generation, not a statement of fact{tail}]"


def complete(session: Session, prompt: str, name: str | None = None) -> dict:
    model = session.models[name or session.active]
    ids = session.tokenizer.encode(prompt) or [session.tokenizer.eot_id]       # an empty prompt: a document's start
    new, stopped = sample(model, ids, session.tokens, session.temperature, session.top_k, session.seed, session.tokenizer.eot_id)
    text = session.tokenizer.decode(new)
    return {"prompt": prompt, "text": text, "new_tokens": len(new), "end_of_text": stopped, "numbers": numbers_in(text)}


@torch.no_grad()
def next_tokens(session: Session, prompt: str, k: int = 10) -> list[tuple[int, str, float]]:
    """The k most likely next tokens after `prompt` under the active model: (id, piece, probability)."""
    ids = session.tokenizer.encode(prompt) or [session.tokenizer.eot_id]
    model = session.models[session.active]
    x = torch.tensor([ids[-model.cfg.block_size:]], device=session.device)       # (1, t)
    probs = F.softmax(model(x)[0][0, -1].float().cpu(), dim=-1)                   # (V,)
    top = torch.topk(probs, k)
    return [(int(i), session.tokenizer.token_text(int(i)), float(p)) for p, i in zip(top.values, top.indices)]


def tokenize(session: Session, text: str) -> dict:
    ids = session.tokenizer.encode(text)
    n_bytes = len(text.encode("utf-8"))
    return {"ids": ids, "pieces": [session.tokenizer.token_text(i) for i in ids], "tokens": len(ids), "bytes": n_bytes,
            "bytes_per_token": round(n_bytes / len(ids), 2) if ids else None}


def describe(session: Session) -> str:
    lines = []
    for name, i in session.info.items():
        dev = f", dev {i['dev_loss']:.4f} nats/token" if i["dev_loss"] is not None else ""
        mark = "  (active)" if name == session.active else ""
        lines.append(f"  {name:8} {i['path']}  step {i['step']}{dev}{mark}")
    m = session.models[session.active]
    lines.append(f"  model    {m.num_parameters():,} parameters, window {m.cfg.block_size:,} tokens, vocabulary "
                 f"{session.tokenizer.vocab_size:,} (BPE); runs on {session.device}, no external API")
    lines.append(f"  settings {session.tokens} new tokens, temperature {session.temperature}, top-k {session.top_k or 'off'}, "
                 f"seed {'off' if session.seed is None else session.seed}")
    return "\n".join(lines)


# --------------------------------------------------------------------------- #
#  Showing results, the interactive loop, one-shot use
# --------------------------------------------------------------------------- #
def show_completion(session: Session, prompt: str, write: Callable[[str], None], name: str | None = None) -> None:
    r = complete(session, prompt, name)
    write(prompt + r["text"] + ("  [end of text]" if r["end_of_text"] else ""))
    write(label(r["text"]))


def show_next(session: Session, prompt: str, write: Callable[[str], None]) -> None:
    write(f"  most likely next tokens after {prompt!r} ({session.active}):")
    for i, piece, p in next_tokens(session, prompt):
        write(f"    {p:6.1%}  id {i:5d}  {piece!r}")


def show_tokens(session: Session, text: str, write: Callable[[str], None]) -> None:
    t = tokenize(session, text)
    write(f"  {t['tokens']} tokens for {t['bytes']} bytes ({t['bytes_per_token']} bytes per token):")
    write("  " + " ".join(f"{i}:{p!r}" for i, p in zip(t["ids"], t["pieces"])))


def show_compare(session: Session, prompt: str, write: Callable[[str], None]) -> None:
    names = list(session.models)
    first = session.models[names[0]].state_dict()
    for name in names:
        write(f"  --- {name} (step {session.info[name]['step']})")
        show_completion(session, prompt, write, name)
    if len(names) > 1 and all(torch.equal(first[k], session.models[n].state_dict()[k]) for n in names[1:] for k in first):
        write("  (these checkpoints hold the same weights: dev improved until the last evaluation)")


def _number(kind: type, argument: str, command: str):
    try:
        return kind(argument)
    except ValueError:
        raise ValueError(f"{command} needs a number, for example: {command} {'0.8' if kind is float else '40'}") from None


def repl(session: Session, read: Callable[[str], str] = input, write: Callable[[str], None] = print) -> None:
    """The interactive loop. `read` and `write` are parameters so a test can drive it without a terminal."""
    write("QuantMind pretrained GPT playground: our own model, loaded from disk; nothing is trained and no API is called")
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
                show_completion(session, line, write)
            elif command in ("/quit", "/exit"):
                return
            elif command == "/help":
                write(HELP.format(names=", ".join(session.models), temperature=session.temperature,
                                  top_k=session.top_k or "off", tokens=session.tokens,
                                  seed="off" if session.seed is None else session.seed))
            elif command == "/info":
                write(describe(session))
            elif command == "/next":
                show_next(session, argument, write)
            elif command == "/tokenize":
                show_tokens(session, argument, write)
            elif command == "/compare":
                show_compare(session, argument, write)
            elif command == "/use":
                if argument not in session.models:
                    raise ValueError(f"no checkpoint named {argument!r}; loaded: {', '.join(session.models)}")
                session.active = argument
                write(f"  using {argument}")
            elif command == "/temp":
                value = _number(float, argument, command)
                if value <= 0:
                    raise ValueError("temperature must be above 0")
                session.temperature = value
                write(f"  temperature {value}")
            elif command == "/topk":
                value = _number(int, argument, command)
                if value < 0:
                    raise ValueError("top-k must be 0 (off) or more")
                session.top_k = value or None
                write(f"  top-k {value or 'off'}")
            elif command == "/tokens":
                value = _number(int, argument, command)
                if value < 1:
                    raise ValueError("tokens must be at least 1")
                session.tokens = value
                write(f"  {value} new tokens per completion")
            elif command == "/seed":
                session.seed = None if argument.strip() == "off" else _number(int, argument, command)
                write(f"  seed {'off' if session.seed is None else session.seed}")
            else:
                write(f"  unknown command {command!r}; /help lists the commands")
        except ValueError as error:
            write(f"  {error}")
        except KeyboardInterrupt:
            write("  interrupted")


def run(args, write: Callable[[str], None] = print) -> int:
    """playground.main --pretrained lands here with its parsed arguments."""
    which = tuple(args.which.split(",")) if args.which else ("best", "final")
    paths = {"checkpoint": Path(args.checkpoint)} if args.checkpoint else checkpoint_paths(Path(args.run_dir), which)
    try:
        session = load_session(paths, args.tokenizer, args.device)
    except (FileNotFoundError, ValueError, ck.CheckpointError) as error:
        write(str(error))
        return 1
    session.tokens = args.tokens if args.tokens is not None else 60
    session.temperature, session.seed = args.temperature, args.seed
    session.top_k = args.top_k or None
    if args.prompt is None:
        repl(session, write=write)
    elif args.next:
        show_next(session, args.prompt, write)
    elif args.tokenize:
        show_tokens(session, args.prompt, write)
    elif args.compare:
        show_compare(session, args.prompt, write)
    else:
        show_completion(session, args.prompt, write)
    return 0
