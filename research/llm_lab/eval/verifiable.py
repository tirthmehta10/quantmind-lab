"""
Rewards a program can check.

Reinforcement learning optimises whatever the reward measures, including its
mistakes. A reward given by another language model can be flattered; a reward
computed by a program cannot be argued with. For financial question answering
almost everything that matters can be computed:

  format      did the answer arrive in the agreed shape?
  executes    does the stated calculation run?
  grounded    is every number it uses actually in the report it was given?
  consistent  is the stated answer the result of the stated calculation?
  correct     does that result equal the reference answer?

The agreed shape of an answer (what supervised fine-tuning teaches first and
what the reward then scores) is two lines:

    Program: subtract(206588, 181001), divide(#0, 181001)
    Answer: 0.14136

The program language is FinQA's (Chen et al., 2021). A program is a list of
steps; #0 means "the result of step 0":

    add(a, b)  subtract(a, b)  multiply(a, b)  divide(a, b)  exp(a, b)
    greater(a, b)                     -> yes / no
    table_sum(row name, none)  table_average  table_max  table_min
    const_100, const_1000, const_m1   -> 100, 1000, -1          "5%" -> 0.05

TAT-QA writes its calculations as ordinary arithmetic, "(44.1 - 56.7) / 56.7".
Those go on a "Calculation:" line and are evaluated by a small parser that
accepts numbers, + - * / and brackets and nothing else (no names, no calls).

Worked example. Context: cash from operations 206,588 (2009) and 181,001
(2008). Question: the percentage change.
    program   subtract(206588, 181001), divide(#0, 181001)
    step 0    206588 - 181001 = 25587
    step 1    25587 / 181001  = 0.14136
    grounded  both operands are in the context: 2 of 2
    correct   0.14136 equals the reference
A model that writes "Answer: 0.14136" with a program that computes something
else scores on `correct` but loses `consistent`: it got the number from
somewhere other than its own reasoning.

Why the weights matter. The total is a weighted sum, and a policy will find
the cheapest way to raise it. build_rl.py therefore measures what trivial
policies earn (say nothing; always answer "yes"; repeat a number from the
context) and the weights are set so that none of them is worth more than a
small fraction of an honest answer. One of them is "tidy but wrong on
purpose": a well-formed, grounded, self-consistent program that computes
nothing useful. It earns the shaping part of the reward (0.30) and nothing
else. That floor is deliberate: when every sample in a group is wrong, the
tidy ones should still be preferred, which gives early training a direction.
It is also the number to watch: a trained policy whose mean reward sits near
0.30 has learned the format and nothing more.
"""

from __future__ import annotations

import ast
import math
import re

WEIGHTS = {"format": 0.05, "executes": 0.05, "grounded": 0.10, "consistent": 0.10, "correct": 0.70}
_STEP = re.compile(r"\s*([a-z_]+)\s*\(([^()]*)\)\s*,?")
_NUMBER_IN_TEXT = re.compile(r"(?<![\w.])-?\d[\d,]*(?:\.\d+)?%?")
_LINE = {"program": re.compile(r"^\s*program\s*:\s*(.+?)\s*$", re.I | re.M),
         "calculation": re.compile(r"^\s*calculation\s*:\s*(.+?)\s*$", re.I | re.M),
         "answer": re.compile(r"^\s*answer\s*:\s*(.+?)\s*$", re.I | re.M),
         "scale": re.compile(r"^\s*scale\s*:\s*(.+?)\s*$", re.I | re.M)}
ALLOWED_CONSTANTS = (0.0, 1.0, 2.0, 3.0, 4.0, 10.0, 12.0, 100.0, 365.0, 1000.0, 10000.0, 1000000.0, 1000000000.0, -1.0)


class ProgramError(ValueError):
    """The program cannot be parsed or executed."""


def to_number(text) -> float | None:
    """
    One number written the way reports write them, or None.
      '3.8' -> 3.8   '$ 6,427' -> 6427.0   '12.5%' -> 0.125   '(23,158)' -> -23158.0
      'const_100' -> 100.0   'const_m1' -> -1.0   '$ -23158 ( 23158 )' -> -23158.0   'n/a' -> None
    """
    if isinstance(text, (int, float)) and not isinstance(text, bool):
        return float(text)
    s = str(text).strip().lower().replace("$", "").replace(",", "").strip()
    if s.startswith("const_"):
        s = s[6:]
        s = "-1" if s == "m1" else s
    negative = s.startswith("(") and s.endswith(")")                # accountants write negatives in brackets
    if negative:
        s = s[1:-1].strip()
    else:
        s = s.split("(")[0].strip()                                 # '-23158 ( 23158 )': the bracket repeats the figure
    percent = s.endswith("%")
    s = s[:-1].strip() if percent else s
    try:
        value = float(s)
    except ValueError:
        return None
    if not math.isfinite(value):
        return None
    value = value / 100.0 if percent else value
    return -value if negative else value


def numbers_in(text: str) -> list[float]:
    """Every number that appears in a text, as written: '12.5%' gives 12.5 (the reward accepts either reading of a percent)."""
    out = []
    for token in _NUMBER_IN_TEXT.findall(text):
        value = to_number(token.rstrip("%"))
        if value is not None:
            out.append(value)
    return out


def close(a: float, b: float, rel: float = 1e-3, abs_tol: float = 1e-5) -> bool:
    return abs(a - b) <= max(abs_tol, rel * abs(b))


# ------------------------------------------------------------- programs
def parse_program(program: str) -> list[tuple[str, list[str]]]:
    """'subtract(5, 3), divide(#0, 3)' -> [('subtract', ['5', '3']), ('divide', ['#0', '3'])]"""
    text = program.strip()
    steps, position = [], 0
    while position < len(text):
        match = _STEP.match(text, position)
        if not match:
            if not steps and to_number(text) is not None:           # a bare number is a complete answer
                return [("value", [text])]
            raise ProgramError(f"cannot read the program at: {text[position:position + 30]!r}")
        steps.append((match.group(1), [a.strip() for a in match.group(2).split(",")]))
        position = match.end()
    if not steps:
        raise ProgramError("empty program")
    return steps


def _row_values(table: list[list[str]], name: str) -> list[float]:
    for row in table:
        if row and str(row[0]).strip().lower() == name.strip().lower():
            values = [to_number(cell) for cell in row[1:]]
            if any(v is None for v in values) or not values:
                raise ProgramError(f"row {name!r} has cells that are not numbers")
            return values
    raise ProgramError(f"no table row named {name!r}")


def execute(program: str, table: list[list[str]] | None = None) -> float | str:
    """Run a FinQA program. Returns a number rounded to 5 decimals, or 'yes'/'no' for a comparison."""
    results: list[float | str] = []

    def value(arg: str) -> float:
        if arg.startswith("#"):
            try:
                earlier = results[int(arg[1:])]
            except (ValueError, IndexError):
                raise ProgramError(f"{arg} refers to a step that does not exist yet") from None
            if isinstance(earlier, str):
                raise ProgramError(f"{arg} is a yes/no result, not a number")
            return earlier
        number = to_number(arg)
        if number is None:
            raise ProgramError(f"{arg!r} is not a number")
        return number

    for op, args in parse_program(program):
        try:
            if op == "value":
                results.append(value(args[0]))
            elif op in ("table_sum", "table_average", "table_max", "table_min"):
                row = _row_values(table or [], args[0])
                results.append({"table_sum": sum(row), "table_average": sum(row) / len(row), "table_max": max(row),
                                "table_min": min(row)}[op])
            elif op in ("add", "subtract", "multiply", "divide", "exp", "greater"):
                if len(args) != 2:
                    raise ProgramError(f"{op} takes two arguments")
                a, b = value(args[0]), value(args[1])
                results.append({"add": lambda: a + b, "subtract": lambda: a - b, "multiply": lambda: a * b,
                                "divide": lambda: a / b, "exp": lambda: a ** b,
                                "greater": lambda: "yes" if a > b else "no"}[op]())
            else:
                raise ProgramError(f"unknown operation {op!r}")
        except (ZeroDivisionError, OverflowError) as e:
            raise ProgramError(f"{op}: {e}") from None
    final = results[-1]
    if isinstance(final, str):
        return final
    if isinstance(final, complex) or not math.isfinite(final):
        raise ProgramError("the result is not a finite number")
    return round(final, 5)


def operands(program: str) -> list[float]:
    """The literal numbers a program uses (not step references, not row names, not constants)."""
    out = []
    for op, args in parse_program(program):
        if op.startswith("table_"):
            continue
        for arg in args:
            if not arg.startswith("#") and not arg.lower().startswith("const_"):
                number = to_number(arg)
                if number is not None:
                    out.append(number)
    return out


_OPS = {ast.Add: lambda a, b: a + b, ast.Sub: lambda a, b: a - b, ast.Mult: lambda a, b: a * b, ast.Div: lambda a, b: a / b}


def evaluate_expression(expression: str) -> float:
    """
    Ordinary arithmetic: numbers, + - * /, brackets. Anything else is refused,
    so text from a dataset or a model can never run code.
    '(44.1 - 56.7) / 56.7' -> -0.22222   '1,890 - 1,675' -> 215.0   '5%' -> 0.05
    """
    text = expression.replace(",", "").replace("$", "").replace("[", "(").replace("]", ")").strip()
    text = re.sub(r"(\d+(?:\.\d+)?)\s*%", r"(\1/100)", text)

    def walk(node) -> float:
        if isinstance(node, ast.Expression):
            return walk(node.body)
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
            return float(node.value)
        if isinstance(node, ast.BinOp) and type(node.op) in _OPS:
            return _OPS[type(node.op)](walk(node.left), walk(node.right))
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.UAdd)):
            return -walk(node.operand) if isinstance(node.op, ast.USub) else walk(node.operand)
        raise ProgramError("only numbers, + - * / and brackets are allowed")

    try:
        result = walk(ast.parse(text, mode="eval"))
    except (SyntaxError, ZeroDivisionError, RecursionError, MemoryError, ValueError) as e:
        raise ProgramError(f"cannot evaluate {expression[:40]!r}: {type(e).__name__}") from None
    if not math.isfinite(result):
        raise ProgramError("the result is not a finite number")
    return result


def expression_operands(expression: str) -> list[float]:
    return numbers_in(expression.replace("%", ""))


# -------------------------------------------------------------- answers
def extract(output: str) -> dict:
    """The Program / Calculation / Answer lines of a model's output (the LAST of each), or None where absent."""
    found = {}
    for name, pattern in _LINE.items():
        matches = pattern.findall(output or "")
        found[name] = matches[-1].strip() if matches else None
    return found


def answers_match(predicted, gold, decimals: int | None = None) -> bool:
    """
    yes/no answers by word; numbers within 0.1% (or 0.00001 near zero), after
    reading '$', ',' and '%'. Where the reference was rounded by its annotator
    to `decimals` places (TAT-QA writes -22.22 for -22.2222...), a prediction
    that rounds to the same figure also counts.
    """
    if isinstance(gold, str) and gold.strip().lower() in ("yes", "no"):
        return str(predicted).strip().lower().rstrip(".") == gold.strip().lower()
    p, g = to_number(predicted), to_number(gold)
    if p is None or g is None:
        return False
    return close(p, g) or (decimals is not None and round(p, decimals) == round(g, decimals))


def grounded_share(used: list[float], context_numbers: list[float]) -> float:
    """
    Share of the numbers a calculation uses that can be found in the context,
    matched exactly (a figure copied from a report is copied digit for digit).
    A context figure of 12.5 (written '12.5%') also supports 0.125. Constants
    such as 100 or 12 are allowed and neither help nor hurt. A calculation
    with no figure from the context at all scores 0: arithmetic on constants
    is not evidence of having read anything.
    """
    exact = lambda a, b: close(a, b, rel=1e-9, abs_tol=1e-9)
    in_context = lambda x: any(exact(x, c) or exact(x, c / 100.0) or exact(x, -c) for c in context_numbers)
    found = sum(in_context(x) for x in used)
    judged = [x for x in used if in_context(x) or not any(exact(x, c) for c in ALLOWED_CONSTANTS)]
    return found / len(judged) if found else 0.0


def reward(output: str, task: dict, weights: dict[str, float] = WEIGHTS) -> dict:
    """
    Score one model output against one task.
    task: {"answer": number or 'yes'/'no', "table": rows or None, "context_numbers": [...],
           optional "answer_decimals": places the reference was rounded to,
           optional "scale": 'percent', 'million', ... which must then be stated on a "Scale:" line}
    Returns every component in [0, 1] and their weighted "total".
    """
    decimals = task.get("answer_decimals")
    parts = dict.fromkeys(weights, 0.0)
    found = extract(output)
    stated = found["answer"]
    work = ("program", found["program"]) if found["program"] else ("calculation", found["calculation"]) if found["calculation"] else None
    parts["format"] = 1.0 if stated is not None and work is not None else 0.5 if stated is not None else 0.0
    computed = None
    if work:
        kind, text = work
        try:
            computed = execute(text, task.get("table")) if kind == "program" else round(evaluate_expression(text), 5)
            used = operands(text) if kind == "program" else expression_operands(text)
            parts["executes"] = 1.0
            parts["grounded"] = grounded_share(used, task.get("context_numbers", []))
        except ProgramError:
            computed = None
    if computed is not None and stated is not None:
        stated_places = len(stated.split(".")[1].rstrip("%")) if "." in stated else 0      # a stated answer may be a rounding
        parts["consistent"] = 1.0 if answers_match(computed, stated, stated_places if decimals is not None else None) else 0.0
    final = computed if computed is not None else stated
    right_scale = not task.get("scale") or (found["scale"] or "").strip().lower() == task["scale"]
    if final is not None and right_scale and answers_match(final, task["answer"], decimals):
        parts["correct"] = 1.0
    total = sum(weights[k] * parts[k] for k in weights)
    return {**parts, "total": round(total, 4), "final": final}


TRIVIAL_POLICIES = {
    "says nothing": lambda task: "",
    "always yes": lambda task: "Answer: yes",
    "always zero": lambda task: "Program: subtract(1, 1)\nAnswer: 0",
    "tidy but wrong on purpose": lambda task: (
        "Program: subtract({0}, {0})\nAnswer: 0".format(task["context_numbers"][0] if task.get("context_numbers") else 1)),
    "repeats the first number in the context": lambda task: (
        f"Answer: {task['context_numbers'][0]}" if task.get("context_numbers") else "Answer: 0"),
    "right answer, no work shown": lambda task: f"Answer: {task['answer']}",
    "right answer, unrelated program": lambda task: f"Program: add(1, 1)\nAnswer: {task['answer']}",
    "the reference solution": lambda task: task["reference_output"],
}


def audit(tasks: list[dict], weights: dict[str, float] = WEIGHTS) -> dict[str, float]:
    """Mean total reward of each trivial policy over the tasks. The reference solution should score 1.0."""
    return {name: round(sum(reward(policy(t), t, weights)["total"] for t in tasks) / max(1, len(tasks)), 4)
            for name, policy in TRIVIAL_POLICIES.items()}
