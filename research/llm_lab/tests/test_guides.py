"""
Tests for the learning guides of Phase 3.7 and Phase 4A to 4C (docs/guides/): each guide has the parts the brief asks for, and every
```python run block executes and prints exactly the ```text block that follows it.

The blocks of one guide run in order, in one namespace, from the repository root, like cells of a notebook.
They read no downloaded or generated file, so they run on a fresh clone. A guide whose code changes behaviour
fails here, instead of teaching an output the code no longer gives.
"""

import contextlib
import io
import re
from pathlib import Path

import pytest

GUIDES = Path(__file__).resolve().parents[1] / "docs" / "guides"
REQUIRED = ("dataset_engineering", "financial_instruction_tuning", "data_leakage", "reward_functions",
            "grounded_generation", "financial_hallucinations", "context_windows", "supervised_fine_tuning",
            "rl_prerequisites", "training_performance", "pretraining", "batch_size_and_optimization")
PARTS = {"intuition": r"^## 1\. Intuition$", "maths": r"^## 2\. The maths$",
         "numerical example": r"^## 3\. A numerical example by hand$", "executable code": r"^## 4\. Run it$",
         "limitations": r"^## \d+\. Limitations$", "interview questions": r"^## \d+\. Interview questions$"}
BLOCK = re.compile(r"```python run\n(.*?)```[ \t]*\n\s*```text\n(.*?)```", re.S)


def normalise(text: str) -> str:
    return "\n".join(line.rstrip() for line in text.strip("\n").split("\n"))


def blocks(name: str) -> list[tuple[str, str]]:
    return BLOCK.findall((GUIDES / f"{name}.md").read_text(encoding="utf-8"))


@pytest.mark.parametrize("name", REQUIRED)
def test_each_guide_has_every_part_and_each_example_its_expected_output(name):
    text = (GUIDES / f"{name}.md").read_text(encoding="utf-8")
    missing = [part for part, heading in PARTS.items() if not re.search(heading, text, re.M)]
    assert not missing, f"{name}.md lacks: {missing}"
    assert blocks(name), f"{name}.md has no python run block"
    assert text.count("```python run") == len(blocks(name)), f"{name}.md: a python run block has no text block after it"
    assert "PENDING" not in text, f"{name}.md: an expected output was never filled in"


@pytest.mark.parametrize("name", REQUIRED)
def test_the_examples_print_what_the_guide_says_they_print(name):
    namespace = {"__name__": f"guide_{name}"}
    for k, (code, expected) in enumerate(blocks(name), 1):
        printed = io.StringIO()
        with contextlib.redirect_stdout(printed):
            exec(compile(code, f"{name}.md, block {k}", "exec"), namespace)
        assert normalise(printed.getvalue()) == normalise(expected), f"{name}.md, block {k}"
