# Learning guide: financial instruction tuning

Code: `data/instruct.py` (the record format and its validator), `data/build_instruct_pilot.py` (the 100-record
pilot and the conversion of the Phase 3 SFT set). Tests: `tests/test_instruct.py`,
`tests/test_build_instruct_pilot.py`. Design document: [INSTRUCTION_DESIGN.md](../data/INSTRUCTION_DESIGN.md).

The `python run` blocks are executed by `tests/test_guides.py`. They run in order in one namespace, and each
must print exactly the text block that follows it. No model is trained here: this phase builds and checks the
data that Phase 5 would train on.

---

## 1. Intuition

A pretrained model continues text. Instruction tuning teaches it to answer a request instead: read the evidence
it is given, do the calculation, cite where each figure came from, and say so when the evidence does not answer
the question. The model learns the behaviour from examples, so every example must show exactly that behaviour.
One example that invents a cause teaches the model to invent causes.

So the lab treats an instruction record as a claim to be verified, not text to be collected. Each record
(schema `quantmind-instruct/1`) carries:

- **Evidence items**, each with an id `E<n>`, an entity, a period, a value with its unit, the moment it became
  public (`known_at`), and a source id.
- **The question**, and the time `as_of` at which it is asked.
- **The expected answer**, as a value with a unit, or an abstention with its reason.
- **A program** over evidence ids (`divide(E2, E1)`), which the validator re-executes.
- **The answer text** the model will learn to write. It cites `[E<n>]`, shows its `Program:`, and ends with
  `Answer:`. It must pass the grounding check of the [grounded generation guide](grounded_generation.md).

There are 13 task types. They range from a single calculation to a multi-turn conversation, a missing input,
and an abstention.

## 2. The maths

**The training pair.** A record becomes a chat: x = (system rules, evidence, question), y = the answer text.
Supervised fine-tuning maximises log p(y | x) over the answer tokens only. The loss is in the
[supervised fine-tuning guide](supervised_fine_tuning.md).

**Percent and percentage points.** For two margins m₀ and m₁:

$$\Delta_{\text{pp}} = 100\,(m_1 - m_0) \qquad\qquad \Delta_{\text{rel}} = \frac{m_1 - m_0}{m_0}$$

These are different numbers. Writing one under the other's name is one of the most common financial errors.

**What a printed figure means.** "$64.6 million" stands for every value in [64.55, 64.65] million: half a unit
of the last digit printed. The prompt prints each evidence value exactly to the dollar in millions
(`instruct.human`). An answer may then print a figure only as precisely as the prompt does, or the model is
taught to write digits it was never given. `validate()` checks this.

**Agreement of a program with its expected answer.** The program language rounds every step to 5 decimals,
as FinQA does. A program agrees when |computed − expected| ≤ max(10⁻⁴·|expected|, 10⁻⁵). The absolute term
matters for small rates: 0.019467 runs as 0.01947.

## 3. A numerical example by hand

QX1 Corp (synthetic) had operating income of $60 million on revenue of $400 million in FY2029, and $64.6 million
on $380 million in FY2028.

$$m_{2029} = \frac{60}{400} = 0.1500 = 15.00\%, \qquad m_{2028} = \frac{64.6}{380} = 0.1700 = 17.00\%$$

$$\Delta_{\text{pp}} = 15.00 - 17.00 = -2.00 \text{ percentage points}, \qquad \Delta_{\text{rel}} = \frac{0.15 - 0.17}{0.17} = -11.76\%$$

The correct sentence is "the margin fell by 2.00 percentage points". "Fell by 11.76 percentage points" is wrong
by a factor of almost six.

## 4. Run it

### 4.1 A record, and what the model is shown

```python run
import copy
from research.llm_lab.data import instruct

FY29 = {"start": "2029-01-01", "end": "2029-12-31", "fiscal_year": 2029, "fiscal_period": "FY"}
FY28 = {"start": "2028-01-01", "end": "2028-12-31", "fiscal_year": 2028, "fiscal_period": "FY"}

def fact(i, field, value, period, known):
    return {"id": i, "kind": "fact", "entity": {"ticker": "QX1", "name": "QX1 Corp (synthetic)"}, "field": field,
            "value": value, "unit": "USD", "period": period, "known_at": known, "source_id": "synthetic:guide"}

record = {
    "schema": instruct.SCHEMA, "id": "qi-guide-0001", "task": "margin", "synthetic": True, "split": "train",
    "as_of": "2030-03-14T22:00:00Z",
    "question": "What was QX1 Corp's operating margin in FY2029, and how did it change from FY2028?",
    "evidence": [fact("E1", "revenue", 400e6, FY29, "2030-02-20T21:00:00Z"),
                 fact("E2", "operating_income", 60e6, FY29, "2030-02-20T21:00:00Z"),
                 fact("E3", "revenue", 380e6, FY28, "2029-02-20T21:00:00Z"),
                 fact("E4", "operating_income", 64.6e6, FY28, "2029-02-20T21:00:00Z")],
    "turns": [],
    "expected": {"answer": 0.15, "unit": "fraction", "display": "15.00%", "abstain": False, "reason": None},
    "program": "divide(E2, E1)",
    "answer_text": ("In FY2029 operating income was $60 million [E2] on revenue of $400 million [E1], a margin of 15.00%. "
                    "In FY2028 it was $64.6 million [E4] on $380 million [E3], a margin of 17.00%. "
                    "The margin fell by 2.00 percentage points.\nProgram: divide(E2, E1)\nAnswer: 15.00%"),
    "validation": {"status": "synthetic", "checks": [], "verified_against": "the program"},
    "provenance": {"builder": "guide", "built_at": None, "sources": ["synthetic"], "licence": "synthetic"},
}
print("problems:", instruct.validate(record))
for message in instruct.to_messages(record)[1:]:
    print(f"[{message['role']}]\n{message['content']}\n")
```

```text
problems: []
[user]
As of 2030-03-14T22:00:00Z.
Evidence:
[E1] QX1 Corp (synthetic) (QX1) | revenue | FY2029 (2029-01-01 to 2029-12-31) | $400 million | public 2030-02-20T21:00:00Z | synthetic:guide
[E2] QX1 Corp (synthetic) (QX1) | operating_income | FY2029 (2029-01-01 to 2029-12-31) | $60 million | public 2030-02-20T21:00:00Z | synthetic:guide
[E3] QX1 Corp (synthetic) (QX1) | revenue | FY2028 (2028-01-01 to 2028-12-31) | $380 million | public 2029-02-20T21:00:00Z | synthetic:guide
[E4] QX1 Corp (synthetic) (QX1) | operating_income | FY2028 (2028-01-01 to 2028-12-31) | $64.6 million | public 2029-02-20T21:00:00Z | synthetic:guide

Question: What was QX1 Corp's operating margin in FY2029, and how did it change from FY2028?

[assistant]
In FY2029 operating income was $60 million [E2] on revenue of $400 million [E1], a margin of 15.00%. In FY2028 it was $64.6 million [E4] on $380 million [E3], a margin of 17.00%. The margin fell by 2.00 percentage points.
Program: divide(E2, E1)
Answer: 15.00%
```

The system message (omitted above, `instruct.SYSTEM`) states the rules: use only the evidence, cite it, show the
program, finish with `Answer:`, say "Insufficient information" when the evidence does not answer, and give no
advice or forecasts. Every evidence line says when the item became public. The `as_of` line says when the
question is asked, so "what is known now" is part of the input.

### 4.2 Six ways to break it, and what the validator says

```python run
def broken(answer=None, program=None, published=None, ticker=None):
    r = copy.deepcopy(record)
    if answer is not None:
        r["answer_text"] = answer
    if program is not None:
        r["program"] = program
    if published is not None:
        r["evidence"][1]["known_at"] = published
    if ticker is not None:
        for e in r["evidence"]:
            e["entity"]["ticker"] = ticker
    return r

text = record["answer_text"]
cases = {
    "wrong denominator": broken(program="divide(E2, E3)"),
    "published after as_of": broken(published="2030-03-20T21:00:00Z"),
    "invented cause": broken(answer=text.replace("points.", "points because of higher wages.")),
    "relative change called points": broken(answer=text.replace("2.00 percentage points", "11.76 percentage points")),
    "period named after two figures": broken(answer="Operating income was $60 million [E2] on revenue of $400 million [E1] "
                                                    "in FY2029, against $64.6 million [E4] on $380 million [E3] in FY2028.\n"
                                                    "Program: divide(E2, E1)\nAnswer: 15.00%"),
    "synthetic ticker with no digit": broken(ticker="QXA"),
}
for name, r in cases.items():
    problems = instruct.validate(r)
    print(f"{name}: {len(problems)} problem(s)\n    {problems[0]}")
```

```text
wrong denominator: 1 problem(s)
    program gives 0.15789, expected 0.15
published after as_of: 2 problem(s)
    E2: published 2030-03-20T21:00:00Z, after as_of 2030-03-14T22:00:00Z (future leakage)
invented cause: 1 problem(s)
    the reference answer fails grounding: unsupported_cause 'The margin fell by 2.00 percentage points because of higher wages.'
relative change called points: 1 problem(s)
    the reference answer fails grounding: unsupported_number '11.76 percentage points'
period named after two figures: 1 problem(s)
    the reference answer fails grounding: wrong_period '$64.6 million (FY2029)'
synthetic ticker with no digit: 4 problem(s)
    E1: a synthetic ticker must contain a digit so it cannot be a real one
```

Five of the six are real defects. The fifth, "period named after two figures", is a correct sentence. The
validator still refuses it, because it binds a figure to a period by position: the first period within 30
characters after the figure, unless another figure comes first, and otherwise the nearest period before it.
"$64.6 million … on $380 million … in FY2028" binds $64.6 million to the FY2029 named earlier. The pilot's
answers therefore name the period first ("In FY2028 it was …"). A model trained on them learns a wording the
checker reads correctly. The limitation remains for other wordings, and is listed in
[ANTI_HALLUCINATION.md](../evaluation/ANTI_HALLUCINATION.md).

### 4.3 An abstention is an answer too

```python run
abstain = copy.deepcopy(record)
abstain.update(task="abstention", program=None,
               question="What will QX1 Corp's operating margin be in FY2030?",
               expected={"answer": None, "unit": None, "display": None, "abstain": True,
                         "reason": "a forecast: no evidence covers FY2030"},
               answer_text="Insufficient information: the evidence gives results for FY2028 and FY2029 [E1, E2, E3, E4] "
                           "and no forecast, so FY2030 cannot be answered.")
print("problems:", instruct.validate(abstain))
print(len(instruct.TASKS), "task types:", ", ".join(instruct.TASKS))
```

```text
problems: []
13 task types: calculation, revenue_growth, margin, cash_flow, debt, earnings_interpretation, statement_comparison, risk_identification, multi_turn, explanation, missing_information, abstention, daily_briefing
```

A model that has only seen answerable questions learns that every question has an answer. The pilot therefore
includes `missing_information` and `abstention` records. The reward then measures the opposite failure, an
unnecessary refusal ([reward functions guide](reward_functions.md)).

## 5. Limitations

- **The pilot is a format test.** Its 100 records (94 real, 6 synthetic) show that the format and the validator
  work. They are far too few to fine-tune on.
- **The converted set has its sources' habits.** 24,270 train and 3,102 dev records come from FinQA, ConvFinQA
  and TAT-QA. TAT-QA's span answers often state a computed figure without the calculation. That is correct by
  its standard, and 41 such answers are refused by this validator.
- **Templates teach templates.** Rule-built answer texts are uniform, so a model can learn the template rather
  than the reasoning. Dev questions must therefore come from companies not in train.
- **The validator is lexical.** It checks figures, periods, entities, citations and a list of phrases. An answer
  can pass it and still mislead, for example by choosing which true figures to mention.
- **Who may write the targets matters.** Targets are human-written (the QA datasets) or built by rules from
  filings. They are not generated by Claude: Anthropic's terms restrict using outputs to develop competing
  models.

## 6. Common mistakes

- Teaching only answerable questions, then being surprised that the model never abstains.
- Writing an answer more precisely than the prompt prints its inputs.
- Mixing percent and percentage points, or a fraction (0.15) and a percent (15%), in one dataset.
- Leaving `as_of` out, so the model cannot know that a later period is the future.
- Trusting a dataset's gold answers. FinQA has annotation errors. One gold answer of the ILMN tasks is wrong by
  orders of magnitude, so the validator re-executes every program.

## 7. Interview questions

1. **Why must the answer cite evidence ids?** A citation lets a program check each figure against the item it
   claims to come from, including the period and the company. Without citations the check can only ask whether
   the number appears anywhere.
2. **A margin went from 17% to 15%. By how much did it change?** −2 percentage points, which is −11.76% in
   relative terms. Say which you mean.
3. **Why re-execute the program when the dataset already has a gold answer?** Gold answers contain arithmetic
   and annotation errors. A record whose program does not give its answer is refused rather than learned.
4. **Why print `as_of` and each item's publication time in the prompt?** Without them, "the latest" and "the
   future" are undefined. With them, an answer that uses an item published after `as_of` is detectably wrong.
5. **Why does a synthetic ticker need a digit?** So that a synthetic figure can never be mistaken for a real
   company's observation, in the dataset or in a model's output.
6. **What share of abstentions should the data contain?** Enough for the behaviour to be learned. The right
   share is then set by measurement: unnecessary refusals and wrong answers on a dev set, both counted.
