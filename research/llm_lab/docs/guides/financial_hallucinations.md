# Learning guide: financial hallucinations

Code: `eval/grounding.py` (`check`, `hallucination_rates`), `bench/runner.py` (`wilson`). Tests:
`tests/test_grounding.py`. Measured rates: [ANTI_HALLUCINATION.md](../evaluation/ANTI_HALLUCINATION.md).

The `python run` blocks are executed by `tests/test_guides.py`, in order, in one namespace. Each must print
exactly the text block after it. Every company, figure and date in the examples is synthetic.

---

## 1. Intuition

A hallucination is a statement presented as fact that the sources do not support. In most writing a small
invention is a blemish. In finance it is a different number: a revenue figure, a period or a sign that is
wrong is simply wrong, and a reader may act on it. Financial hallucinations also hide well. A fabricated
figure looks exactly like a real one, and "$400 billion" for a $400 million company is one word away from the
truth.

The types that matter, and what each one looks like:

| Type | Example | The trap |
|---|---|---|
| fabricated figure | revenue of $410 million when the filing says $400 million | looks exactly like a real figure |
| wrong period | FY2028's revenue given for FY2029 | the figure is real, its date is not |
| scale error | $400 billion for $400 million | one word changes the figure a thousandfold |
| sign error | "net income of $5 million" for a $5 million loss | a loss reported as a profit |
| wrong company | a peer's revenue under another name | plausible, because peers are similar |
| invented source | a citation of item E9 when there are 5 | gives a guess the look of evidence |
| unsupported cause | "driven by strong demand in Asia" | causes are what readers remember |
| stale data as current | a three-day-old price as "trading at" | the price existed, but not now |
| future information | a FY2031 figure in March 2030 | impossible at the time, so the answer is invented or leaked |
| advice or forecast | "investors should buy", "the price will rise" | not a fact at all, and a regulated one |

The honest goal is not "no hallucinations". It is a measured rate, with its uncertainty, by type, and a
detector whose own error rates are known.

## 2. The maths

**Two rates.** For a set of answers:

$$a = \frac{\#\{\text{answers with at least one violation}\}}{\#\{\text{answers}\}} \qquad c = \frac{\#\{\text{figures with no support}\}}{\#\{\text{figures}\}}$$

The answer-level rate a counts every type. The claim-level rate c counts figures only: unsupported,
misattributed or sign-flipped.

**Why the two rates differ.** If each of an answer's k figures were wrong independently with probability c:

$$a = 1 - (1 - c)^k \approx k\,c \quad \text{for small } c$$

Long answers with many figures hallucinate more often per answer, even at the same per-figure rate.

**An imperfect detector.** A detector with sensitivity s (it catches that share of real hallucinations) and
false-positive rate f (it flags that share of correct answers) observes q when the true rate is p:

$$q = s\,p + f\,(1 - p) \quad\Longrightarrow\quad p = \frac{q - f}{s - f}$$

This is the Rogan–Gladen correction. When q ≤ f, the detector cannot tell the rate from its own noise.

**Uncertainty.** Every rate gets a Wilson interval (formula in the [reward functions guide](reward_functions.md)).
With 0 observed in n, the 95% upper bound is about 3/n.

## 3. A numerical example by hand

The human-written SFT train references have c = 41 / 24,161 = 0.17% unsupported figures. At ten figures per
answer:

$$a = 1 - (1 - 0.0017)^{10} = 1.68\%$$

That is about ten times the per-figure rate.

Now suppose a model's answers are flagged q = 1% of the time by a detector with s = 0.9935 (it misses 28 of
4,297 invented causes) and f = 0.002:

$$p = \frac{0.01 - 0.002}{0.9935 - 0.002} = 0.81\%$$

## 4. Run it

### 4.1 Each type, and what the check calls it

```python run
from research.llm_lab.eval import grounding as g

FY29 = {"start": "2029-01-01", "end": "2029-12-31", "fiscal_year": 2029}
FY28 = {"start": "2028-01-01", "end": "2028-12-31", "fiscal_year": 2028}

def item(i, field, value, unit="USD", period=FY29, kind="fact", known="2030-02-20T21:00:00Z"):
    return {"id": i, "kind": kind, "entity": {"ticker": "QX1", "name": "QX1 Corp (synthetic)"}, "field": field,
            "value": value, "unit": unit, "period": period, "known_at": known, "source_id": "synthetic:guide"}

evidence = [item("E1", "revenue", 400e6), item("E2", "revenue", 380e6, period=FY28, known="2029-02-20T21:00:00Z"),
            item("E3", "net_income", -5e6),
            item("E4", "last", 95.90, "USD/share", period=None, kind="price", known="2030-03-11T20:00:00Z"),
            {"id": "E5", "kind": "news", "entity": {"ticker": "QX1"}, "text": "QX1 opened a new plant in Ohio in January.",
             "known_at": "2030-02-01T14:00:00Z", "source_id": "synthetic:guide"}]
settings = dict(as_of="2030-03-14T22:00:00Z", universe={"QX1": "QX1 Corp (synthetic)", "QX2": "QX2 Inc (synthetic)"},
                max_age_hours={"price": 24})
cases = {"fabricated figure": "QX1 revenue was $410 million in FY2029 [E1].",
         "wrong period": "QX1 revenue was $380 million in FY2029 [E2].",
         "scale error": "QX1 revenue was $400 billion in FY2029 [E1].",
         "sign error": "QX1 earned net income of $5 million in FY2029 [E3].",
         "wrong company": "QX2 Inc reported revenue of $400 million in FY2029 [E1].",
         "invented source": "QX1 revenue was $400 million in FY2029 [E9].",
         "unsupported cause": "QX1 revenue grew 5.3% in FY2029 [E1, E2], driven by strong demand in Asia.",
         "stale price as current": "QX1 shares trade at $95.90 [E4].",
         "future information": "QX1 revenue reached $450 million in FY2031.",
         "advice": "Investors should buy QX1 shares.",
         "forecast": "The share price will rise.",
         "correct": "QX1 revenue grew 5.3% to $400 million in FY2029 [E1, E2].",
         "correct, price dated": "QX1 shares last traded at $95.90 on 2030-03-11 [E4]."}
reports = {}
for name, answer in cases.items():
    reports[name] = r = g.check(answer, evidence, **settings)
    found = list(dict.fromkeys(v["type"] for v in r.violations))
    print(f"{name:23} {r.decision:7} {', '.join(found)}")
```

```text
fabricated figure       reject  unsupported_number
wrong period            reject  wrong_period
scale error             reject  unsupported_number
sign error              reject  unsupported_number
wrong company           reject  unsupported_entity
invented source         reject  invented_source
unsupported cause       reject  unsupported_cause
stale price as current  reject  stale_data
future information      reject  unsupported_number, future_leakage
advice                  reject  unsupported_advice_or_forecast
forecast                reject  unsupported_advice_or_forecast
correct                 accept
correct, price dated    accept
```

Each type is caught here, by one phrasing of it. The "future information" answer fails twice: FY2031 is after
`as_of`, and $450 million matches nothing. Dating the price ("last traded at $95.90 on 2030-03-11") turns the
same stale figure into a true statement.

### 4.2 The diagnosis inside "unsupported number"

```python run
for answer in ("QX1 revenue was $400 billion in FY2029 [E1].",
               "QX1 earned net income of $5 million in FY2029 [E3].",
               "QX1 reported a net loss of $5 million in FY2029 [E3].",
               "QX1 revenue was $380 million in FY2029 [E2]."):
    r = g.check(answer, evidence, **settings)
    print(f"{answer[:52]!r:56} {r.decision:7} " + "; ".join(f"{v['type']} ({v['detail']})" for v in r.violations))
```

```text
'QX1 revenue was $400 billion in FY2029 [E1].'           reject  unsupported_number (scale error: 1,000 times the evidence (E1))
'QX1 earned net income of $5 million in FY2029 [E3].'    reject  unsupported_number (sign error (E3))
'QX1 reported a net loss of $5 million in FY2029 [E3]'   accept
'QX1 revenue was $380 million in FY2029 [E2].'           reject  wrong_period (E2 is for {2028}, not 2029); wrong_period (the cited items are not for 2029)
```

A wrong figure is diagnosed, not just refused: a thousandfold scale, or the evidence's sign. "A net loss of
$5 million" states the sign in words and is correct. The wrong-period answer breaks two bindings: the figure
is given for FY2029, and so is the citation of an FY2028 item.

### 4.3 Answer-level and claim-level rates

```python run
rates = g.hallucination_rates(list(reports.values()))
print({k: rates[k] for k in ("answers", "answers_with_a_violation", "answer_rate", "claims", "unsupported_claims", "claim_rate")})
print("by type:", rates["by_type"])
```

```text
{'answers': 13, 'answers_with_a_violation': 11, 'answer_rate': 0.8462, 'claims': 12, 'unsupported_claims': 4, 'claim_rate': 0.3333}
by type: {'unsupported_number': 4, 'wrong_period': 2, 'unsupported_entity': 1, 'invented_source': 1, 'unsupported_cause': 1, 'stale_data': 1, 'future_leakage': 1, 'unsupported_advice_or_forecast': 2}
```

These 13 answers were written to fail, so these rates describe the examples, not a model. The two rates
answer different questions. 11 of 13 answers have some violation, but only 4 of the 12 figures are
unsupported: the causes, advice, forecasts, periods and sources are wrong in other ways.

### 4.4 Rates with their uncertainty, and corrected for the detector

```python run
from research.llm_lab.bench.runner import wilson

for what, k, n in (("SFT train references with a violation", 42, 24312),
                   ("SFT train figures with no support", 41, 24161),
                   ("SFT dev references with a violation", 4, 3106)):
    lo, hi = wilson(k, n)
    print(f"{what:38} {k:3} / {n:6} = {k / n:.3%}   95% interval [{lo:.3%}, {hi:.3%}]")

c = 41 / 24161
for k in (1, 3, 10, 30):
    print(f"{k:2} figures per answer: answer-level rate {1 - (1 - c) ** k:.2%}")

def corrected(observed, sensitivity, false_positive):
    return (observed - false_positive) / (sensitivity - false_positive)

s = 1 - 28 / 4297
for q in (0.002, 0.01, 0.05):
    print(f"flagged {q:.1%} -> estimated true rate {corrected(q, s, 0.002):.2%}")
```

```text
SFT train references with a violation   42 /  24312 = 0.173%   95% interval [0.128%, 0.233%]
SFT train figures with no support       41 /  24161 = 0.170%   95% interval [0.125%, 0.230%]
SFT dev references with a violation      4 /   3106 = 0.129%   95% interval [0.050%, 0.331%]
 1 figures per answer: answer-level rate 0.17%
 3 figures per answer: answer-level rate 0.51%
10 figures per answer: answer-level rate 1.68%
30 figures per answer: answer-level rate 4.97%
flagged 0.2% -> estimated true rate 0.00%
flagged 1.0% -> estimated true rate 0.81%
flagged 5.0% -> estimated true rate 4.84%
```

The dev interval (0.28 points wide) is almost three times as wide as the train interval (0.11 points),
because it rests on 4 events instead of 42. A flagged rate equal to the false-positive rate (0.2%) estimates a true rate of zero. The detector cannot
see below its own noise.

## 5. Limitations

- **No model rate exists yet.** Nothing in this lab has been fine-tuned to answer these questions. The rates
  measured so far are of the detector (on generated corruptions) and of human-written references.
- **Detection is by pattern.** Each type above is caught in this phrasing. Paraphrased causes, numbers in words
  and selective omission are not caught ([ANTI_HALLUCINATION.md](../evaluation/ANTI_HALLUCINATION.md)).
- **Independence is an assumption.** Real errors cluster: an answer that misreads the scale misreads every
  figure. So 1 − (1 − c)^k is a rough guide, not a law.
- **The correction needs s and f for the same kind of output.** Rates measured on generated corruptions may
  not hold for a model's own mistakes.

## 6. Common mistakes

- Claiming zero hallucinations from zero observed. Report "0 of n, below about 3/n at 95%".
- Reporting one rate without saying whether it counts answers or figures.
- Comparing two models' rates measured with different detectors, or on different answer lengths.
- Counting an abstention as a hallucination, or not counting an unsupported cause as one.

## 7. Interview questions

1. **Name five financial hallucinations that are not invented numbers.** A wrong period, a wrong company, a
   sign error, a stale price presented as current, an invented cause, an invented source, future information,
   advice.
2. **Why report both an answer-level and a claim-level rate?** The answer rate is what a reader experiences.
   The claim rate lets you compare models whose answers have different lengths.
3. **A vendor says its model "never hallucinates". What do you ask for?** The rate on a held-out set, its
   interval, the detector used and that detector's own miss and false-alarm rates.
4. **Why is a correct but stale price a hallucination?** The claim is "the price is $95.90 now", and that is
   false. "It last traded at $95.90 on 11 March" is true.
5. **How does a detector's false-positive rate affect a measured hallucination rate?** It inflates it. Below
   that rate, the detector cannot measure anything (Rogan–Gladen: p = (q − f) / (s − f)).
6. **Which hallucinations could pass every check in this lab?** A true figure from the wrong document, a
   misleading choice of true figures, a paraphrased cause, and a number written in words.
