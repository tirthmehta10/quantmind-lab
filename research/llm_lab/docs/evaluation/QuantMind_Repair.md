# QuantMind Phase 3.6 | Repair the financial Q&A evaluation

Act as the ML engineer, QA engineer and financial data analyst on my existing QuantMind project. Inspect the repository and implement the smallest reproducible fixes. Teach me what changed with one example I can rerun in Terminal. Separate measurements, interpretations and missing evidence. Be explicit about failures.

## 1. Reproduce before changing behavior

- Start in my existing project. Inspect local instructions, git status, in-progress runs and recent experiment reports. Preserve unrelated changes and previous evaluation artifacts. Use the research environment for the lab and the production environment for the bot checks.
- Reproduce the current public development suite and capture the model, tokenizer, checkpoint identity, context size, decoding settings, input counts, output counts and observed failures. Retain the original raw 0/28 score for each old checkpoint. Record missing checkpoints separately. Inspect the Phase 3 scaling code and artifact metadata before deciding whether any saved file contains usable BPE model weights. A tokenizer or an array of evaluation losses is insufficient.
- Run only local, trusted code and checkpoints. No purchases, API calls, WhatsApp sends, trading, new training, sealed test access or Git pushes. Do not use public benchmark cases or solutions as training examples. Keep the production bot separate.

## 2. Diagnose the model input

- Check QMB-001, 010, 023 and 028 first, then every development prompt. Trace the actual token IDs that enter the first model forward pass. Measure lengths before and after encoding and truncation, unsupported characters and distinct inputs and generated answers. Inspect one decoded input to show what the model actually received. If the IDs differ while the generated text is identical, check checkpoint identity, caching, batching and decoding before diagnosing the cause.
- Add a preflight check on the actual tokenized prompt including special tokens, prefixes and a declared output allowance. Require the full question, cutoff, units, relevant data and row IDs to survive. Reject overflow before generation in strict mode and report context_overflow. Record attempted, blocked, failed and passed counts over the original denominator. Preserve the historical run as a separately labelled result.
- Test the exact boundary, one token over, different questions with identical endings, and prompts differing only in a financial value or cutoff. Count distinct inputs as a diagnostic. Verify that the missing fields are actually retained. Appending a unique identifier alone cannot pass this check.
- Measure feasibility using the real BPE tokenizer. Compare compact lossless formatting and appropriate context budgets. Never use answer keys to select rows or to shorten prompts. Do not increase learned position limits just by changing a configuration value. If no compatible checkpoint exists, report that explicitly. Keep any new training as a proposed later experiment.

## 3. Make scoring trustworthy

- Reproduce the existing last-labelled-answer behavior before changing it. Add a versioned strict evaluation mode that rejects conflicting or repeated final answer fields in either order. Cover case variants, duplicate unit aliases, malformed pasted evidence such as r2key, combined lines and pasted terminal commands. Preserve legitimate standalone alternative units, refusals and list answers. Keep the original verifier and its historical results reproducible.
- Separate syntax, numerical accuracy, citation validity, calculations, context availability and final pass. No credit for a fabricated source in a strict pass. A solver must have no key access. Keep rules, oracle, raw GPT and any hybrid system in separate report rows. Never silently replace the model's answer with the rule engine.
- Add regression tests against the real code paths. Where helpful, reuse reviewed guards from the accompanying diagnostic, adapting them to the project's response grammar. Keep the benchmark answer key outside solver and training code.

## 4. Verify financial meaning

- QMB-023 uses full-year revenue from PepsiCo 10-K filings. Write an independent chronological test that preserves period end, filing time, unit and source ID. Check the public February 3, 2020 case and create two variations with the same rows. Before any supplied filing, abstain. On February 14, 2020 the latest eligible filing changes. Reordering the rows must preserve results. Replacing only an ineligible future value must leave the earlier answer unchanged. Use exact availability times for intraday queries when available.
- QMB-022 deliberately hides information. Preserve the ambiguous version and its conflict result. Add a separate case with original XBRL concepts, financial statement labels, unit, period and dimensions where available. Confirm that a fee component and consolidated total revenue remain distinguishable. A more detailed source can resolve an ambiguous projection. Never assume that the larger value is the total.
- Verify against local approved records when present. Report unavailable records. Do not hardcode company-specific selection rules or expected answers in a solver. Use the following SEC documents as provenance for the test expectations.

[PepsiCo FY2018 10-K](https://www.sec.gov/Archives/edgar/data/77476/000007747619000017/pepsico201810-k.htm) · [PepsiCo FY2019 10-K](https://www.sec.gov/Archives/edgar/data/77476/000007747620000015/pepsico201910-k.htm) · [AvalonBay FY2024 10-K](https://www.sec.gov/Archives/edgar/data/915912/000091591225000005/avb-20241231.htm)

## 5. Demonstrate what works today

- Add a local research-only demonstration for one supported question type, such as latest annual revenue as of a given date. Use structured source selection and arithmetic, validate the evidence, then render the answer. Mark its source as rules. If inputs are incomplete, conflicting or stale, report that explicitly. Do not use a model to invent missing facts. Show how the answer changes when the cutoff changes.
- Re-run the lab tests, production guard checks, development-suite rebuild, verifier checks and evaluation with output saved separately from the baseline. Run the new tests and show one negative control that failed before the fix. Record any unexecuted commands and the exact reason.
- Return changed files, the measured before/after table, the commands to reproduce it and the remaining blockers. Recommend the next small supervised experiment only after a model can see the necessary information. Defer reinforcement learning pending reliable scoring and a reproducible supervised baseline.
