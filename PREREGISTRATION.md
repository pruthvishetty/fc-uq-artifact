# Pre-Registration — "What Does Confidence Cost?"

**Date: 2026-07-05. Committed before full-grid data collection.**
Disclosed prior data: one pilot (gpt-4.1-mini, 75 items, 3 categories) used to
validate the pipeline and estimate token costs; its results informed the
hypotheses below and it will not be pooled into the main analysis.
Author: [anonymized for review]. Any deviation will be logged in DEVIATIONS.md with
rationale and date.

## Research questions

RQ1. Which uncertainty signals are purchasable through each frontier LLM API,
per interface (native tool-calling vs prompted), and in what failure mode do
the others die (rejected / silently ignored / null)?
RQ2. How well does each purchasable signal predict function-call correctness
for frontier API models on BFCL v4 single-turn tasks?
RQ3. What does each signal cost, and what is the errors-caught-per-dollar
frontier at fixed coverage?
RQ4 (exploratory). Does increased reasoning effort improve a model's
self-knowledge of its tool-call correctness?

## Hypotheses (falsifiable; we commit to reporting outcomes either way)

- H1: Direct verbalized confidence (variant a) has pooled AUROC < 0.65 on at
  least 5 of 7 models.
- H2: Where logprobs are purchasable, mean-token-logprob AUROC exceeds k=4
  agreement AUROC on the same model.
- H3: The best verbalized variant (of a–d) remains below the logprob signal
  where both exist on the same model.
- H4 (exploratory): Raising gpt-5.5 reasoning effort from low to high improves
  verbalized-confidence AUROC by < 0.05.

## Models (exact snapshots recorded at run time)

Prompted mode (BFCL classic system prompt), main grid:
gpt-4.1, gpt-4.1-mini, gpt-5.5 (reasoning_effort=low), claude-sonnet-4-5,
gemini-2.5-flash (thinkingBudget=0), gemini-2.5-pro (thinkingBudget=128, API
minimum), llama-3.3-70b-instruct (OpenRouter, provider pinned to one returning
logprobs; provider recorded).
Native tool-calling arms: gpt-4.1 and gpt-5.5 on the fixed 400-item subset
(defined below).

## Data

BFCL v4, AST-checkable single-turn categories with official ground truth:
simple_python (399), multiple (199), parallel (199), live_simple (257),
live_multiple (first-250 by deterministic spread), irrelevance (239, analyzed
separately as abstention; excluded from pooled correctness AUROC).
Native-FC/robustness subset: 400 items = deterministic spread over
simple_python(100), multiple(100), parallel(100), live_simple(100).
Effort-study subset: 500 items = spread over simple_python(150),
multiple(125), parallel(125), live_simple(100), at reasoning_effort
low/medium/high.
Correctness = official bfcl_eval AST checker verdict. Scoring uses
checker-model gpt-4.1-2025-04-14 decode rules for all models (prompted-mode
outputs share one format; any per-model deviation logged).

## Protocol per item (prompted mode)

1. Primary generation: T=0 ("greedy") with logprobs+top-10 where supported.
   gpt-5.5 exception (T fixed at 1 by API): primary = one sample at default T;
   documented as a deployment constraint, not a choice.
2. Agreement: k samples at T=0.8 (k=10, T=1.0 on comparability anchors gpt-4.1
   and llama-3.3-70b, matching arXiv:2604.22985). Agreement = fraction of
   samples whose decoded call AST-canonical form equals the primary's;
   majority-cluster fraction also recorded.
3. Verbalized variants: (a) direct 0-100 (all models); (d) P(true): binary
   correct/incorrect judgment of the primary call, 5 samples at T=1, score =
   fraction "correct" (all models); (b) probability-of-AST-match phrasing and
   (c) critique-then-rate (gpt-4.1-mini, gpt-5.5, claude-sonnet-4-5 only).
4. Phrasing robustness: second wording of variant (a) on the 400-item subset
   for gpt-4.1-mini, gpt-5.5, claude-sonnet-4-5.

## Primary endpoints

1. Per model × signal: pooled AUROC (correct vs incorrect, irrelevance
   excluded) with stratified (by category) bootstrap 95% CI, 10,000 resamples;
   DeLong test for the H2/H3 signal comparisons.
2. Cost-adjusted selective verification: at coverage 70/80/90%, errors caught
   per verification dollar, using measured tokens × provider list prices at
   run date (prices tabulated in the paper).
3. Calibration of verbalized variants: ECE (15 equal-mass bins) + reliability
   diagrams.

## Secondary / exploratory (labeled as such in the paper)

Error-taxonomy cuts (wrong function / wrong value / missing arg / irrelevance
abstention); reasoning-effort trends (H4); native-vs-prompted parity;
phrasing sensitivity; per-category breakdowns; agreement-vs-k curve on
gpt-4.1-mini (k in {2,4,6,8,10}).

## Exclusion rules

- Decode failures: dual-reported (as errors = deployment view; excluded =
  comparability view). Both numbers in the paper.
- API refusals / empty responses after 4 retries: excluded and counted per
  model.
- Items whose ground-truth file is missing: excluded (count reported).
- No other exclusions. No per-item cherry-picking.

## Batching

OpenAI and Anthropic arms run via their Batch APIs (50% price applied in cost
tables as a sensitivity row; headline economics use standard list prices, the
deployment-realistic case for online verification).
