# Deviations / additions to the pre-registration

## 2026-07-05 — Lenient-extraction secondary analysis (ADDITION, post-hoc)

Observation after stage-1 merge: claude-sonnet-4-5 wraps function calls in
explanatory prose in ~22% of prompted-mode responses, which the official BFCL
decoder scores as decode_failure. Primary (strict, pre-registered) scoring is
unchanged. We ADD a labeled secondary analysis: lenient extraction (last
plausible call expression in the text), reported alongside strict, separating
"wrong call" from "right call, non-compliant format". Motivated by the
pre-registered commitment to dual-report decode failures. All models rescored
identically; both views in the paper.

## 2026-07-05 — analyze.py pooled AUROC excludes irrelevance

The first analysis script version pooled irrelevance into the correctness
AUROC, contradicting the pre-registration (irrelevance = separate abstention
analysis). Fixed before any cross-model results were interpreted; noted here
for transparency.

## 2026-07-05 — Irrelevance scoring rule fix (BUG FIX, uniform)

First implementation scored irrelevance abstention as "no decodable call".
gpt-5.5 abstains by emitting an empty response / empty call list, which
decodes to [] and was miscounted as "called anyway". Rule fixed to: abstention
correct iff no call OR empty call list (matches BFCL semantics). Applied
uniformly to all models before any irrelevance-endpoint interpretation.

## 2026-07-05 — gemini-2.5-pro access path change (OPERATIONAL)

AI Studio consumer API daily quota exhausted at 246/1543 items. Arm restarted
from scratch via OpenRouter (google/gemini-2.5-pro, reasoning budget 128 to
match the AI Studio thinkingConfig setting) for within-arm uniformity; the
246-item AI Studio partial is archived, not pooled. Same underlying model;
access path recorded.

## 2026-07-06 — native gpt-5.5 arm via Responses API (FORCED BY PROVIDER)

Chat Completions batch rejects tools + reasoning_effort for gpt-5.5 with
"Please use /v1/responses instead" (100% of 800 requests failed). Arm
resubmitted through the Responses API batch endpoint, same effort=low.
The rejection itself enters the availability audit: native tool calling with
effort control is not purchasable on Chat Completions for this model, and the
Responses API has no n parameter (k samples = k full-price requests).

## 2026-07-06 — gpt-4.1-mini headline agreement corrected to k=4 (BUG FIX)

Pipeline collected k=10 samples for gpt-4.1-mini (for the pre-registered
k-ablation) and inadvertently used all 10 for the headline agreement metric,
where the pre-registration specifies k=4. Headline corrected to first-4
samples (AUROC 0.758 -> 0.732); k=10 value retained as the ablation point.
Caught in the internal red-team number audit. H2 unaffected (holds more
strongly). Economics for the mini agreement row now priced at 4/10 of
collected sample tokens to match the headline signal.

## 2026-07-06 — Sampling arms re-collected for llama, gemini-pro, gemini-flash (BUG FIX)

Internal red-team audit found the n/candidateCount parameter was silently
dropped by OpenRouter-routed providers (llama: 1 sample instead of 10;
gemini-2.5-pro: 1 instead of 4) and gemini-2.5-flash's candidateCount path
returned one systematically undecodable candidate (effective k=3). All three
sampling arms re-collected with k SEPARATE requests; sample texts now stored.
Consequences after correction: gemini-pro agreement 0.720 -> 0.806; flash
0.654 -> 0.636; llama 0.642 -> 0.755, and H2's llama comparison is no longer
significant (p=0.347; ordering preserved) -> H2 reported as supported 2/3,
partially unsupported as pre-registered. The failure mode is itself
documented as probe P7 in the released probe suite.

## 2026-07-06 — Effort-study accuracy claim withdrawn after contemporaneous re-collection

Reviewer-prompted check: original effort arms were batch-collected at
different times (low earlier than medium/high). Contemporaneous
re-collection of all three arms (200-item subset, interleaved in time,
identical snapshot): accuracy flat (0.910/0.890/0.905, McNemar p=1.0; low
arm reproduces original verdicts at 98.5%), introspection gain reproduces
(verbalized AUROC 0.577 -> 0.698/0.664). The previously reported significant
decline (p=0.012) is attributed to collection-session variance and
withdrawn. Data: results/effort_recheck.jsonl.
