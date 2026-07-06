# Not For Sale — release artifact (anonymized for review)

Code, per-item results, pre-registration, and probe suite for
"Not For Sale: The Availability and Economics of Uncertainty Signals
for LLM Function Calling."

## Reproduce the analyses (no API keys needed)
All numbers in the paper recompute from the released per-item results:

    python -m venv .venv && .venv/bin/pip install -r requirements.txt
    .venv/bin/python src/analyze.py results/grid_gpt-4.1.jsonl
    .venv/bin/python src/stats.py            # bootstrap CIs, DeLong, H1-H4
    .venv/bin/python src/stats.py addendum   # H3, conditional agreement
    .venv/bin/python src/econ.py             # tie-aware economics
    .venv/bin/python src/figures.py          # all paper figures

stats/econ/harness need bfcl_eval for scoring:

    git clone --depth 1 https://github.com/ShishirPatil/gorilla
    pip install ./gorilla/berkeley-function-call-leaderboard soundfile

BFCL v4 task data ships inside that package (bfcl_eval/data/).

## Re-run the availability audit (needs API keys)
    src/probes/availability_probes.sh   # re-derives Table 1 at any date

## Re-collect from scratch (needs API keys; ~$60-90)
See src/batch_runner.py (OpenAI/Anthropic batch arms), src/run_direct.py
(direct arms), src/effort_batch.py, src/native_fc_batch.py,
src/native55_responses.py, src/multiturn.py, src/recollect_samples.py,
src/effort_recheck.py. Keys go in .env (OPENAI_API_KEY, ANTHROPIC_API_KEY,
GEMINI_API_KEY, OPENROUTER_API_KEY).

## Integrity artifacts
- PREREGISTRATION.md — committed before data collection; provider-side
  batch creation timestamps in results/batch_timestamps.json.
- DEVIATIONS.md — every departure, dated, including two data-collection
  bugs found by internal audit and one claim withdrawn after a
  contemporaneous re-collection.
- results/raw_s*.json.gz — raw batch API responses for full audit.
