# Multi-turn gating case study (BFCL v4 multi_turn_base, gpt-4.1-mini)

## Setup
- First 100 episodes of `multi_turn_base`, BFCL prompting mode, replicating `inference_multi_turn_prompting` (same decode, tool-result formatting, and 20-step-per-turn force-quit limit); scored with the official `multi_turn_checker` (state + response comparison).
- Per model step: primary generation at T=0 with logprobs (top_logprobs=10) plus k=3 samples at T=0.8. Step agreement = fraction of samples whose decoded call list matches the primary's (AST-canonicalized; no-call/undecodable outputs canonicalize to a shared end-of-turn token).
- 1107 model steps total (11.1/episode). Token usage: 16,612,966 in (14,869,120 cached), 81,747 out; ~$2.32 for the full signal-collection run.

## Episode outcomes
- Pass rate: **46/100 (46.0%)**; failures by type: `multi_turn:instance_state_mismatch`: 29, `multi_turn:execution_response_mismatch`: 15, `multi_turn:empty_turn_model_response`: 9, `multi_turn:force_terminated`: 1

## (a) Do per-step signals predict episode failure? (AUROC, failure=positive; 95% bootstrap CI)

| episode-level aggregate | AUROC | 95% CI |
|---|---|---|
| min_step_min_logprob | 0.711 | [0.606, 0.811] |
| n_exec_errors | 0.694 | [0.592, 0.786] |
| frac_steps_with_exec_error | 0.690 | [0.589, 0.786] |
| mean_step_agreement | 0.652 | [0.534, 0.757] |
| min_step_mean_logprob | 0.652 | [0.539, 0.755] |
| min_step_majority_frac | 0.649 | [0.540, 0.748] |
| mean_step_mean_logprob | 0.648 | [0.535, 0.753] |
| min_step_agreement | 0.643 | [0.539, 0.744] |

## (b) Gating simulation (selective re-sampling of low-agreement steps)

- Flagging rule: pooled step agreement <= 0.667 (bottom-20% target; realized 18.2% = 201/1107 steps, discrete agreement values).
- At 56 of 201 flagged steps (27.9%) the majority vote over {primary + 3 samples} differs from the primary (ties broken toward the primary).
- Intervention: for each of the 39 episodes with a substitutable flagged step (26 failed, 13 passing), deterministically replay the recorded prefix (the mock APIs are deterministic, so this is exact and free), substitute the majority-vote output at the first such step, then continue live greedy generation and re-score.
- **Rescued 6 of 54 failed episodes (11.1%); broke 7 passing episodes; net -1 episodes (-1.0 accuracy points on 100 episodes).**
- Extra cost of the intervention: 1,935,962 replay tokens (~$0.24) on top of the sampling cost already paid for the agreement signal; the k=3 samples roughly double per-step generation cost but are heavily prompt-cached.
- Rescued: multi_turn_base_11, multi_turn_base_24, multi_turn_base_42, multi_turn_base_59, multi_turn_base_8, multi_turn_base_83. Broken: multi_turn_base_31, multi_turn_base_37, multi_turn_base_5, multi_turn_base_56, multi_turn_base_64, multi_turn_base_79, multi_turn_base_84.
- **Control** (no-op substitution: keep the primary text at the flagged step, regenerate the suffix live at T=0): of the same 39 episodes, 2 flipped fail->pass and 2 flipped pass->fail with no intervention at all. This is the API-nondeterminism noise floor for the replay methodology; rescue/breakage numbers above should be read against it.

## Takeaways
- Per-step signals do predict episode failure above chance: best aggregate is `min_step_min_logprob` at AUROC 0.711; execution-error counts and agreement/logprob aggregates all land in the 0.64-0.71 band.
- Blind majority-vote substitution at low-agreement steps is **not** a free win: it rescues 6/54 failed episodes but breaks 7/13 of the passing episodes it touches (control noise floor: 2 and 2 flips), for a net -1 episodes. Low agreement flags risk, but with k=3 the majority vote is not a reliably better action than the primary.
- Oracle-selective upper bound: a gate that intervened only in episodes that would otherwise fail would net +6 episodes (+6.0 pts) at ~$0.24 replay cost -- the value is in *when* to intervene, which is exactly what the episode-level risk scores in (a) estimate.

## Caveats
- Replay substitutes at the *first* flagged divergent step only; later flagged steps in the same episode are re-generated live rather than re-gated, so this estimates a single-intervention policy, not a fully gated agent.
- The live continuation after the substituted step is T=0 but API-nondeterminism can still vary tokens slightly; the prefix replay itself is exact.
- Agreement is discrete (k=3 -> {0, 1/3, 2/3, 1}), so the bottom-20% threshold flags a coarser-than-20% slice; the realized fraction is reported above.
- Majority vote with 4 votes and primary tie-breaking only overrides the primary when >=2 samples agree on an alternative.
- Single model (gpt-4.1-mini), single category (multi_turn_base), n=100 episodes: a case study, not a benchmark claim.
