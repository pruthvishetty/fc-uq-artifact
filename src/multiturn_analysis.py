"""Analysis for the multi-turn gating case study.

(a) Do per-step signals, aggregated per episode, predict episode failure?
    AUROC (with bootstrap CIs) for: min step mean-logprob, min step
    min-logprob, min step agreement, mean step agreement, majority-frac
    aggregates, and exec-error counts.

(b) Gating simulation: flag the lowest-agreement steps (bottom 20% of the
    pooled step-agreement distribution; agreement is discrete so the realized
    flagged fraction is reported). For every episode with at least one
    flagged step where the majority-vote output (3 samples + primary, ties to
    primary) differs from the primary, deterministically replay the episode:
    recorded prefix (free), majority-vote text substituted at the first such
    step, live greedy generation afterwards. Re-score with the official
    checker. Reports failed->pass rescues, pass->fail breakage, and token
    cost.

Usage:
  .venv/bin/python src/multiturn_analysis.py            # (a) only, offline
  .venv/bin/python src/multiturn_analysis.py --gate     # (a) + (b) (needs API)
  .venv/bin/python src/multiturn_analysis.py --summary  # also write
                                                        # results/multiturn_summary.md
Replays are cached in results/multiturn_gate_replays.jsonl.
"""

import json
import sys
import threading
import uuid
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parent))

RESULTS = Path(__file__).resolve().parent.parent / "results"
RESULTS_PATH = RESULTS / "multiturn_gpt-4.1-mini.jsonl"
REPLAY_PATH = RESULTS / "multiturn_gate_replays.jsonl"
CONTROL_PATH = RESULTS / "multiturn_gate_controls.jsonl"
SUMMARY_PATH = RESULTS / "multiturn_summary.md"

FLAG_FRAC = 0.20  # target bottom fraction of steps by agreement

# gpt-4.1-mini pricing per 1M tokens (OpenAI, 2025)
PRICE_IN, PRICE_CACHED, PRICE_OUT = 0.40, 0.10, 1.60


def load_records():
    recs = [json.loads(l) for l in RESULTS_PATH.read_text().splitlines()
            if l.strip()]
    recs.sort(key=lambda r: int(r["id"].rsplit("_", 1)[1]))
    return recs


def cost_usd(usage: dict) -> float:
    uncached = usage["in"] - usage.get("cached_in", 0)
    return (uncached * PRICE_IN + usage.get("cached_in", 0) * PRICE_CACHED
            + usage["out"] * PRICE_OUT) / 1e6


# ------------------------------------------------------------- part (a) -----

def episode_features(rec: dict) -> dict:
    steps = [s for s in rec["steps"] if s.get("agreement") is not None]
    agr = [s["agreement"] for s in steps]
    mlp = [s["mean_logprob"] for s in steps if s.get("mean_logprob") is not None]
    nlp = [s["min_logprob"] for s in steps if s.get("min_logprob") is not None]
    mf = [s["majority_frac"] for s in steps]
    errs = [s.get("n_exec_errors", 0) for s in rec["steps"]]
    return {
        "min_step_mean_logprob": min(mlp) if mlp else np.nan,
        "min_step_min_logprob": min(nlp) if nlp else np.nan,
        "mean_step_mean_logprob": float(np.mean(mlp)) if mlp else np.nan,
        "min_step_agreement": min(agr) if agr else np.nan,
        "mean_step_agreement": float(np.mean(agr)) if agr else np.nan,
        "min_step_majority_frac": min(mf) if mf else np.nan,
        "n_exec_errors": float(sum(errs)),
        "frac_steps_with_exec_error": float(np.mean([e > 0 for e in errs]))
        if errs else np.nan,
    }


def auroc_with_ci(y_fail, score_low_means_fail, n_boot=2000, seed=7):
    """AUROC for predicting failure from a signal where LOW = risky.
    We negate so that higher risk score -> failure."""
    y = np.asarray(y_fail, dtype=float)
    s = -np.asarray(score_low_means_fail, dtype=float)
    ok = ~np.isnan(s)
    y, s = y[ok], s[ok]
    if len(set(y)) < 2:
        return np.nan, (np.nan, np.nan), int(ok.sum())
    auc = roc_auc_score(y, s)
    rng = np.random.default_rng(seed)
    boots = []
    n = len(y)
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        if len(set(y[idx])) < 2:
            continue
        boots.append(roc_auc_score(y[idx], s[idx]))
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return auc, (lo, hi), n


HIGHER_RISK_FEATURES = {"n_exec_errors", "frac_steps_with_exec_error"}


def analyze(recs):
    y_fail = [0 if r["valid"] else 1 for r in recs]
    feats = [episode_features(r) for r in recs]
    print(f"\nEpisodes: {len(recs)}  pass rate: "
          f"{1 - np.mean(y_fail):.3f} ({sum(1 for r in recs if r['valid'])}"
          f"/{len(recs)})")
    rows = {}
    for name in feats[0]:
        vals = [f[name] for f in feats]
        # for error-count features HIGH = risky, so flip sign convention
        sig = [-v for v in vals] if name in HIGHER_RISK_FEATURES else vals
        auc, (lo, hi), n = auroc_with_ci(y_fail, sig)
        rows[name] = {"auroc": auc, "ci": (lo, hi), "n": n}
        print(f"  {name:32s} AUROC={auc:.3f}  [{lo:.3f}, {hi:.3f}]  n={n}")
    return rows


# ------------------------------------------------------------- part (b) -----

def flagged_steps(recs, flag_frac=FLAG_FRAC):
    """Flag the lowest-agreement steps, targeting the bottom flag_frac of the
    pooled distribution. Agreement is discrete ({0, 1/3, 2/3, 1}), so we pick
    the largest threshold t in the support with P(agreement <= t) <= flag_frac
    (falling back to the lowest support value if even it exceeds the target),
    and flag steps with agreement <= t."""
    pool = [s["agreement"] for r in recs for s in r["steps"]
            if s.get("agreement") is not None]
    support = sorted(set(pool))
    thresh = support[0]
    for t in support:
        if np.mean([a <= t for a in pool]) <= flag_frac:
            thresh = t
        else:
            break
    flagged = [(r, s) for r in recs for s in r["steps"]
               if s.get("agreement") is not None and s["agreement"] <= thresh]
    return float(thresh), flagged, len(pool)


def gate_candidates(recs, thresh):
    """Per episode: the first flagged step whose majority vote differs from
    the primary (substitution elsewhere is a no-op)."""
    cands = []
    for r in recs:
        for s in r["steps"]:
            if (s.get("agreement") is not None and s["agreement"] <= thresh
                    and s.get("majority_differs")):
                cands.append((r, s))
                break
    return cands


def run_replays(cands, n_threads=6, control=False):
    """Replay candidate episodes with substitution at the flagged step.

    control=True substitutes the episode's own primary text at the flagged
    step (a no-op substitution): the prefix is then identical to the original
    run and only the live T=0 suffix can differ, isolating pure
    API-nondeterminism noise from the effect of the majority-vote swap.
    """
    from multiturn import (load_episodes, make_client, replay_with_substitution,
                           score_episode)

    path = CONTROL_PATH if control else REPLAY_PATH
    done = {}
    if path.exists():
        for line in path.read_text().splitlines():
            j = json.loads(line)
            done[j["id"]] = j

    todo = [(r, s) for r, s in cands if r["id"] not in done]
    if todo:
        n_eps = max(int(r["id"].rsplit("_", 1)[1]) for r, _ in todo) + 1
        episodes = {e["id"]: (e, gt) for e, gt in load_episodes(n_eps)}
        client = make_client()
        lock = threading.Lock()

        def one(rec, step):
            entry, gt = episodes[rec["id"]]
            tag = f"replay_{rec['id']}_{uuid.uuid4().hex[:8]}"
            sub_text = (step["primary_text"] if control
                        else step["majority_text"])
            ep = replay_with_substitution(
                client, entry, rec["steps"], step["flat_idx"],
                sub_text, tag)
            sc = score_episode(entry, gt, ep["model_result"],
                               ep["force_quit"], tag)
            return {"id": rec["id"], "orig_valid": rec["valid"],
                    "replay_valid": sc["valid"],
                    "replay_error_type": sc["error_type"],
                    "sub_flat_idx": step["flat_idx"],
                    "sub_turn": step["turn"], "sub_step": step["step"],
                    "agreement": step["agreement"],
                    "usage": ep["usage"]}

        with path.open("a") as f, ThreadPoolExecutor(n_threads) as pool:
            futs = {pool.submit(one, r, s): r["id"] for r, s in todo}
            for fut in as_completed(futs):
                eid = futs[fut]
                try:
                    out = fut.result()
                except Exception as exc:
                    print(f"  ! replay {eid}: {type(exc).__name__}: {exc}")
                    continue
                with lock:
                    f.write(json.dumps(out) + "\n")
                    f.flush()
                done[out["id"]] = out
                print(f"  replay {eid}: {out['orig_valid']} -> "
                      f"{out['replay_valid']}")
    return done


def gating(recs, do_replays: bool):
    thresh, flagged, n_pool = flagged_steps(recs)
    frac = len(flagged) / n_pool
    n_diff = sum(1 for _, s in flagged if s.get("majority_differs"))
    print(f"\nGating: agreement threshold <= {thresh:.3f} flags "
          f"{len(flagged)}/{n_pool} steps ({frac:.1%}); majority-vote "
          f"differs from primary at {n_diff} ({n_diff/len(flagged):.1%} "
          f"of flagged)")

    cands = gate_candidates(recs, thresh)
    n_fail_cand = sum(1 for r, _ in cands if not r["valid"])
    n_pass_cand = len(cands) - n_fail_cand
    print(f"Episodes with a substitutable flagged step: {len(cands)} "
          f"({n_fail_cand} failed, {n_pass_cand} passing)")

    stats = {"threshold": thresh, "n_flagged": len(flagged), "n_pool": n_pool,
             "flag_frac": frac, "n_flagged_majority_differs": n_diff,
             "n_candidates": len(cands), "n_fail_candidates": n_fail_cand,
             "n_pass_candidates": n_pass_cand}

    if not do_replays:
        # offline: still report cached replays if present
        if not REPLAY_PATH.exists():
            return stats
        replays = {j["id"]: j for j in
                   map(json.loads, REPLAY_PATH.read_text().splitlines())}
        controls = ({j["id"]: j for j in
                     map(json.loads, CONTROL_PATH.read_text().splitlines())}
                    if CONTROL_PATH.exists() else {})
    else:
        replays = run_replays(cands)
        controls = run_replays(cands, control=True)

    cand_ids = {r["id"] for r, _ in cands}
    replays = {k: v for k, v in replays.items() if k in cand_ids}
    rescued = [j for j in replays.values()
               if not j["orig_valid"] and j["replay_valid"]]
    broken = [j for j in replays.values()
              if j["orig_valid"] and not j["replay_valid"]]
    n_fail_total = sum(1 for r in recs if not r["valid"])
    replay_cost = sum(cost_usd(j["usage"]) for j in replays.values())
    replay_tokens = sum(j["usage"]["in"] + j["usage"]["out"]
                        for j in replays.values())

    print(f"Replayed {len(replays)}/{len(cands)} candidate episodes")
    print(f"  rescued (fail->pass): {len(rescued)} of {n_fail_total} failed "
          f"episodes ({len(rescued)/max(n_fail_total,1):.1%})")
    print(f"  broken  (pass->fail): {len(broken)}")
    print(f"  net episode gain: {len(rescued) - len(broken)} "
          f"(+{(len(rescued)-len(broken))/len(recs)*100:.1f} pts accuracy)")
    print(f"  replay cost: {replay_tokens} tokens, ~${replay_cost:.2f}")
    if rescued:
        print("  rescued ids:", sorted(j["id"] for j in rescued))
    if broken:
        print("  broken ids:", sorted(j["id"] for j in broken))

    stats.update({"n_replayed": len(replays), "n_rescued": len(rescued),
                  "n_broken": len(broken), "n_fail_total": n_fail_total,
                  "replay_tokens": replay_tokens,
                  "replay_cost_usd": replay_cost,
                  "rescued_ids": sorted(j["id"] for j in rescued),
                  "broken_ids": sorted(j["id"] for j in broken)})

    controls = {k: v for k, v in controls.items() if k in cand_ids}
    if controls:
        c_rescued = [j for j in controls.values()
                     if not j["orig_valid"] and j["replay_valid"]]
        c_broken = [j for j in controls.values()
                    if j["orig_valid"] and not j["replay_valid"]]
        print(f"Control (no-op substitution, live suffix only): "
              f"{len(controls)} replays, fail->pass: {len(c_rescued)}, "
              f"pass->fail: {len(c_broken)}")
        stats.update({"n_control": len(controls),
                      "n_control_rescued": len(c_rescued),
                      "n_control_broken": len(c_broken),
                      "control_rescued_ids": sorted(j["id"] for j in c_rescued),
                      "control_broken_ids": sorted(j["id"] for j in c_broken)})
    return stats


# -------------------------------------------------------------- summary -----

def write_summary(recs, aurocs, gstats):
    n = len(recs)
    n_pass = sum(1 for r in recs if r["valid"])
    n_steps = sum(r["n_steps"] for r in recs)
    tok_in = sum(r["usage"]["in"] for r in recs)
    tok_cached = sum(r["usage"].get("cached_in", 0) for r in recs)
    tok_out = sum(r["usage"]["out"] for r in recs)
    base_cost = sum(cost_usd(r["usage"]) for r in recs)
    err_types = {}
    for r in recs:
        if not r["valid"]:
            err_types[r["error_type"]] = err_types.get(r["error_type"], 0) + 1

    lines = [
        "# Multi-turn gating case study (BFCL v4 multi_turn_base, gpt-4.1-mini)",
        "",
        "## Setup",
        f"- First {n} episodes of `multi_turn_base`, BFCL prompting mode, "
        "replicating `inference_multi_turn_prompting` (same decode, tool-result "
        "formatting, and 20-step-per-turn force-quit limit); scored with the "
        "official `multi_turn_checker` (state + response comparison).",
        "- Per model step: primary generation at T=0 with logprobs "
        "(top_logprobs=10) plus k=3 samples at T=0.8. Step agreement = "
        "fraction of samples whose decoded call list matches the primary's "
        "(AST-canonicalized; no-call/undecodable outputs canonicalize to a "
        "shared end-of-turn token).",
        f"- {n_steps} model steps total ({n_steps/n:.1f}/episode). Token usage: "
        f"{tok_in:,} in ({tok_cached:,} cached), {tok_out:,} out; "
        f"~${base_cost:.2f} for the full signal-collection run.",
        "",
        "## Episode outcomes",
        f"- Pass rate: **{n_pass}/{n} ({n_pass/n:.1%})**; failures by type: "
        + ", ".join(f"`{k}`: {v}" for k, v in
                    sorted(err_types.items(), key=lambda kv: -kv[1])),
        "",
        "## (a) Do per-step signals predict episode failure? (AUROC, "
        "failure=positive; 95% bootstrap CI)",
        "",
        "| episode-level aggregate | AUROC | 95% CI |",
        "|---|---|---|",
    ]
    for name, row in sorted(aurocs.items(), key=lambda kv: -kv[1]["auroc"]):
        lines.append(f"| {name} | {row['auroc']:.3f} | "
                     f"[{row['ci'][0]:.3f}, {row['ci'][1]:.3f}] |")

    g = gstats
    lines += [
        "",
        "## (b) Gating simulation (selective re-sampling of low-agreement steps)",
        "",
        f"- Flagging rule: pooled step agreement <= {g['threshold']:.3f} "
        f"(bottom-{FLAG_FRAC:.0%} target; realized {g['flag_frac']:.1%} = "
        f"{g['n_flagged']}/{g['n_pool']} steps, discrete agreement values).",
        f"- At {g['n_flagged_majority_differs']} of {g['n_flagged']} flagged "
        f"steps ({g['n_flagged_majority_differs']/max(g['n_flagged'],1):.1%}) "
        "the majority vote over {primary + 3 samples} differs from the "
        "primary (ties broken toward the primary).",
        f"- Intervention: for each of the {g['n_candidates']} episodes with a "
        "substitutable flagged step ("
        f"{g['n_fail_candidates']} failed, {g['n_pass_candidates']} passing), "
        "deterministically replay the recorded prefix (the mock APIs are "
        "deterministic, so this is exact and free), substitute the "
        "majority-vote output at the first such step, then continue live "
        "greedy generation and re-score.",
    ]
    if "n_rescued" in g:
        net = g["n_rescued"] - g["n_broken"]
        lines += [
            f"- **Rescued {g['n_rescued']} of {g['n_fail_total']} failed "
            f"episodes ({g['n_rescued']/max(g['n_fail_total'],1):.1%}); broke "
            f"{g['n_broken']} passing episodes; net {net:+d} episodes "
            f"({net/n*100:+.1f} accuracy points on {n} episodes).**",
            f"- Extra cost of the intervention: {g['replay_tokens']:,} replay "
            f"tokens (~${g['replay_cost_usd']:.2f}) on top of the sampling "
            "cost already paid for the agreement signal; the k=3 samples "
            "roughly double per-step generation cost but are heavily "
            "prompt-cached.",
            f"- Rescued: {', '.join(g['rescued_ids']) or 'none'}. "
            f"Broken: {', '.join(g['broken_ids']) or 'none'}.",
        ]
    if "n_control" in g:
        lines += [
            f"- **Control** (no-op substitution: keep the primary text at the "
            "flagged step, regenerate the suffix live at T=0): of the same "
            f"{g['n_control']} episodes, {g['n_control_rescued']} flipped "
            f"fail->pass and {g['n_control_broken']} flipped pass->fail with "
            "no intervention at all. This is the API-nondeterminism noise "
            "floor for the replay methodology; rescue/breakage numbers above "
            "should be read against it.",
        ]
    if "n_rescued" in g:
        best = max(aurocs, key=lambda k: aurocs[k]["auroc"])
        lines += [
            "",
            "## Takeaways",
            f"- Per-step signals do predict episode failure above chance: "
            f"best aggregate is `{best}` at AUROC "
            f"{aurocs[best]['auroc']:.3f}; execution-error counts and "
            "agreement/logprob aggregates all land in the 0.64-0.71 band.",
            "- Blind majority-vote substitution at low-agreement steps is "
            f"**not** a free win: it rescues {g['n_rescued']}/"
            f"{g['n_fail_total']} failed episodes but breaks "
            f"{g['n_broken']}/{g['n_pass_candidates']} of the passing "
            "episodes it touches (control noise floor: "
            f"{g.get('n_control_rescued', '?')} and "
            f"{g.get('n_control_broken', '?')} flips), for a net "
            f"{g['n_rescued'] - g['n_broken']:+d} episodes. Low agreement "
            "flags risk, but with k=3 the majority vote is not a reliably "
            "better action than the primary.",
            f"- Oracle-selective upper bound: a gate that intervened only in "
            "episodes that would otherwise fail would net "
            f"+{g['n_rescued']} episodes (+{g['n_rescued']/n*100:.1f} pts) "
            f"at ~${g['replay_cost_usd']:.2f} replay cost -- the value is in "
            "*when* to intervene, which is exactly what the episode-level "
            "risk scores in (a) estimate.",
        ]
    lines += [
        "",
        "## Caveats",
        "- Replay substitutes at the *first* flagged divergent step only; "
        "later flagged steps in the same episode are re-generated live rather "
        "than re-gated, so this estimates a single-intervention policy, not a "
        "fully gated agent.",
        "- The live continuation after the substituted step is T=0 but "
        "API-nondeterminism can still vary tokens slightly; the prefix replay "
        "itself is exact.",
        "- Agreement is discrete (k=3 -> {0, 1/3, 2/3, 1}), so the bottom-20% "
        "threshold flags a coarser-than-20% slice; the realized fraction is "
        "reported above.",
        "- Majority vote with 4 votes and primary tie-breaking only overrides "
        "the primary when >=2 samples agree on an alternative.",
        "- Single model (gpt-4.1-mini), single category (multi_turn_base), "
        f"n={n} episodes: a case study, not a benchmark claim.",
    ]
    SUMMARY_PATH.write_text("\n".join(lines) + "\n")
    print(f"\nwrote {SUMMARY_PATH}")


def main():
    do_gate = "--gate" in sys.argv
    do_summary = "--summary" in sys.argv
    recs = load_records()
    aurocs = analyze(recs)
    gstats = gating(recs, do_replays=do_gate)
    if do_summary:
        write_summary(recs, aurocs, gstats)


if __name__ == "__main__":
    main()
