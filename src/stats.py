"""Pre-registered statistics: stratified bootstrap AUROC CIs, DeLong tests,
ECE, and hypothesis verdicts. Writes results/stats.json.
"""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats as sps

RESULTS = Path(__file__).resolve().parent.parent / "results"
RNG = np.random.default_rng(20260705)
N_BOOT = 10_000

MODELS = ["gpt-4.1", "gpt-4.1-mini", "gpt-5.5", "sonnet-4.5",
          "gemini-2.5-flash", "gemini-2.5-pro", "llama-3.3-70b"]
SIGNALS = ["lp_mean_logprob", "lp_min_logprob", "agree_with_greedy",
           "verbalized_conf", "ptrue"]


def fast_auc(y, s):
    """Rank-based AUROC (ties handled)."""
    r = sps.rankdata(s)
    n1 = y.sum()
    n0 = len(y) - n1
    if n1 == 0 or n0 == 0:
        return np.nan
    return (r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)


def boot_ci(y, s, strata, n_boot=N_BOOT):
    """Stratified (by category) bootstrap CI for AUROC."""
    idx_by_stratum = [np.flatnonzero(strata == c) for c in np.unique(strata)]
    aucs = np.empty(n_boot)
    for b in range(n_boot):
        idx = np.concatenate([g[RNG.integers(0, len(g), len(g))]
                              for g in idx_by_stratum])
        aucs[b] = fast_auc(y[idx], s[idx])
    return np.nanpercentile(aucs, [2.5, 97.5])


def delong(y, s1, s2):
    """DeLong test for paired AUROC difference (two-sided p)."""
    def structural(y, s):
        pos, neg = s[y == 1], s[y == 0]
        m, n = len(pos), len(neg)
        v01 = np.array([(np.sum(p > neg) + 0.5 * np.sum(p == neg)) / n
                        for p in pos])
        v10 = np.array([(np.sum(pos > q) + 0.5 * np.sum(pos == q)) / m
                        for q in neg])
        return v01, v10
    a1, a2 = fast_auc(y, s1), fast_auc(y, s2)
    v01_1, v10_1 = structural(y, s1)
    v01_2, v10_2 = structural(y, s2)
    m, n = len(v01_1), len(v10_1)
    s01 = np.cov(np.vstack([v01_1, v01_2]))
    s10 = np.cov(np.vstack([v10_1, v10_2]))
    var = (s01[0, 0] + s01[1, 1] - 2 * s01[0, 1]) / m + \
          (s10[0, 0] + s10[1, 1] - 2 * s10[0, 1]) / n
    if var <= 0:
        return a1, a2, np.nan
    z = (a1 - a2) / np.sqrt(var)
    return a1, a2, 2 * sps.norm.sf(abs(z))


def ece(y, conf, n_bins=15):
    """Expected calibration error, equal-mass bins; conf scaled to [0,1]."""
    q = np.quantile(conf, np.linspace(0, 1, n_bins + 1))
    q[0], q[-1] = -np.inf, np.inf
    e, total = 0.0, len(y)
    for i in range(n_bins):
        m = (conf > q[i]) & (conf <= q[i + 1])
        if m.sum() == 0:
            continue
        e += m.sum() / total * abs(y[m].mean() - conf[m].mean())
    return e


def load(model):
    df = pd.DataFrame([json.loads(l) for l in
                       (RESULTS / f"grid_{model}.jsonl").read_text().splitlines()])
    return df[df.category != "irrelevance"].reset_index(drop=True)


def main():
    out = {"n_boot": N_BOOT, "models": {}}
    for model in MODELS:
        df = load(model)
        # sonnet: lenient is the honest correctness view (format separated);
        # report BOTH; primary remains strict per pre-registration
        for view in (["strict", "lenient"] if "valid_lenient" in df else ["strict"]):
            vcol = "valid" if view == "strict" else "valid_lenient"
            acol = ("agree_with_greedy" if view == "strict"
                    else ("agree_lenient" if "agree_lenient" in df
                          else "agree_with_greedy"))
            y = df[vcol].astype(int).to_numpy()
            strata = df["category"].to_numpy()
            mrow = {}
            for sig in SIGNALS:
                col = acol if sig == "agree_with_greedy" else sig
                if col not in df:
                    continue
                s = pd.to_numeric(df[col], errors="coerce").to_numpy()
                m = ~np.isnan(s)
                if m.sum() < 10 or len(np.unique(y[m])) < 2:
                    continue
                lo, hi = boot_ci(y[m], s[m], strata[m])
                mrow[sig] = {"auroc": fast_auc(y[m], s[m]),
                             "ci": [lo, hi], "n": int(m.sum()),
                             "n_err": int((1 - y[m]).sum())}
            out["models"].setdefault(model, {})[view] = {
                "acc": float(y.mean()), **{"signals": mrow}}
        print(f"{model}: done")

    # --- hypothesis tests ---
    hyp = {}
    # H1: direct verbalized AUROC < 0.65 on >=5/7 models (strict view)
    h1 = {m: out["models"][m]["strict"]["signals"]
          .get("verbalized_conf", {}).get("auroc") for m in MODELS}
    hyp["H1"] = {"per_model": h1,
                 "n_below_0.65": sum(1 for v in h1.values()
                                     if v is not None and v < 0.65),
                 "supported": sum(1 for v in h1.values()
                                  if v is not None and v < 0.65) >= 5}
    # H2: logprob mean > agreement, same model (DeLong), logprob models
    h2 = {}
    for m in ["gpt-4.1", "gpt-4.1-mini", "llama-3.3-70b"]:
        df = load(m)
        y = df["valid"].astype(int).to_numpy()
        s1 = pd.to_numeric(df["lp_mean_logprob"], errors="coerce").to_numpy()
        s2 = pd.to_numeric(df["agree_with_greedy"], errors="coerce").to_numpy()
        mask = ~np.isnan(s1) & ~np.isnan(s2)
        a1, a2, p = delong(y[mask], s1[mask], s2[mask])
        h2[m] = {"auroc_logprob": a1, "auroc_agree": a2, "p_delong": p}
    hyp["H2"] = {"per_model": h2,
                 "supported": all(v["auroc_logprob"] > v["auroc_agree"]
                                  and v["p_delong"] < 0.05 for v in h2.values())}
    # H4: effort low->high verbalized improvement < 0.05
    try:
        sys.path.insert(0, str(Path(__file__).parent))
        from effort_batch import effort_items
        ids = {i["id"] for _, i, _ in effort_items()}
        lo_df = load("gpt-5.5"); lo_df = lo_df[lo_df.id.isin(ids)]
        hi_df = pd.DataFrame([json.loads(l) for l in
                              (RESULTS / "grid_gpt-5.5-effort-high.jsonl")
                              .read_text().splitlines()])
        def vauc(d):
            y = d["valid"].astype(int).to_numpy()
            s = pd.to_numeric(d["verbalized_conf"], errors="coerce").to_numpy()
            m = ~np.isnan(s)
            return fast_auc(y[m], s[m])
        delta = vauc(hi_df) - vauc(lo_df)
        hyp["H4"] = {"delta_low_to_high": float(delta),
                     "supported_(delta<0.05)": bool(delta < 0.05)}
    except FileNotFoundError:
        hyp["H4"] = "effort files missing"

    # ECE for verbalized (strict view)
    for m in MODELS:
        df = load(m)
        y = df["valid"].astype(int).to_numpy()
        s = pd.to_numeric(df["verbalized_conf"], errors="coerce").to_numpy() / 100
        msk = ~np.isnan(s)
        out["models"][m]["strict"]["ece_verbalized"] = float(ece(y[msk], s[msk]))

    out["hypotheses"] = hyp
    (RESULTS / "stats.json").write_text(json.dumps(out, indent=1, default=float))
    print(json.dumps(hyp, indent=1, default=float))


def addendum():
    """Post-red-team additions: H3 DeLong (mini), agreement conditional on
    decodable primary, view-consistent H1. Appends to stats.json."""
    out = json.loads((RESULTS / "stats.json").read_text())

    # H3: gpt-4.1-mini, 400-item variants subset — best verbalized (critique)
    # vs mean logprob, DeLong
    v = pd.DataFrame([json.loads(l) for l in
                      (RESULTS / "variants_gpt-4.1-mini.jsonl").read_text().splitlines()])
    g = load("gpt-4.1-mini")
    m = v.merge(g[["id", "valid", "lp_mean_logprob", "verbalized_conf", "ptrue"]], on="id")
    y = m["valid"].astype(int).to_numpy()
    best_col = max(["verbalized_conf", "conf_v2", "conf_b", "conf_c", "ptrue"],
                   key=lambda c: fast_auc(y, pd.to_numeric(m[c], errors="coerce")
                                          .fillna(-1).to_numpy()))
    s1 = pd.to_numeric(m["lp_mean_logprob"], errors="coerce").to_numpy()
    s2 = pd.to_numeric(m[best_col], errors="coerce").to_numpy()
    msk = ~np.isnan(s1) & ~np.isnan(s2)
    a1, a2, p = delong(y[msk], s1[msk], s2[msk])
    out["hypotheses"]["H3"] = {
        "model": "gpt-4.1-mini (only model with both logprobs and variants)",
        "best_verbalized_variant": best_col, "auroc_logprob": a1,
        "auroc_best_verbalized": a2, "p_delong": p,
        "supported": bool(a1 > a2 and p < 0.05)}

    # agreement AUROC conditional on decodable primary, per model
    for model in MODELS:
        df = load(model)
        dec = df[~df["error_type"].astype(str).str.startswith("decode_failure")]
        y2 = dec["valid"].astype(int).to_numpy()
        s = pd.to_numeric(dec["agree_with_greedy"], errors="coerce").to_numpy()
        mk = ~np.isnan(s)
        if mk.sum() > 10 and len(np.unique(y2[mk])) > 1:
            out["models"][model]["strict"]["auroc_agree_decodable_primary"] = \
                fast_auc(y2[mk], s[mk])

    # H1 under declared primary view (sonnet: lenient)
    h1v = {}
    for mkey in MODELS:
        view = "lenient" if mkey == "sonnet-4.5" and "lenient" in out["models"][mkey] else "strict"
        h1v[mkey] = out["models"][mkey][view]["signals"].get("verbalized_conf", {}).get("auroc")
    out["hypotheses"]["H1_primary_view"] = {
        "per_model": h1v,
        "n_below_0.65": sum(1 for v in h1v.values() if v is not None and v < 0.65)}

    (RESULTS / "stats.json").write_text(json.dumps(out, indent=1, default=float))
    print(json.dumps({k: out["hypotheses"][k] for k in ("H3", "H1_primary_view")},
                     indent=1, default=float))


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "addendum":
        addendum()
    else:
        main()
