"""Publication figures -> paper/figs/*.pdf"""

import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
RESULTS, FIGS = ROOT / "results", ROOT / "paper" / "figs"
FIGS.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({"font.size": 8, "axes.titlesize": 9, "axes.labelsize": 8,
                     "figure.dpi": 150, "savefig.bbox": "tight"})

MODELS = ["gpt-4.1", "gpt-4.1-mini", "gpt-5.5", "sonnet-4.5",
          "gemini-2.5-flash", "gemini-2.5-pro", "llama-3.3-70b"]
SIG_LABEL = {"lp_mean_logprob": "logprob (mean)", "lp_min_logprob": "logprob (min)",
             "agree_with_greedy": "agreement (k samples)",
             "verbalized_conf": "verbalized (direct)", "ptrue": "P(true), k=5"}
SIG_COLOR = {"lp_mean_logprob": "#1b7837", "lp_min_logprob": "#5aae61",
             "agree_with_greedy": "#2166ac", "verbalized_conf": "#b2182b",
             "ptrue": "#ef8a62"}


def fig_forest():
    stats = json.loads((RESULTS / "stats.json").read_text())
    fig, ax = plt.subplots(figsize=(5.2, 3.6))
    y = 0
    yticks, ylabels = [], []
    for model in MODELS:
        sigs = stats["models"][model]["strict"]["signals"]
        block = [s for s in SIG_LABEL if s in sigs]
        for sig in block:
            v = sigs[sig]
            ax.errorbar(v["auroc"], y,
                        xerr=[[v["auroc"] - v["ci"][0]], [v["ci"][1] - v["auroc"]]],
                        fmt="o", ms=3.5, color=SIG_COLOR[sig], capsize=2, lw=1)
            y += 1
        yticks.append(y - (len(block) + 1) / 2)
        ylabels.append(model)
        y += 1.2
    ax.axvline(0.5, color="gray", lw=0.8, ls="--")
    ax.set_yticks(yticks)
    ax.set_yticklabels(ylabels)
    ax.set_xlabel("AUROC (predicting tool-call correctness), 95% stratified bootstrap CI")
    ax.invert_yaxis()
    handles = [plt.Line2D([], [], marker="o", ls="", color=c, label=SIG_LABEL[s])
               for s, c in SIG_COLOR.items()]
    ax.legend(handles=handles, loc="lower right", fontsize=6.5, frameon=False)
    fig.savefig(FIGS / "forest.pdf")
    print("forest.pdf")


def fig_econ():
    econ = pd.read_json(RESULTS / "economics.json")
    stats = json.loads((RESULTS / "stats.json").read_text())
    colmap = {"logprobs": "lp_mean_logprob", "agreement": "agree_with_greedy",
              "verbalized": "verbalized_conf", "ptrue": "ptrue"}
    fig, ax = plt.subplots(figsize=(4.2, 3.2))
    markers = dict(zip(MODELS, "osD^vPX"))
    for _, r in econ.iterrows():
        sig = colmap[r["signal"]]
        s = stats["models"][r["model"]]["strict"]["signals"].get(sig)
        if not s:
            continue
        x = max(r["cost_per_1k_calls_usd"], 0.02)  # $0 -> plot at floor
        ax.scatter(x, s["auroc"], color=SIG_COLOR[sig],
                   marker=markers[r["model"]], s=22,
                   edgecolor="k", linewidths=0.3, zorder=3)
    ax.set_xscale("log")
    ax.set_xlabel("marginal signal cost, USD per 1k calls (log; free plotted at $0.02)")
    ax.set_ylabel("AUROC")
    ax.axhline(0.5, color="gray", lw=0.8, ls="--")
    sig_h = [plt.Line2D([], [], marker="o", ls="", color=c, label=SIG_LABEL[s])
             for s, c in SIG_COLOR.items() if s != "lp_min_logprob"]
    mod_h = [plt.Line2D([], [], marker=m, ls="", color="gray", label=mod)
             for mod, m in markers.items()]
    leg1 = ax.legend(handles=sig_h, loc="upper left", fontsize=6, frameon=False)
    ax.add_artist(leg1)
    ax.legend(handles=mod_h, loc="lower right", fontsize=5.5, frameon=False, ncol=2)
    fig.savefig(FIGS / "econ_scatter.pdf")
    print("econ_scatter.pdf")


def fig_effort():
    sys.path.insert(0, str(Path(__file__).parent))
    from effort_batch import effort_items
    from sklearn.metrics import roc_auc_score
    ids = {i["id"] for _, i, _ in effort_items()}
    rows = []
    for label, path, restrict in [
            ("low", RESULTS / "grid_gpt-5.5.jsonl", ids),
            ("medium", RESULTS / "grid_gpt-5.5-effort-medium.jsonl", None),
            ("high", RESULTS / "grid_gpt-5.5-effort-high.jsonl", None)]:
        df = pd.DataFrame([json.loads(l) for l in path.read_text().splitlines()])
        if restrict:
            df = df[df.id.isin(restrict)]
        y = df["valid"].astype(int)
        tok = sum((r or {}).get("out", 0) for r in df["usage_greedy"]) / len(df)
        row = {"effort": label, "acc": y.mean(), "tok": tok}
        for col in ("verbalized_conf", "agree_with_greedy", "ptrue"):
            s = pd.to_numeric(df[col], errors="coerce")
            m = s.notna()
            row[col] = roc_auc_score(y[m], s[m])
        rows.append(row)
    d = pd.DataFrame(rows)
    fig, ax = plt.subplots(figsize=(3.4, 2.6))
    x = np.arange(3)
    ax.plot(x, d["verbalized_conf"], "o-", color=SIG_COLOR["verbalized_conf"],
            label="verbalized AUROC")
    ax.plot(x, d["agree_with_greedy"], "s-", color=SIG_COLOR["agree_with_greedy"],
            label="agreement AUROC")
    ax.plot(x, d["acc"], "^--", color="k", label="task accuracy")
    for i, t in enumerate(d["tok"]):
        ax.annotate(f"{int(t)} tok", (x[i], d['acc'][i]), textcoords="offset points",
                    xytext=(0, -12), ha="center", fontsize=6, color="gray")
    ax.set_xticks(x)
    ax.set_xticklabels(d["effort"])
    ax.set_xlabel("gpt-5.5 reasoning effort")
    ax.set_ylim(0.45, 1.0)
    ax.legend(fontsize=6.5, frameon=False, loc="center left")
    fig.savefig(FIGS / "effort.pdf")
    print("effort.pdf")


def fig_variants():
    from sklearn.metrics import roc_auc_score
    arms = ["gpt-4.1-mini", "gpt-5.5", "sonnet-4.5"]
    cols = [("verbalized_conf", "direct"), ("conf_v2", "direct (rewording)"),
            ("conf_b", "probability"), ("conf_c", "critique-then-rate"),
            ("ptrue", "P(true)")]
    M = np.full((len(arms), len(cols)), np.nan)
    for i, arm in enumerate(arms):
        v = pd.DataFrame([json.loads(l) for l in
                          (RESULTS / f"variants_{arm}.jsonl").read_text().splitlines()])
        g = pd.DataFrame([json.loads(l) for l in
                          (RESULTS / f"grid_{arm}.jsonl").read_text().splitlines()])
        m = v.merge(g[["id", "valid", "valid_lenient", "verbalized_conf", "ptrue"]],
                    on="id", how="left", suffixes=("", "_g"))
        y = (m["valid_lenient"] if arm == "sonnet-4.5" else m["valid"]).astype(int)
        for j, (col, _) in enumerate(cols):
            src = m[col if col in m else f"{col}_g"]
            if col in ("verbalized_conf", "ptrue") and f"{col}_g" in m:
                src = m[f"{col}_g"]
            s = pd.to_numeric(src, errors="coerce")
            msk = s.notna()
            if msk.sum() >= 10 and y[msk].nunique() > 1:
                M[i, j] = roc_auc_score(y[msk], s[msk])
    fig, ax = plt.subplots(figsize=(4.0, 1.9))
    im = ax.imshow(M, cmap="RdYlGn", vmin=0.5, vmax=0.8, aspect="auto")
    ax.set_xticks(range(len(cols)))
    ax.set_xticklabels([c[1] for c in cols], rotation=20, ha="right", fontsize=6.5)
    ax.set_yticks(range(len(arms)))
    ax.set_yticklabels(arms, fontsize=7)
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            if not np.isnan(M[i, j]):
                ax.text(j, i, f"{M[i,j]:.2f}", ha="center", va="center", fontsize=7)
    fig.colorbar(im, label="AUROC", shrink=0.8)
    fig.savefig(FIGS / "variants.pdf")
    print("variants.pdf")


def fig_risk_coverage():
    fig, ax = plt.subplots(figsize=(3.4, 2.6))
    for model, col, color, label in [
            ("gpt-4.1-mini", "lp_mean_logprob", SIG_COLOR["lp_mean_logprob"],
             "gpt-4.1-mini / logprob (purchasable)"),
            ("gpt-4.1-mini", "verbalized_conf", SIG_COLOR["verbalized_conf"],
             "gpt-4.1-mini / verbalized"),
            ("gemini-2.5-flash", "ptrue", SIG_COLOR["ptrue"],
             "gemini-2.5-flash / P(true) (best avail.)")]:
        df = pd.DataFrame([json.loads(l) for l in
                           (RESULTS / f"grid_{model}.jsonl").read_text().splitlines()])
        df = df[df.category != "irrelevance"]
        s = pd.to_numeric(df[col], errors="coerce")
        d = df[s.notna()].assign(_c=s[s.notna()]).sort_values("_c", ascending=False)
        y = d["valid"].astype(int).to_numpy()
        cov = np.arange(0.2, 1.001, 0.05)
        risk = [1 - y[:max(1, int(len(y) * c))].mean() for c in cov]
        ax.plot(cov, risk, "-", color=color, label=label, lw=1.2)
    ax.set_xlabel("coverage (fraction of calls executed unverified)")
    ax.set_ylabel("selective risk (error rate)")
    ax.legend(fontsize=6, frameon=False)
    fig.savefig(FIGS / "risk_coverage.pdf")
    print("risk_coverage.pdf")


if __name__ == "__main__":
    fig_forest()
    fig_econ()
    fig_effort()
    fig_variants()
    fig_risk_coverage()
