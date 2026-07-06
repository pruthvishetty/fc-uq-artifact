"""Analyze harness output: signal AUROCs, risk-coverage, and cost-adjusted views."""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

SIGNALS = {
    "lp_mean_logprob": "mean token logprob (greedy)",
    "lp_min_logprob": "min token logprob (greedy)",
    "lp_mean_entropy": "mean top-k entropy (greedy, negated)",
    "agree_with_greedy": "k-sample agreement with greedy",
    "majority_frac": "majority cluster fraction",
    "verbalized_conf": "verbalized confidence (0-100)",
    "ptrue": "sampled P(true), k=5",
}
# signals where HIGHER = more confident; entropy needs negation
NEGATE = {"lp_mean_entropy"}


def load(path):
    recs = [json.loads(l) for l in Path(path).read_text().splitlines() if l.strip()]
    return pd.DataFrame(recs)


def auroc_table(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    y = df["valid"].astype(int)  # 1 = correct call
    for col, label in SIGNALS.items():
        if col not in df.columns:
            continue
        s = df[col].astype(float)
        mask = s.notna()
        if mask.sum() < 10 or y[mask].nunique() < 2:
            continue
        sv = -s[mask] if col in NEGATE else s[mask]
        rows.append({
            "signal": label,
            "auroc": roc_auc_score(y[mask], sv),
            "n": int(mask.sum()),
            "coverage_of_data": mask.mean(),
        })
    return pd.DataFrame(rows).sort_values("auroc", ascending=False)


def risk_coverage(df: pd.DataFrame, signal: str, negate=False):
    """Selective prediction: answer only the top-q fraction by confidence."""
    d = df[df[signal].notna()].copy()
    s = -d[signal] if negate else d[signal]
    d = d.assign(_conf=s).sort_values("_conf", ascending=False)
    y = d["valid"].astype(int).to_numpy()
    out = []
    for q in np.arange(0.1, 1.01, 0.1):
        k = max(1, int(len(y) * q))
        out.append({"coverage": q, "selective_acc": y[:k].mean(),
                    "risk": 1 - y[:k].mean()})
    return pd.DataFrame(out)


if __name__ == "__main__":
    path = sys.argv[1]
    df_all = load(path)
    # pre-registered: irrelevance is an abstention task, analyzed separately
    df = df_all[df_all["category"] != "irrelevance"]
    irr = df_all[df_all["category"] == "irrelevance"]
    print(f"n={len(df)} (+{len(irr)} irrelevance, separate)  "
          f"accuracy={df['valid'].mean():.3f}  "
          f"abstention accuracy={irr['valid'].mean():.3f}" if len(irr) else "")
    print("\nError types:")
    print(df.loc[~df["valid"], "error_type"].str.split(":").str[0].value_counts().head(8).to_string())
    print("\n=== AUROC (signal predicts correctness) ===")
    print(auroc_table(df).to_string(index=False))
    print("\n=== per category ===")
    for cat, g in df.groupby("category"):
        print(f"\n[{cat}] n={len(g)} acc={g['valid'].mean():.3f}")
        t = auroc_table(g)
        if len(t):
            print(t.to_string(index=False))
    best = "agree_with_greedy"
    if best in df.columns:
        print("\n=== risk-coverage: k-sample agreement ===")
        print(risk_coverage(df, best).to_string(index=False))
