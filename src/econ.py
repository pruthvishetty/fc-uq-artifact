"""Verification economics: measured cost per signal, errors-caught-per-dollar.

Prices are list prices per 1M tokens (input, output), recorded 2026-07-05.
VERIFY against provider price pages before paper freeze; batch prices (50%)
reported as a sensitivity row in the paper.
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd

RESULTS = Path(__file__).resolve().parent.parent / "results"

PRICES = {  # $ per 1M tokens: (input, output)
    "gpt-4.1": (2.00, 8.00),
    "gpt-4.1-mini": (0.40, 1.60),
    "gpt-5.5": (1.25, 10.00),
    "sonnet-4.5": (3.00, 15.00),
    "gemini-2.5-flash": (0.30, 2.50),
    "gemini-2.5-pro": (1.25, 10.00),
    "llama-3.3-70b": (0.13, 0.39),
}

SIGNAL_USAGE = {  # signal -> usage fields consumed ON TOP of the primary call
    "logprobs": [],                    # free where exposed
    "agreement": ["usage_samples"],
    "verbalized": ["usage_conf"],
    "ptrue": ["usage_ptrue"],
}
SIGNAL_COL = {"logprobs": "lp_mean_logprob", "agreement": "agree_with_greedy",
              "verbalized": "verbalized_conf", "ptrue": "ptrue"}


# primary scoring view per model (sonnet: lenient — format separated)
VIEW = {"sonnet-4.5": "valid_lenient"}


def load(model):
    df = pd.DataFrame([json.loads(l) for l in
                       (RESULTS / f"grid_{model}.jsonl").read_text().splitlines()])
    return df[df.category != "irrelevance"].reset_index(drop=True)


def signal_cost_per_1k(df, fields, price):
    pin, pout = price
    tin = tout = 0
    for f in fields:
        u = df[f].apply(lambda x: x if isinstance(x, dict) else {"in": 0, "out": 0})
        tin += u.apply(lambda x: x.get("in", 0)).sum()
        tout += u.apply(lambda x: x.get("out", 0)).sum()
    return (tin * pin + tout * pout) / 1e6 / len(df) * 1000


def errors_caught(df, col, coverage, vcol="valid"):
    """Expected errors among the flagged (1-coverage) tail under RANDOMIZED
    tie-breaking: whole confidence-tie blocks below the cut count fully; the
    block straddling the cut contributes its errors pro-rata. This is the
    achievable expectation of any implementable policy; deterministic
    tie-breaking by file order (the naive computation) is not implementable."""
    s = pd.to_numeric(df[col], errors="coerce")
    d = df[s.notna()].assign(_c=s[s.notna()])
    err = (~d[vcol].astype(bool))
    total_err = int(err.sum())
    n = len(d)
    n_flag = n - int(n * coverage)  # size of flagged tail
    blocks = (d.assign(_e=err).groupby("_c", sort=True)
              .agg(cnt=("_e", "size"), errs=("_e", "sum")))  # ascending conf
    exp_caught, remaining = 0.0, n_flag
    for _, b in blocks.iterrows():
        if remaining <= 0:
            break
        take = min(b.cnt, remaining)
        exp_caught += b.errs * (take / b.cnt)
        remaining -= take
    return exp_caught, total_err


def main():
    rows = []
    for model, price in PRICES.items():
        try:
            df = load(model)
        except FileNotFoundError:
            continue
        for sig, fields in SIGNAL_USAGE.items():
            col = SIGNAL_COL[sig]
            if col not in df or pd.to_numeric(df[col], errors="coerce").notna().sum() < 100:
                continue
            cost1k = signal_cost_per_1k(df, fields, price)
            if model == "gpt-4.1-mini" and sig == "agreement":
                cost1k *= 0.4  # headline signal is k=4 of 10 collected samples
            row = {"model": model, "signal": sig,
                   "cost_per_1k_calls_usd": round(cost1k, 3)}
            vcol = VIEW.get(model, "valid")
            for cov in (0.7, 0.8, 0.9):
                caught, total = errors_caught(df, col, cov, vcol=vcol)
                row[f"caught@{int(cov*100)}%"] = f"{caught:.1f}/{total}"
                row[f"err_per_$@{int(cov*100)}%"] = (
                    round(caught / (cost1k * len(df) / 1000), 2)
                    if cost1k > 0 else np.inf)
            rows.append(row)
    out = pd.DataFrame(rows)
    out.to_json(RESULTS / "economics.json", orient="records", indent=1)
    pd.set_option("display.width", 200)
    print(out.to_string(index=False))


if __name__ == "__main__":
    main()
