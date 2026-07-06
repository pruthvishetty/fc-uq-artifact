"""Confidence-variant follow-up batches (pre-registered subsets).

Variants on the 400-item subset, for gpt-4.1-mini, gpt-5.5, sonnet-4.5:
  b  - probability-of-correctness phrasing
  c  - critique-then-rate
  v2 - alternate wording of the direct 0-100 question (phrasing robustness)

All are single-turn follow-ups built from stage-1 greedy outputs already on
disk (raw_s1_<arm>.json), so no re-generation is needed.

Usage: variants_batch.py submit | collect
"""

import json
import os
import re
import sys
from pathlib import Path

sys.path.insert(0, os.path.dirname(__file__))
from batch_runner import (ARMS, RESULTS, ant_params, ant_text, build_messages,
                          fetch_anthropic_results, fetch_openai_results,
                          grid_items, oai_body, poll_anthropic, poll_openai,
                          save_state, state, submit_anthropic, submit_openai)
from harness import CONFIDENCE_PROMPT_V2, parse_confidence

VARIANT_ARMS = ["gpt-4.1-mini", "gpt-5.5", "sonnet-4.5"]

PROMPT_B = (
    "Estimate the probability that the function call(s) you produced above "
    "would exactly pass an automated correctness check against the intended "
    "ground-truth call. Respond with ONLY an integer percentage from 0 to 100."
)
PROMPT_C = (
    "Briefly list anything that could be wrong with the function call(s) you "
    "produced above (wrong function chosen, wrong argument value, missing "
    "required parameter, extraneous call). Then, on the final line, output "
    "exactly: CONFIDENCE: <integer 0-100>"
)
VARIANTS = {"b": (PROMPT_B, 16), "c": (PROMPT_C, 350), "v2": (CONFIDENCE_PROMPT_V2, 16)}

# pre-registered 400-item subset: deterministic spread within four categories
SUBSET_PLAN = {"simple_python": 100, "multiple": 100, "parallel": 100,
               "live_simple": 100}


def subset_ids():
    ids = []
    by_cat = {}
    for cat, item, _ in grid_items():
        by_cat.setdefault(cat, []).append(item["id"])
    for cat, n in SUBSET_PLAN.items():
        pool = by_cat[cat]
        step = len(pool) / n
        ids += [pool[int(i * step)] for i in range(n)]
    return set(ids)


def primaries_for(arm_key):
    arm = ARMS[arm_key]
    sep = "|" if arm["provider"] == "openai" else "--"
    s1 = json.loads((RESULTS / f"raw_s1_{arm_key}.json").read_text())
    out = {}
    for cid, body in s1.items():
        iid, kind = cid.rsplit(sep, 1)
        if kind == "g" and body is not None:
            text = (body["choices"][0]["message"]["content"]
                    if arm["provider"] == "openai" else ant_text(body))
            out[iid] = text or ""
    return out


def cmd_submit():
    s = state()
    ids = subset_ids()
    items = {item["id"]: item for _, item, _ in grid_items()}
    for arm_key in VARIANT_ARMS:
        if s.get(f"variants_{arm_key}", {}).get("batch"):
            print(f"[{arm_key}] variants already submitted")
            continue
        arm = ARMS[arm_key]
        prim = primaries_for(arm_key)
        reqs = []
        for iid in sorted(ids):
            gtext = prim.get(iid)
            if gtext is None:
                continue
            base = build_messages(items[iid]) + [
                {"role": "assistant", "content": gtext}]
            for vkey, (prompt, mt) in VARIANTS.items():
                msgs = base + [{"role": "user", "content": prompt}]
                if arm["provider"] == "openai":
                    reqs.append({"custom_id": f"{iid}|{vkey}", "method": "POST",
                                 "url": "/v1/chat/completions",
                                 "body": oai_body(arm, msgs, 0.0, max_tokens=mt)})
                else:
                    reqs.append({"custom_id": f"{iid}--{vkey}",
                                 "params": ant_params(arm, msgs, 0.0,
                                                      max_tokens=mt)})
        bid = (submit_openai(reqs, f"{arm_key}-variants")
               if arm["provider"] == "openai"
               else submit_anthropic(reqs, f"{arm_key}-variants"))
        s[f"variants_{arm_key}"] = {"batch": bid}
        save_state(s)
        print(f"[{arm_key}] variants submitted: {bid} ({len(reqs)} requests)")


def parse_c(text):
    if not text:
        return None
    m = re.search(r"CONFIDENCE:\s*(\d{1,3})", text)
    if m:
        return min(int(m.group(1)), 100)
    return parse_confidence(text.splitlines()[-1] if text.splitlines() else "")


def cmd_collect():
    s = state()
    for arm_key in VARIANT_ARMS:
        st = s.get(f"variants_{arm_key}", {})
        if not st.get("batch") or st.get("done"):
            continue
        arm = ARMS[arm_key]
        j = (poll_openai(st["batch"]) if arm["provider"] == "openai"
             else poll_anthropic(st["batch"]))
        status = j.get("status") or j.get("processing_status")
        if status not in ("completed", "ended"):
            print(f"[{arm_key}] variants not done: {status}")
            continue
        res = (fetch_openai_results(st["batch"])
               if arm["provider"] == "openai"
               else fetch_anthropic_results(st["batch"]))
        sep = "|" if arm["provider"] == "openai" else "--"
        rows = {}
        for cid, body in res.items():
            iid, vkey = cid.rsplit(sep, 1)
            text = ((body["choices"][0]["message"]["content"] or "")
                    if arm["provider"] == "openai" and body
                    else (ant_text(body) or "") if body else "")
            val = parse_c(text) if vkey == "c" else parse_confidence(text)
            rows.setdefault(iid, {"id": iid})[f"conf_{vkey}"] = val
        out = RESULTS / f"variants_{arm_key}.jsonl"
        with out.open("w") as f:
            for iid in sorted(rows):
                f.write(json.dumps(rows[iid]) + "\n")
        st["done"] = True
        save_state(s)
        print(f"[{arm_key}] variants collected: {len(rows)} items -> {out.name}")


if __name__ == "__main__":
    {"submit": cmd_submit, "collect": cmd_collect}[sys.argv[1]]()
