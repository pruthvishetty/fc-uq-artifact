"""Secondary (post-hoc, labeled) analysis: lenient call extraction.

Strict scoring (primary, pre-registered) uses BFCL's official decoder, which
rejects outputs that wrap the call in prose. Lenient extraction pulls the last
plausible call expression out of the text before decoding, separating
"wrong call" from "right call, non-compliant format". Adds valid_lenient and
agree_lenient columns; recomputes sample canons from raw batch outputs.

Usage: rescore_lenient.py <arm_key>   (batch arms only; needs raw_s1 json)
"""

import json
import os
import re
import sys
from pathlib import Path

sys.path.insert(0, os.path.dirname(__file__))
from batch_runner import ARMS, RESULTS, ant_text, grid_items
from harness import canonicalize, score, try_decode

CALL_LIST = re.compile(
    r"\[[A-Za-z_][\w\.]*\(.*?\)\s*(?:,\s*[A-Za-z_][\w\.]*\(.*?\)\s*)*\]", re.S)
FENCE = re.compile(r"```(?:python|json|tool_code)?\s*(.*?)```", re.S)
BARE_CALL = re.compile(r"(?m)^[A-Za-z_][\w\.]*\(.*\)\s*$")


def lenient_decode(text):
    if not text:
        return None
    d = try_decode(text)
    if d:
        return d
    candidates = FENCE.findall(text) + CALL_LIST.findall(text) + \
        BARE_CALL.findall(text)
    for c in reversed(candidates):
        d = try_decode(c.strip())
        if d:
            return d
    return None


def main(arm_key):
    arm = ARMS[arm_key]
    sep = "|" if arm["provider"] == "openai" else "--"
    s1 = json.loads((RESULTS / f"raw_s1_{arm_key}.json").read_text())
    items = {item["id"]: (item, ans) for _, item, ans in grid_items()}

    in_path = RESULTS / f"grid_{arm_key}.jsonl"
    recs = [json.loads(l) for l in in_path.read_text().splitlines()]
    changed = 0
    for rec in recs:
        iid = rec["id"]
        item, answer = items[iid]
        gdec = lenient_decode(rec.get("greedy_text") or "")
        sc = score(item, answer, gdec)
        rec["valid_lenient"] = sc["valid"]
        rec["error_type_lenient"] = sc["error_type"]
        if sc["valid"] != rec.get("valid"):
            changed += 1
        # lenient sample canons from raw stage-1 outputs
        if arm["provider"] == "openai":
            sam = s1.get(f"{iid}{sep}s")
            stexts = ([ch["message"]["content"] or "" for ch in sam["choices"]]
                      if sam else [])
        else:
            stexts = []
            for j in range(arm["k"]):
                m = s1.get(f"{iid}{sep}s{j}")
                if m is not None:
                    stexts.append(ant_text(m) or "")
        gcanon = canonicalize(gdec) if gdec is not None else None
        canons = [canonicalize(d) if (d := lenient_decode(t)) is not None
                  else "__DECODE_FAIL__" for t in stexts]
        rec["agree_lenient"] = (sum(c == gcanon for c in canons) / len(canons)
                                if gcanon is not None and canons else 0.0)

    out_path = RESULTS / f"grid_{arm_key}.jsonl"
    with out_path.open("w") as f:
        for rec in recs:
            f.write(json.dumps(rec) + "\n")
    n_valid = sum(r["valid"] for r in recs)
    n_len = sum(r["valid_lenient"] for r in recs)
    print(f"[{arm_key}] strict acc {n_valid/len(recs):.3f} -> lenient acc "
          f"{n_len/len(recs):.3f} ({changed} verdicts changed)")


if __name__ == "__main__":
    main(sys.argv[1])
