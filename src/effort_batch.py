"""gpt-5.5 reasoning-effort study: medium + high arms on the pre-registered
500-item subset (low arm = the corresponding subset of the main grid).

Usage: effort_batch.py submit1 | collect1 | collect2
"""

import json
import os
import sys

sys.path.insert(0, os.path.dirname(__file__))
from batch_runner import (RESULTS, build_messages, fetch_openai_results,
                          merge, oai_body, poll_openai, save_state, state,
                          stage2_requests, submit_openai)
from harness import CONFIDENCE_PROMPT, PTRUE_PROMPT, load_category

EFFORT_PLAN = {"simple_python": 150, "multiple": 125, "parallel": 125,
               "live_simple": 100}
LEVELS = ["medium", "high"]


def arm_for(level):
    return {"provider": "openai", "model": "gpt-5.5", "k": 4, "temp": None,
            "logprobs": False, "reasoning": level}


def effort_items():
    out = []
    for cat, cap in EFFORT_PLAN.items():
        for item, answer in load_category(cat, cap):
            if answer is None:
                continue
            out.append((cat, item, answer))
    return out


def cmd_submit1():
    s = state()
    items = effort_items()
    print(f"effort subset: {len(items)} items")
    for lvl in LEVELS:
        key = f"effort_{lvl}"
        if s.get(key, {}).get("stage1"):
            print(f"[{key}] already submitted")
            continue
        arm = arm_for(lvl)
        reqs = []
        for cat, item, _ in items:
            messages = build_messages(item)
            reqs.append({"custom_id": f"{item['id']}|g", "method": "POST",
                         "url": "/v1/chat/completions",
                         "body": oai_body(arm, messages, 0.0)})
            reqs.append({"custom_id": f"{item['id']}|s", "method": "POST",
                         "url": "/v1/chat/completions",
                         "body": oai_body(arm, messages, 1.0, n=arm["k"])})
        bid = submit_openai(reqs, f"gpt-5.5-{key}-s1")
        s[key] = {"stage1": bid}
        save_state(s)
        print(f"[{key}] stage1 submitted: {bid} ({len(reqs)} requests)")


def cmd_collect1():
    s = state()
    items = effort_items()
    for lvl in LEVELS:
        key = f"effort_{lvl}"
        st = s.get(key, {})
        if not st.get("stage1") or st.get("stage2"):
            continue
        j = poll_openai(st["stage1"])
        if j["status"] != "completed":
            print(f"[{key}] stage1: {j['status']}")
            continue
        res = fetch_openai_results(st["stage1"])
        (RESULTS / f"raw_s1_{key}.json").write_text(json.dumps(res))
        arm = arm_for(lvl)
        primaries = {}
        for cid, body in res.items():
            iid, kind = cid.rsplit("|", 1)
            if kind == "g" and body is not None:
                primaries[iid] = body["choices"][0]["message"]["content"] or ""
        reqs = []
        for cat, item, _ in items:
            gtext = primaries.get(item["id"])
            if gtext is None:
                continue
            base = build_messages(item) + [{"role": "assistant", "content": gtext}]
            reqs.append({"custom_id": f"{item['id']}|c", "method": "POST",
                         "url": "/v1/chat/completions",
                         "body": oai_body(arm, base + [
                             {"role": "user", "content": CONFIDENCE_PROMPT}],
                             0.0, max_tokens=16)})
            reqs.append({"custom_id": f"{item['id']}|p", "method": "POST",
                         "url": "/v1/chat/completions",
                         "body": oai_body(arm, base + [
                             {"role": "user", "content": PTRUE_PROMPT}],
                             1.0, n=5, max_tokens=8)})
        bid = submit_openai(reqs, f"gpt-5.5-{key}-s2")
        st["stage2"] = bid
        save_state(s)
        print(f"[{key}] stage2 submitted: {bid} ({len(reqs)} requests)")


def cmd_collect2():
    s = state()
    items = effort_items()
    for lvl in LEVELS:
        key = f"effort_{lvl}"
        st = s.get(key, {})
        if not st.get("stage2") or st.get("merged"):
            continue
        j = poll_openai(st["stage2"])
        if j["status"] != "completed":
            print(f"[{key}] stage2: {j['status']}")
            continue
        s1 = json.loads((RESULTS / f"raw_s1_{key}.json").read_text())
        s2 = fetch_openai_results(st["stage2"])
        (RESULTS / f"raw_s2_{key}.json").write_text(json.dumps(s2))
        merge(key, s1, s2, arm=arm_for(lvl), items=items,
              out_name=f"grid_gpt-5.5-effort-{lvl}.jsonl")
        st["merged"] = True
        save_state(s)


if __name__ == "__main__":
    {"submit1": cmd_submit1, "collect1": cmd_collect1,
     "collect2": cmd_collect2}[sys.argv[1]]()
