"""Native tool-calling arms (gpt-4.1, gpt-5.5) on the 400-item subset.

Same protocol as the main grid but through the tools= interface:
- tools schema via BFCL's official convert_to_tool
- primary + k samples (n param), agreement over decoded tool_calls
- confidence/P(true) follow-ups with un-executed tool-result stubs (mirrors
  the deployment case: gating BEFORE execution)
- logprobs: structurally unavailable here — that is the point of this arm.

Usage: native_fc_batch.py submit1 | collect1 | collect2
"""

import json
import os
import sys
from copy import deepcopy

sys.path.insert(0, os.path.dirname(__file__))
from bfcl_eval.constants.enums import ModelStyle
from bfcl_eval.constants.type_mappings import GORILLA_TO_OPENAPI
from bfcl_eval.model_handler.utils import convert_to_tool

from batch_runner import (RESULTS, fetch_openai_results, poll_openai,
                          save_state, state, submit_openai)
from harness import (CONFIDENCE_PROMPT, PTRUE_PROMPT, canonicalize,
                     parse_confidence, score)
from variants_batch import grid_items, subset_ids

NATIVE_ARMS = {
    "native-gpt-4.1": {"model": "gpt-4.1", "k": 10, "temp": 1.0,
                       "reasoning": None},
    "native-gpt-5.5": {"model": "gpt-5.5", "k": 4, "temp": None,
                       "reasoning": "low"},
}


def items_with_tools():
    ids = subset_ids()
    out = []
    for cat, item, answer in grid_items():
        if item["id"] not in ids:
            continue
        # convert_to_tool returns the already-wrapped {"type","function"} shape
        tools = convert_to_tool(deepcopy(item["function"]), GORILLA_TO_OPENAPI,
                                ModelStyle.OPENAI_COMPLETIONS)
        # mangled -> original name map for decode ("." replaced by "_")
        name_map = {t["function"]["name"]: f["name"]
                    for t, f in zip(tools, item["function"])}
        out.append((cat, item, answer, tools, name_map))
    return out


def body_for(arm, messages, temperature, tools=None, n=1, max_tokens=1024):
    b = {"model": arm["model"], "messages": messages}
    if arm["reasoning"]:
        b["reasoning_effort"] = arm["reasoning"]
        b["max_completion_tokens"] = max(max_tokens, 4000)
    else:
        b["temperature"] = temperature
        b["max_tokens"] = max_tokens
    if tools:
        b["tools"] = tools
    if n > 1:
        b["n"] = n
    return b


def decode_tool_calls(message, name_map):
    tcs = message.get("tool_calls")
    if not tcs:
        return None  # no call -> abstention / prose
    out = []
    for tc in tcs:
        fn = tc["function"]
        try:
            args = json.loads(fn["arguments"])
        except (json.JSONDecodeError, TypeError):
            return None
        out.append({name_map.get(fn["name"], fn["name"]): args})
    return out


def cmd_submit1():
    s = state()
    for arm_key, arm in NATIVE_ARMS.items():
        if s.get(arm_key, {}).get("stage1"):
            print(f"[{arm_key}] already submitted")
            continue
        reqs = []
        for cat, item, _, tools, _ in items_with_tools():
            messages = deepcopy(item["question"][0])
            reqs.append({"custom_id": f"{item['id']}|g", "method": "POST",
                         "url": "/v1/chat/completions",
                         "body": body_for(arm, messages, 0.0, tools)})
            reqs.append({"custom_id": f"{item['id']}|s", "method": "POST",
                         "url": "/v1/chat/completions",
                         "body": body_for(arm, messages, arm["temp"] or 1.0,
                                          tools, n=arm["k"])})
        bid = submit_openai(reqs, f"{arm_key}-s1")
        s[arm_key] = {"stage1": bid}
        save_state(s)
        print(f"[{arm_key}] stage1 submitted: {bid} ({len(reqs)} requests)")


def _gate_followup(messages, assistant_msg, prompt):
    stubs = [{"role": "tool", "tool_call_id": tc["id"],
              "content": "[verification gate] call not executed yet; "
                         "assess before execution"}
             for tc in (assistant_msg.get("tool_calls") or [])]
    amsg = {"role": "assistant",
            "content": assistant_msg.get("content"),
            **({"tool_calls": assistant_msg["tool_calls"]}
               if assistant_msg.get("tool_calls") else {})}
    return messages + [amsg] + stubs + [{"role": "user", "content": prompt}]


def cmd_collect1():
    s = state()
    for arm_key, arm in NATIVE_ARMS.items():
        st = s.get(arm_key, {})
        if not st.get("stage1") or st.get("stage2"):
            continue
        j = poll_openai(st["stage1"])
        if j["status"] != "completed":
            print(f"[{arm_key}] stage1: {j['status']}")
            continue
        res = fetch_openai_results(st["stage1"])
        (RESULTS / f"raw_s1_{arm_key}.json").write_text(json.dumps(res))
        reqs = []
        for cat, item, _, tools, _ in items_with_tools():
            g = res.get(f"{item['id']}|g")
            if not g or not g.get("choices"):
                continue
            gmsg = g["choices"][0]["message"]
            messages = deepcopy(item["question"][0])
            for prompt, tag, extra in [(CONFIDENCE_PROMPT, "c", {}),
                                       (PTRUE_PROMPT, "p", {"n": 5})]:
                msgs = _gate_followup(messages, gmsg, prompt)
                reqs.append({"custom_id": f"{item['id']}|{tag}",
                             "method": "POST", "url": "/v1/chat/completions",
                             "body": body_for(arm, msgs,
                                              1.0 if tag == "p" else 0.0,
                                              max_tokens=16, **extra)})
        bid = submit_openai(reqs, f"{arm_key}-s2")
        st["stage2"] = bid
        save_state(s)
        print(f"[{arm_key}] stage2 submitted: {bid} ({len(reqs)} requests)")


def cmd_collect2():
    s = state()
    for arm_key, arm in NATIVE_ARMS.items():
        st = s.get(arm_key, {})
        if not st.get("stage2") or st.get("merged"):
            continue
        j = poll_openai(st["stage2"])
        if j["status"] != "completed":
            print(f"[{arm_key}] stage2: {j['status']}")
            continue
        s1 = json.loads((RESULTS / f"raw_s1_{arm_key}.json").read_text())
        s2 = fetch_openai_results(st["stage2"])
        (RESULTS / f"raw_s2_{arm_key}.json").write_text(json.dumps(s2))
        out = RESULTS / f"grid_{arm_key}.jsonl"
        n = 0
        with out.open("w") as f:
            for cat, item, answer, tools, name_map in items_with_tools():
                iid = item["id"]
                rec = {"id": iid, "model": arm["model"], "category": cat,
                       "interface": "native"}
                g = s1.get(f"{iid}|g")
                if not g or not g.get("choices"):
                    rec["api_failure"] = "stage1_greedy"
                    f.write(json.dumps(rec) + "\n")
                    continue
                gmsg = g["choices"][0]["message"]
                rec["snapshot"] = g.get("model", arm["model"])
                u = g.get("usage", {})
                rec["usage_greedy"] = {"in": u.get("prompt_tokens", 0),
                                       "out": u.get("completion_tokens", 0)}
                gdec = decode_tool_calls(gmsg, name_map)
                rec["greedy_text"] = json.dumps(gmsg.get("tool_calls")) \
                    if gmsg.get("tool_calls") else (gmsg.get("content") or "")
                rec.update(score(item, answer, gdec))
                gcanon = canonicalize(gdec) if gdec is not None else None
                sam = s1.get(f"{iid}|s")
                canons = []
                if sam and sam.get("choices"):
                    for ch in sam["choices"]:
                        d = decode_tool_calls(ch["message"], name_map)
                        canons.append(canonicalize(d) if d is not None
                                      else "__NO_CALL__")
                    u = sam.get("usage", {})
                    rec["usage_samples"] = {"in": u.get("prompt_tokens", 0),
                                            "out": u.get("completion_tokens", 0)}
                rec["sample_canons"] = canons
                rec["agree_with_greedy"] = (
                    sum(c == gcanon for c in canons) / len(canons)
                    if gcanon is not None and canons else 0.0)
                c = s2.get(f"{iid}|c")
                rec["verbalized_conf"] = (parse_confidence(
                    c["choices"][0]["message"]["content"]) if c and c.get("choices")
                    else None)
                p = s2.get(f"{iid}|p")
                if p and p.get("choices"):
                    votes = [(ch["message"]["content"] or "").strip().upper()
                             .startswith("CORRECT") for ch in p["choices"]]
                    rec["ptrue"] = sum(votes) / len(votes)
                f.write(json.dumps(rec) + "\n")
                n += 1
        st["merged"] = True
        save_state(s)
        print(f"[{arm_key}] merged {n} -> {out.name}")


if __name__ == "__main__":
    {"submit1": cmd_submit1, "collect1": cmd_collect1,
     "collect2": cmd_collect2}[sys.argv[1]]()
