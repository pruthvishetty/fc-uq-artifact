"""Native tool-calling arm for gpt-5.5 via the Responses API batch endpoint
(Chat Completions rejects tools + reasoning_effort for this model).

Responses API has no n parameter -> k samples are k separate requests.

Usage: native55_responses.py submit1 | collect1 | collect2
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

ARM_KEY = "native55r"
K = 4


def items_with_tools():
    ids = subset_ids()
    out = []
    for cat, item, answer in grid_items():
        if item["id"] not in ids:
            continue
        tools = convert_to_tool(deepcopy(item["function"]), GORILLA_TO_OPENAPI,
                                ModelStyle.OPENAI_RESPONSES)
        name_map = {t["name"]: f["name"] for t, f in zip(tools, item["function"])}
        out.append((cat, item, answer, tools, name_map))
    return out


def body_for(input_items, tools=None, max_tokens=4000):
    b = {"model": "gpt-5.5", "input": input_items,
         "reasoning": {"effort": "low"}, "max_output_tokens": max_tokens}
    if tools:
        b["tools"] = tools
    return b


def req(cid, body):
    return {"custom_id": cid, "method": "POST", "url": "/v1/responses",
            "body": body}


def calls_of(body):
    if not body:
        return None
    return [o for o in body.get("output", []) if o.get("type") == "function_call"]


def decode_calls(fcalls, name_map):
    if not fcalls:
        return None
    out = []
    for fc in fcalls:
        try:
            args = json.loads(fc["arguments"])
        except (json.JSONDecodeError, TypeError):
            return None
        out.append({name_map.get(fc["name"], fc["name"]): args})
    return out


def out_text(body):
    txt = []
    for o in (body or {}).get("output", []):
        if o.get("type") == "message":
            txt += [c.get("text", "") for c in o.get("content", [])]
    return "".join(txt)


def usage_of(body):
    u = (body or {}).get("usage", {})
    return {"in": u.get("input_tokens", 0), "out": u.get("output_tokens", 0)}


def cmd_submit1():
    s = state()
    if s.get(ARM_KEY, {}).get("stage1"):
        print("already submitted")
        return
    reqs = []
    for cat, item, _, tools, _ in items_with_tools():
        msgs = deepcopy(item["question"][0])
        reqs.append(req(f"{item['id']}|g", body_for(msgs, tools)))
        for j in range(K):
            reqs.append(req(f"{item['id']}|s{j}", body_for(msgs, tools)))
    bid = submit_openai(reqs, f"{ARM_KEY}-s1", endpoint="/v1/responses")
    s[ARM_KEY] = {"stage1": bid}
    save_state(s)
    print(f"stage1 submitted: {bid} ({len(reqs)} requests)")


def _followup_input(item, greedy_body, prompt):
    msgs = deepcopy(item["question"][0])
    fcalls = calls_of(greedy_body)
    items_ = list(msgs)
    for fc in fcalls or []:
        items_.append({"type": "function_call", "call_id": fc["call_id"],
                       "name": fc["name"], "arguments": fc["arguments"]})
        items_.append({"type": "function_call_output", "call_id": fc["call_id"],
                       "output": "[verification gate] call not executed yet; "
                                 "assess before execution"})
    txt = out_text(greedy_body)
    if txt and not fcalls:
        items_.append({"role": "assistant", "content": txt})
    items_.append({"role": "user", "content": prompt})
    return items_


def cmd_collect1():
    s = state()
    st = s.get(ARM_KEY, {})
    if not st.get("stage1") or st.get("stage2"):
        return
    j = poll_openai(st["stage1"])
    if j["status"] != "completed":
        print(f"stage1: {j['status']}")
        return
    res = fetch_openai_results(st["stage1"])
    (RESULTS / f"raw_s1_{ARM_KEY}.json").write_text(json.dumps(res))
    reqs = []
    for cat, item, _, tools, _ in items_with_tools():
        g = res.get(f"{item['id']}|g")
        if not g:
            continue
        reqs.append(req(f"{item['id']}|c",
                        body_for(_followup_input(item, g, CONFIDENCE_PROMPT),
                                 max_tokens=2000)))
        for j2 in range(5):
            reqs.append(req(f"{item['id']}|p{j2}",
                            body_for(_followup_input(item, g, PTRUE_PROMPT),
                                     max_tokens=2000)))
    bid = submit_openai(reqs, f"{ARM_KEY}-s2", endpoint="/v1/responses")
    st["stage2"] = bid
    save_state(s)
    print(f"stage2 submitted: {bid} ({len(reqs)} requests)")


def cmd_collect2():
    s = state()
    st = s.get(ARM_KEY, {})
    if not st.get("stage2") or st.get("merged"):
        return
    j = poll_openai(st["stage2"])
    if j["status"] != "completed":
        print(f"stage2: {j['status']}")
        return
    s1 = json.loads((RESULTS / f"raw_s1_{ARM_KEY}.json").read_text())
    s2 = fetch_openai_results(st["stage2"])
    (RESULTS / f"raw_s2_{ARM_KEY}.json").write_text(json.dumps(s2))
    out = RESULTS / "grid_native-gpt-5.5.jsonl"
    n = 0
    with out.open("w") as f:
        for cat, item, answer, tools, name_map in items_with_tools():
            iid = item["id"]
            rec = {"id": iid, "model": "gpt-5.5", "category": cat,
                   "interface": "native-responses"}
            g = s1.get(f"{iid}|g")
            if not g:
                rec["api_failure"] = "stage1_greedy"
                f.write(json.dumps(rec) + "\n")
                continue
            rec["snapshot"] = g.get("model", "gpt-5.5")
            rec["usage_greedy"] = usage_of(g)
            gdec = decode_calls(calls_of(g), name_map)
            rec["greedy_text"] = (json.dumps(calls_of(g)) if calls_of(g)
                                  else out_text(g))
            rec.update(score(item, answer, gdec))
            gcanon = canonicalize(gdec) if gdec is not None else None
            canons, sin, sout = [], 0, 0
            for j2 in range(K):
                sb = s1.get(f"{iid}|s{j2}")
                if sb is None:
                    continue
                d = decode_calls(calls_of(sb), name_map)
                canons.append(canonicalize(d) if d is not None else "__NO_CALL__")
                u = usage_of(sb)
                sin += u["in"]; sout += u["out"]
            rec["usage_samples"] = {"in": sin, "out": sout}
            rec["sample_canons"] = canons
            rec["agree_with_greedy"] = (
                sum(c == gcanon for c in canons) / len(canons)
                if gcanon is not None and canons else 0.0)
            c = s2.get(f"{iid}|c")
            rec["verbalized_conf"] = parse_confidence(out_text(c)) if c else None
            votes = []
            for j2 in range(5):
                p = s2.get(f"{iid}|p{j2}")
                if p is not None:
                    votes.append(out_text(p).strip().upper().startswith("CORRECT"))
            rec["ptrue"] = sum(votes) / len(votes) if votes else None
            f.write(json.dumps(rec) + "\n")
            n += 1
    st["merged"] = True
    save_state(s)
    print(f"merged {n} -> {out.name}")


if __name__ == "__main__":
    {"submit1": cmd_submit1, "collect1": cmd_collect1,
     "collect2": cmd_collect2}[sys.argv[1]]()
