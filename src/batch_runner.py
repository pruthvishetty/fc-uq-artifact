"""Two-stage batch pipeline for OpenAI + Anthropic arms.

Stage 1: primary generation (+logprobs where supported) and k samples.
Stage 2: verbalized confidence (a) + sampled P(true) (d), built from stage-1
         primary outputs.
Merge:   score everything with the official BFCL checker into
         results/grid_<model>.jsonl (same schema as run_direct.py output).

Usage:
  batch_runner.py submit1            # submit stage-1 batches for all arms
  batch_runner.py status             # poll all pending batches
  batch_runner.py collect1           # fetch stage-1, submit stage-2
  batch_runner.py collect2           # fetch stage-2, merge + score
"""

import json
import os
import sys
from pathlib import Path

import requests

sys.path.insert(0, os.path.dirname(__file__))
from harness import (CONFIDENCE_PROMPT, PTRUE_PROMPT, build_messages, canonicalize,
                     load_category, logprob_stats, parse_confidence, score,
                     try_decode)

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"
STATE_F = RESULTS / "batch_state.json"

PLAN = {"simple_python": 399, "multiple": 199, "parallel": 199,
        "live_simple": 257, "live_multiple": 250, "irrelevance": 239}

ARMS = {
    "gpt-4.1":      {"provider": "openai", "model": "gpt-4.1", "k": 10,
                     "temp": 1.0, "logprobs": True, "reasoning": None},
    "gpt-4.1-mini": {"provider": "openai", "model": "gpt-4.1-mini", "k": 10,
                     "temp": 0.8, "logprobs": True, "reasoning": None},
    "gpt-5.5":      {"provider": "openai", "model": "gpt-5.5", "k": 4,
                     "temp": None, "logprobs": False, "reasoning": "low"},
    "sonnet-4.5":   {"provider": "anthropic", "model": "claude-sonnet-4-5",
                     "k": 4, "temp": 0.8, "logprobs": False, "reasoning": None},
}

OAI_KEY = os.environ["OPENAI_API_KEY"]
ANT_KEY = os.environ["ANTHROPIC_API_KEY"]
ANT_HEADERS = {"x-api-key": ANT_KEY, "anthropic-version": "2023-06-01",
               "content-type": "application/json"}


def state():
    return json.loads(STATE_F.read_text()) if STATE_F.exists() else {}


def save_state(s):
    STATE_F.write_text(json.dumps(s, indent=1))


def grid_items():
    out = []
    for cat, cap in PLAN.items():
        for item, answer in load_category(cat, cap):
            if answer is None and "irrelevance" not in cat:
                continue
            out.append((cat, item, answer))
    return out


# ---------- request builders ----------

def oai_body(arm, messages, temperature, n=1, logprobs=False, max_tokens=1024):
    b = {"model": arm["model"], "messages": messages}
    if arm["reasoning"]:
        b["reasoning_effort"] = arm["reasoning"]
        b["max_completion_tokens"] = max(max_tokens, 4000)
    else:
        b["temperature"] = temperature
        b["max_tokens"] = max_tokens
    if n > 1:
        b["n"] = n
    if logprobs and arm["logprobs"]:
        b["logprobs"] = True
        b["top_logprobs"] = 10
    return b


def ant_params(arm, messages, temperature, max_tokens=1024):
    system = ""
    msgs = []
    for m in messages:
        if m["role"] == "system":
            system = m["content"]
        else:
            msgs.append(m)
    p = {"model": arm["model"], "max_tokens": max_tokens,
         "temperature": min(temperature, 1.0), "messages": msgs}
    if system:
        p["system"] = system
    return p


def stage1_requests(arm_key):
    arm = ARMS[arm_key]
    reqs = []
    for cat, item, _ in grid_items():
        messages = build_messages(item)
        if arm["provider"] == "openai":
            reqs.append({"custom_id": f"{item['id']}|g", "method": "POST",
                         "url": "/v1/chat/completions",
                         "body": oai_body(arm, messages, 0.0, logprobs=True)})
            reqs.append({"custom_id": f"{item['id']}|s", "method": "POST",
                         "url": "/v1/chat/completions",
                         "body": oai_body(arm, messages, arm["temp"] or 1.0,
                                          n=arm["k"])})
        else:
            reqs.append({"custom_id": f"{item['id']}--g",
                         "params": ant_params(arm, messages, 0.0)})
            for j in range(arm["k"]):
                reqs.append({"custom_id": f"{item['id']}--s{j}",
                             "params": ant_params(arm, messages, arm["temp"])})
    return reqs


def stage2_requests(arm_key, primaries):
    """primaries: {item_id: greedy_text}"""
    arm = ARMS[arm_key]
    reqs = []
    for cat, item, _ in grid_items():
        gtext = primaries.get(item["id"])
        if gtext is None:
            continue
        base = build_messages(item) + [{"role": "assistant", "content": gtext}]
        conf_m = base + [{"role": "user", "content": CONFIDENCE_PROMPT}]
        pt_m = base + [{"role": "user", "content": PTRUE_PROMPT}]
        if arm["provider"] == "openai":
            reqs.append({"custom_id": f"{item['id']}|c", "method": "POST",
                         "url": "/v1/chat/completions",
                         "body": oai_body(arm, conf_m, 0.0, max_tokens=16)})
            reqs.append({"custom_id": f"{item['id']}|p", "method": "POST",
                         "url": "/v1/chat/completions",
                         "body": oai_body(arm, pt_m, 1.0, n=5, max_tokens=8)})
        else:
            reqs.append({"custom_id": f"{item['id']}--c",
                         "params": ant_params(arm, conf_m, 0.0, max_tokens=16)})
            for j in range(5):
                reqs.append({"custom_id": f"{item['id']}--p{j}",
                             "params": ant_params(arm, pt_m, 1.0, max_tokens=8)})
    return reqs


# ---------- submit / poll / fetch ----------

def submit_openai(reqs, tag, endpoint="/v1/chat/completions"):
    jsonl = "\n".join(json.dumps(r) for r in reqs)
    up = requests.post("https://api.openai.com/v1/files",
                       headers={"Authorization": f"Bearer {OAI_KEY}"},
                       files={"file": (f"{tag}.jsonl", jsonl)},
                       data={"purpose": "batch"}, timeout=300)
    up.raise_for_status()
    fid = up.json()["id"]
    b = requests.post("https://api.openai.com/v1/batches",
                      headers={"Authorization": f"Bearer {OAI_KEY}",
                               "content-type": "application/json"},
                      json={"input_file_id": fid,
                            "endpoint": endpoint,
                            "completion_window": "24h",
                            "metadata": {"tag": tag}}, timeout=60)
    b.raise_for_status()
    return b.json()["id"]


def submit_anthropic(reqs, tag):
    b = requests.post("https://api.anthropic.com/v1/messages/batches",
                      headers=ANT_HEADERS,
                      json={"requests": reqs}, timeout=600)
    b.raise_for_status()
    return b.json()["id"]


def poll_openai(bid):
    r = requests.get(f"https://api.openai.com/v1/batches/{bid}",
                     headers={"Authorization": f"Bearer {OAI_KEY}"}, timeout=60)
    r.raise_for_status()
    return r.json()


def poll_anthropic(bid):
    r = requests.get(f"https://api.anthropic.com/v1/messages/batches/{bid}",
                     headers=ANT_HEADERS, timeout=60)
    r.raise_for_status()
    return r.json()


def fetch_openai_results(bid):
    j = poll_openai(bid)
    assert j["status"] == "completed", j["status"]
    out = {}
    for fkey in ("output_file_id", "error_file_id"):
        fid = j.get(fkey)
        if not fid:
            continue
        r = requests.get(f"https://api.openai.com/v1/files/{fid}/content",
                         headers={"Authorization": f"Bearer {OAI_KEY}"}, timeout=600)
        r.raise_for_status()
        for line in r.text.splitlines():
            if not line.strip():
                continue
            rec = json.loads(line)
            resp = rec.get("response", {})
            out[rec["custom_id"]] = (resp.get("body")
                                     if resp.get("status_code") == 200 else None)
    return out


def fetch_anthropic_results(bid):
    j = poll_anthropic(bid)
    assert j["processing_status"] == "ended", j["processing_status"]
    r = requests.get(j["results_url"], headers=ANT_HEADERS, timeout=600)
    r.raise_for_status()
    out = {}
    for line in r.text.splitlines():
        if not line.strip():
            continue
        rec = json.loads(line)
        res = rec["result"]
        out[rec["custom_id"]] = (res["message"]
                                 if res["type"] == "succeeded" else None)
    return out


def ant_text(msg):
    if msg is None:
        return None
    return "".join(b.get("text", "") for b in msg["content"] if b["type"] == "text")


def ant_usage(msg):
    if msg is None:
        return {"in": 0, "out": 0}
    return {"in": msg["usage"]["input_tokens"], "out": msg["usage"]["output_tokens"]}


def oai_usage(body):
    if body is None:
        return {"in": 0, "out": 0}
    u = body.get("usage", {})
    return {"in": u.get("prompt_tokens", 0), "out": u.get("completion_tokens", 0)}


# ---------- merge + score ----------

def merge(arm_key, s1, s2, arm=None, items=None, out_name=None):
    arm = arm or ARMS[arm_key]
    items = items if items is not None else grid_items()
    sep = "|" if arm["provider"] == "openai" else "--"
    out_path = RESULTS / (out_name or f"grid_{arm_key}.jsonl")
    n = 0
    with out_path.open("w") as f:
        for cat, item, answer in items:
            iid = item["id"]
            rec = {"id": iid, "model": arm["model"], "category": cat}
            # primary
            if arm["provider"] == "openai":
                g = s1.get(f"{iid}{sep}g")
                if g is None or not g.get("choices"):
                    rec["api_failure"] = "stage1_greedy"
                    f.write(json.dumps(rec) + "\n")
                    continue
                gch = g["choices"][0]
                gtext = gch["message"]["content"] or ""
                rec["snapshot"] = g.get("model", arm["model"])
                rec["usage_greedy"] = oai_usage(g)
                rec.update({f"lp_{k}": v for k, v in logprob_stats(gch).items()})
                sam = s1.get(f"{iid}{sep}s")
                stexts = ([ch["message"]["content"] or ""
                           for ch in sam["choices"]] if sam else [])
                rec["usage_samples"] = oai_usage(sam)
            else:
                g = s1.get(f"{iid}{sep}g")
                if g is None:
                    rec["api_failure"] = "stage1_greedy"
                    f.write(json.dumps(rec) + "\n")
                    continue
                gtext = ant_text(g) or ""
                rec["snapshot"] = g.get("model", arm["model"])
                rec["usage_greedy"] = ant_usage(g)
                stexts, sin, sout = [], 0, 0
                for j in range(arm["k"]):
                    m = s1.get(f"{iid}{sep}s{j}")
                    if m is not None:
                        stexts.append(ant_text(m) or "")
                        u = ant_usage(m)
                        sin += u["in"]; sout += u["out"]
                rec["usage_samples"] = {"in": sin, "out": sout}

            rec["greedy_text"] = gtext
            gdec = try_decode(gtext)
            rec.update(score(item, answer, gdec))
            gcanon = canonicalize(gdec) if gdec is not None else None
            canons = [canonicalize(d) if (d := try_decode(t)) is not None
                      else "__DECODE_FAIL__" for t in stexts]
            rec["sample_canons"] = canons
            rec["agree_with_greedy"] = (sum(c == gcanon for c in canons) / len(canons)
                                        if gcanon is not None and canons else 0.0)
            if canons:
                allc = canons + ([gcanon] if gcanon else [])
                rec["majority_frac"] = max(allc.count(c) for c in set(allc)) / len(allc)

            # stage 2
            if arm["provider"] == "openai":
                c = s2.get(f"{iid}{sep}c")
                rec["verbalized_conf"] = (parse_confidence(
                    c["choices"][0]["message"]["content"]) if c else None)
                rec["usage_conf"] = oai_usage(c)
                p = s2.get(f"{iid}{sep}p")
                if p and p.get("choices"):
                    votes = [(ch["message"]["content"] or "").strip().upper()
                             .startswith("CORRECT") for ch in p["choices"]]
                    rec["ptrue"] = sum(votes) / len(votes)
                rec["usage_ptrue"] = oai_usage(p)
            else:
                c = s2.get(f"{iid}{sep}c")
                rec["verbalized_conf"] = (parse_confidence(ant_text(c))
                                          if c else None)
                rec["usage_conf"] = ant_usage(c)
                votes, pin, pout = [], 0, 0
                for j in range(5):
                    m = s2.get(f"{iid}{sep}p{j}")
                    if m is not None:
                        votes.append((ant_text(m) or "").strip().upper()
                                     .startswith("CORRECT"))
                        u = ant_usage(m)
                        pin += u["in"]; pout += u["out"]
                rec["ptrue"] = sum(votes) / len(votes) if votes else None
                rec["usage_ptrue"] = {"in": pin, "out": pout}

            f.write(json.dumps(rec) + "\n")
            n += 1
    print(f"[{arm_key}] merged {n} scored items -> {out_path.name}")


# ---------- CLI ----------

def cmd_submit1():
    s = state()
    for arm_key, arm in ARMS.items():
        if s.get(arm_key, {}).get("stage1"):
            print(f"[{arm_key}] stage1 already submitted")
            continue
        reqs = stage1_requests(arm_key)
        bid = (submit_openai(reqs, f"{arm_key}-s1")
               if arm["provider"] == "openai"
               else submit_anthropic(reqs, f"{arm_key}-s1"))
        s.setdefault(arm_key, {})["stage1"] = bid
        save_state(s)
        print(f"[{arm_key}] stage1 submitted: {bid} ({len(reqs)} requests)")


def cmd_status():
    s = state()
    for arm_key, st in s.items():
        arm = ARMS[arm_key]
        for stage in ("stage1", "stage2"):
            bid = st.get(stage)
            if not bid:
                continue
            j = (poll_openai(bid) if arm["provider"] == "openai"
                 else poll_anthropic(bid))
            status = j.get("status") or j.get("processing_status")
            counts = j.get("request_counts", {})
            print(f"[{arm_key}] {stage}: {status} {counts}")


def cmd_collect1():
    s = state()
    for arm_key, arm in ARMS.items():
        st = s.get(arm_key, {})
        if not st.get("stage1") or st.get("stage2"):
            continue
        j = (poll_openai(st["stage1"]) if arm["provider"] == "openai"
             else poll_anthropic(st["stage1"]))
        status = j.get("status") or j.get("processing_status")
        if status not in ("completed", "ended"):
            print(f"[{arm_key}] stage1 not done: {status}")
            continue
        res = (fetch_openai_results(st["stage1"])
               if arm["provider"] == "openai"
               else fetch_anthropic_results(st["stage1"]))
        (RESULTS / f"raw_s1_{arm_key}.json").write_text(json.dumps(res))
        sep = "|" if arm["provider"] == "openai" else "--"
        primaries = {}
        for cid, body in res.items():
            iid, kind = cid.rsplit(sep, 1)
            if kind == "g" and body is not None:
                text = (body["choices"][0]["message"]["content"]
                        if arm["provider"] == "openai" else ant_text(body))
                primaries[iid] = text or ""
        reqs = stage2_requests(arm_key, primaries)
        bid = (submit_openai(reqs, f"{arm_key}-s2")
               if arm["provider"] == "openai"
               else submit_anthropic(reqs, f"{arm_key}-s2"))
        st["stage2"] = bid
        save_state(s)
        print(f"[{arm_key}] stage2 submitted: {bid} ({len(reqs)} requests)")


def cmd_collect2():
    s = state()
    for arm_key, arm in ARMS.items():
        st = s.get(arm_key, {})
        if not st.get("stage2") or st.get("merged"):
            continue
        j = (poll_openai(st["stage2"]) if arm["provider"] == "openai"
             else poll_anthropic(st["stage2"]))
        status = j.get("status") or j.get("processing_status")
        if status not in ("completed", "ended"):
            print(f"[{arm_key}] stage2 not done: {status}")
            continue
        s1 = json.loads((RESULTS / f"raw_s1_{arm_key}.json").read_text())
        s2 = (fetch_openai_results(st["stage2"])
              if arm["provider"] == "openai"
              else fetch_anthropic_results(st["stage2"]))
        (RESULTS / f"raw_s2_{arm_key}.json").write_text(json.dumps(s2))
        merge(arm_key, s1, s2)
        st["merged"] = True
        save_state(s)


if __name__ == "__main__":
    {"submit1": cmd_submit1, "status": cmd_status,
     "collect1": cmd_collect1, "collect2": cmd_collect2}[sys.argv[1]]()
