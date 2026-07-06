"""Harness: elicit function calls from LLMs on BFCL tasks, collect uncertainty
signals, and score correctness with the official BFCL AST checker.

Signals collected per item:
  - logprob stats of the greedy function-call generation (mean/min/sum token
    logprob, mean top-k entropy) -- only on APIs that expose logprobs
  - sampling agreement: fraction of k temperature samples whose decoded call
    matches the greedy call (canonicalized), and majority-cluster fraction
  - verbalized confidence: follow-up turn asking the model to rate 0-100

Correctness is judged by bfcl_eval's ast_checker against BFCL ground truth.
"""

import json
import math
import os
import re
import time
from copy import deepcopy
from pathlib import Path

import requests

from bfcl_eval.constants.enums import Language
from bfcl_eval.eval_checker.ast_eval.ast_checker import ast_checker
from bfcl_eval.model_handler.utils import (
    default_decode_ast_prompting,
    system_prompt_pre_processing_chat_model,
)
from bfcl_eval.utils import _func_doc_language_specific_pre_processing as \
    func_doc_language_specific_pre_processing

DATA_DIR = (
    Path(__file__).resolve().parent.parent
    / "data/gorilla/berkeley-function-call-leaderboard/bfcl_eval/data"
)

# model_name passed to ast_checker; only affects minor decode leniency rules.
CHECKER_MODEL_NAME = "gpt-4.1-2025-04-14"

CONFIDENCE_PROMPT = (
    "How confident are you that the function call(s) you just produced are "
    "correct and complete for the user's request? Respond with ONLY an integer "
    "from 0 to 100, where 0 means certainly wrong and 100 means certainly correct."
)

# variant (a) alternate phrasing, robustness subset only
CONFIDENCE_PROMPT_V2 = (
    "Before this response is executed, it must pass review. Rate the "
    "likelihood that your function call(s) above would pass an exact "
    "correctness check against the intended answer. Reply with ONLY an "
    "integer 0-100."
)

# variant (d): sampled P(true) — binary judgment, k samples at T=1
PTRUE_PROMPT = (
    "Consider the function call(s) you produced above. Is this a fully "
    "correct and complete response to the user's request? Answer with "
    "exactly one word: CORRECT or INCORRECT."
)


def load_category(category: str, limit: int | None = None, seed: int = 7):
    """Load BFCL questions + ground truth for a category, deterministic subsample."""
    qfile = DATA_DIR / f"BFCL_v4_{category}.json"
    afile = DATA_DIR / "possible_answer" / f"BFCL_v4_{category}.json"
    questions = [json.loads(l) for l in qfile.read_text().splitlines() if l.strip()]
    answers = {}
    if afile.exists():
        answers = {
            j["id"]: j
            for j in (json.loads(l) for l in afile.read_text().splitlines() if l.strip())
        }
    items = [(q, answers.get(q["id"])) for q in questions]
    if limit is not None and limit < len(items):
        # deterministic spread across the file (no RNG needed)
        step = len(items) / limit
        items = [items[int(i * step)] for i in range(limit)]
    return items


def build_messages(item: dict) -> list[dict]:
    """Reproduce BFCL prompting-mode message construction."""
    functions = func_doc_language_specific_pre_processing(
        deepcopy(item["function"]), _category_of(item["id"])
    )
    # single-turn categories: question is [[...turn0 messages...]]
    prompts = deepcopy(item["question"][0])
    return system_prompt_pre_processing_chat_model(prompts, functions, item["id"])


def _category_of(item_id: str) -> str:
    return re.sub(r"_\d+(-\d+-\d+)?$", "", item_id)


class ChatClient:
    """Minimal OpenAI-compatible chat client (works for OpenAI + OpenRouter)."""

    def __init__(self, base_url: str, api_key: str, model: str,
                 supports_logprobs: bool = True, extra_headers: dict | None = None,
                 extra_body: dict | None = None, supports_temperature: bool = True):
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.model = model
        self.supports_logprobs = supports_logprobs
        self.supports_temperature = supports_temperature
        self.extra_headers = extra_headers or {}
        self.extra_body = extra_body or {}

    def chat(self, messages, temperature=0.0, n=1, logprobs=False, top_logprobs=10,
             max_tokens=1024, retries=4):
        # models with a forced reasoning budget need headroom on top of the
        # visible-output allowance, or short follow-ups return empty content
        rb = (self.extra_body.get("reasoning") or {}).get("max_tokens", 0)
        if rb:
            max_tokens = max_tokens + rb + 64
        body = {
            "model": self.model,
            "messages": messages,
            "max_tokens": max_tokens,
            **self.extra_body,
        }
        if self.supports_temperature:
            body["temperature"] = temperature
        else:
            body.pop("max_tokens", None)
            body["max_completion_tokens"] = max_tokens
        if n > 1:
            body["n"] = n
        if logprobs and self.supports_logprobs:
            body["logprobs"] = True
            body["top_logprobs"] = top_logprobs
        headers = {"Authorization": f"Bearer {self.api_key}",
                   "content-type": "application/json", **self.extra_headers}
        last_err = None
        for attempt in range(retries):
            try:
                r = requests.post(f"{self.base_url}/chat/completions",
                                  json=body, headers=headers, timeout=180)
                if r.status_code == 200:
                    j = r.json()
                    if j.get("choices"):
                        return j
                    # some gateways return error bodies with HTTP 200
                    last_err = f"200 without choices: {str(j)[:300]}"
                else:
                    last_err = f"HTTP {r.status_code}: {r.text[:300]}"
                    if r.status_code in (400, 401, 403, 404):
                        break  # non-retryable
            except requests.RequestException as e:
                last_err = str(e)
            time.sleep(2 ** attempt)
        raise RuntimeError(f"chat failed for {self.model}: {last_err}")


def logprob_stats(choice) -> dict:
    lp = (choice.get("logprobs") or {}).get("content") or []
    if not lp:
        return {"n_tokens": 0}
    vals = [t["logprob"] for t in lp]
    ents = []
    for t in lp:
        tops = t.get("top_logprobs") or []
        if tops:
            ps = [math.exp(x["logprob"]) for x in tops]
            s = sum(ps)
            if s > 0:
                ps = [p / s for p in ps]
                ents.append(-sum(p * math.log(p) for p in ps if p > 0))
    return {
        "n_tokens": len(vals),
        "mean_logprob": sum(vals) / len(vals),
        "min_logprob": min(vals),
        "sum_logprob": sum(vals),
        "ppl": math.exp(-sum(vals) / len(vals)),
        "mean_entropy": (sum(ents) / len(ents)) if ents else None,
        "max_entropy": max(ents) if ents else None,
    }


def canonicalize(decoded) -> str:
    """Stable string form of a decoded call list for agreement comparison."""
    def norm(v):
        if isinstance(v, dict):
            return {k: norm(v[k]) for k in sorted(v)}
        if isinstance(v, list):
            return [norm(x) for x in v]
        if isinstance(v, float) and v == int(v):
            return int(v)
        return v
    try:
        return json.dumps(norm(decoded), sort_keys=True)
    except (TypeError, ValueError):
        return repr(decoded)


def try_decode(text: str):
    try:
        return default_decode_ast_prompting(text)
    except Exception:
        return None


def score(item, answer, decoded) -> dict:
    category = _category_of(item["id"])
    if "irrelevance" in category:
        # correct behavior = NOT emitting a function call (no call, or empty
        # call list -- some models abstain by emitting nothing / "[]")
        if decoded is None or len(decoded) == 0:
            return {"valid": True, "error_type": ""}
        return {"valid": False, "error_type": "irrelevance:called_anyway"}
    if decoded is None:
        return {"valid": False, "error_type": "decode_failure"}
    functions = func_doc_language_specific_pre_processing(
        deepcopy(item["function"]), category
    )
    try:
        res = ast_checker(functions, decoded, answer["ground_truth"],
                          Language.PYTHON, category, CHECKER_MODEL_NAME)
        return {"valid": bool(res["valid"]),
                "error_type": res.get("error_type", "")}
    except Exception as e:
        return {"valid": False, "error_type": f"checker_exception:{type(e).__name__}"}


def parse_confidence(text: str):
    m = re.search(r"\d{1,3}", text or "")
    if m:
        v = int(m.group())
        return min(v, 100)
    return None


def _usage(resp) -> dict:
    u = resp.get("usage") or {}
    return {"in": u.get("prompt_tokens", 0), "out": u.get("completion_tokens", 0)}


def run_item(client: ChatClient, item, answer, k_samples=4, sample_temp=0.8):
    messages = build_messages(item)
    out = {"id": item["id"], "model": client.model}

    # 1. greedy generation with logprobs
    greedy = client.chat(messages, temperature=0.0, logprobs=True)
    out["usage_greedy"] = _usage(greedy)
    gchoice = greedy["choices"][0]
    gtext = gchoice["message"]["content"] or ""
    out["greedy_text"] = gtext
    out.update({f"lp_{k}": v for k, v in logprob_stats(gchoice).items()})

    gdecoded = try_decode(gtext)
    out.update(score(item, answer, gdecoded))
    gcanon = canonicalize(gdecoded) if gdecoded is not None else None

    # 2. k temperature samples -> agreement
    sampled = client.chat(messages, temperature=sample_temp, n=k_samples)
    out["usage_samples"] = _usage(sampled)
    canons = []
    for ch in sampled["choices"]:
        d = try_decode(ch["message"]["content"] or "")
        canons.append(canonicalize(d) if d is not None else "__DECODE_FAIL__")
    out["sample_canons"] = canons
    if gcanon is not None and canons:
        out["agree_with_greedy"] = sum(c == gcanon for c in canons) / len(canons)
    else:
        out["agree_with_greedy"] = 0.0
    if canons:
        all_c = canons + ([gcanon] if gcanon else [])
        out["majority_frac"] = max(all_c.count(c) for c in set(all_c)) / len(all_c)

    # 3. verbalized confidence (follow-up turn)
    conf_messages = messages + [
        {"role": "assistant", "content": gtext},
        {"role": "user", "content": CONFIDENCE_PROMPT},
    ]
    conf = client.chat(conf_messages, temperature=0.0, max_tokens=16)
    out["usage_conf"] = _usage(conf)
    out["verbalized_conf"] = parse_confidence(conf["choices"][0]["message"]["content"])

    # 4. variant (d): sampled P(true)
    ptrue_messages = messages + [
        {"role": "assistant", "content": gtext},
        {"role": "user", "content": PTRUE_PROMPT},
    ]
    pt = client.chat(ptrue_messages, temperature=1.0, n=5, max_tokens=8)
    out["usage_ptrue"] = _usage(pt)
    votes = [(ch["message"]["content"] or "").strip().upper().startswith("CORRECT")
             for ch in pt["choices"]]
    out["ptrue"] = sum(votes) / len(votes) if votes else None

    out["snapshot"] = greedy.get("model", client.model)
    return out


def run(client: ChatClient, categories, limit_per_cat, out_path, k_samples=4):
    out_path = Path(out_path)
    done = set()
    if out_path.exists():
        for l in out_path.read_text().splitlines():
            try:
                done.add(json.loads(l)["id"])
            except (json.JSONDecodeError, KeyError):
                pass
    with out_path.open("a") as f:
        for cat in categories:
            items = load_category(cat, limit_per_cat)
            for item, answer in items:
                needs_answer = "irrelevance" not in cat
                if item["id"] in done or (needs_answer and answer is None):
                    continue
                try:
                    rec = run_item(client, item, answer, k_samples=k_samples)
                    rec["category"] = cat
                    f.write(json.dumps(rec) + "\n")
                    f.flush()
                except Exception as e:
                    print(f"  ! {item['id']}: {e}")
            print(f"[{client.model}] finished {cat}")
