"""Re-collect the sampling arm for models where the n/candidateCount
parameter was silently dropped or defective (llama-3.3-70b k=1-instead-of-10,
gemini-2.5-pro k=1-instead-of-4, gemini-2.5-flash candidate-0 always
undecodable). k samples are now k SEPARATE requests; sample texts stored.

Only the sampling-derived fields are recomputed; primary/conf/ptrue untouched.

Usage: recollect_samples.py <model_key> [workers]
"""

import json
import os
import sys
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

sys.path.insert(0, os.path.dirname(__file__))
from harness import ChatClient, build_messages, canonicalize, load_category, try_decode
from providers import GeminiClient

RESULTS = Path(__file__).resolve().parent.parent / "results"

CFG = {
    "llama-3.3-70b": dict(
        client=lambda: ChatClient(
            "https://openrouter.ai/api/v1", os.environ["OPENROUTER_API_KEY"],
            "meta-llama/llama-3.3-70b-instruct", supports_logprobs=True,
            extra_body={"provider": {"order": ["novita"], "allow_fallbacks": False,
                                     "require_parameters": True}}),
        k=10, temp=1.0),
    "gemini-2.5-pro": dict(
        client=lambda: ChatClient(
            "https://openrouter.ai/api/v1", os.environ["OPENROUTER_API_KEY"],
            "google/gemini-2.5-pro", supports_logprobs=False,
            extra_body={"reasoning": {"max_tokens": 128}}),
        k=4, temp=0.8),
    "gemini-2.5-flash": dict(
        client=lambda: GeminiClient(os.environ["GEMINI_API_KEY"],
                                    "gemini-2.5-flash", thinking_budget=0),
        k=4, temp=0.8),
}

PLAN = {"simple_python": 399, "multiple": 199, "parallel": 199,
        "live_simple": 257, "live_multiple": 250, "irrelevance": 239}


def main(model_key, workers=6):
    cfg = CFG[model_key]
    client = cfg["client"]()
    items = {}
    for cat, cap in PLAN.items():
        for item, ans in load_category(cat, cap):
            items[item["id"]] = item

    grid_path = RESULTS / f"grid_{model_key}.jsonl"
    recs = [json.loads(l) for l in grid_path.read_text().splitlines()]
    todo = [r for r in recs if "resampled_k" not in r and "greedy_text" in r]
    print(f"[{model_key}] resampling {len(todo)} items at k={cfg['k']} (separate requests)")

    lock = threading.Lock()
    done = 0

    def work(rec):
        item = items[rec["id"]]
        messages = build_messages(item)
        texts, tin, tout = [], 0, 0
        for _ in range(cfg["k"]):
            resp = client.chat(messages, temperature=cfg["temp"], n=1)
            texts.append(resp["choices"][0]["message"]["content"] or "")
            u = resp.get("usage", {})
            tin += u.get("prompt_tokens", 0)
            tout += u.get("completion_tokens", 0)
        gdec = try_decode(rec["greedy_text"] or "")
        gc = canonicalize(gdec) if gdec is not None else None
        canons = [canonicalize(d) if (d := try_decode(t)) is not None
                  else "__DECODE_FAIL__" for t in texts]
        rec["sample_texts"] = texts
        rec["sample_canons"] = canons
        rec["agree_with_greedy"] = (sum(c == gc for c in canons) / len(canons)
                                    if gc and canons else 0.0)
        allc = canons + ([gc] if gc else [])
        rec["majority_frac"] = (max(allc.count(c) for c in set(allc)) / len(allc)
                                if allc else 0.0)
        rec["usage_samples"] = {"in": tin, "out": tout}
        rec["resampled_k"] = cfg["k"]
        return rec

    with ThreadPoolExecutor(max_workers=workers) as ex:
        futs = {ex.submit(work, r): r for r in todo}
        for fut in as_completed(futs):
            r = futs[fut]
            try:
                fut.result()
            except Exception as e:
                print(f"  ! {r['id']}: {str(e)[:120]}")
            with lock:
                done += 1
                if done % 100 == 0:
                    print(f"[{model_key}] {done}/{len(todo)}")
                    grid_path.write_text(''.join(json.dumps(x) + '\n' for x in recs))

    grid_path.write_text(''.join(json.dumps(x) + '\n' for x in recs))
    n_ok = sum(1 for r in recs if r.get("resampled_k"))
    print(f"[{model_key}] COMPLETE: {n_ok}/{len(recs)} resampled")


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 6)
