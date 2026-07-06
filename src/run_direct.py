"""Threaded direct-API grid runner (Gemini + OpenRouter arms).

Usage: run_direct.py <model_key> [workers]
"""

import json
import os
import sys
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

sys.path.insert(0, os.path.dirname(__file__))
from harness import ChatClient, load_category, run_item
from providers import GeminiClient

RESULTS = Path(__file__).resolve().parent.parent / "results"

# category -> item cap (pre-registered)
PLAN = {"simple_python": 399, "multiple": 199, "parallel": 199,
        "live_simple": 257, "live_multiple": 250, "irrelevance": 239}

MODELS = {
    "gemini-2.5-flash": dict(
        client=lambda: GeminiClient(os.environ["GEMINI_API_KEY"],
                                    "gemini-2.5-flash", thinking_budget=0),
        k=4, temp=0.8),
    # rerouted via OpenRouter after AI Studio daily quota exhaustion
    # (same model; access path recorded in DEVIATIONS.md)
    "gemini-2.5-pro": dict(
        client=lambda: ChatClient(
            "https://openrouter.ai/api/v1", os.environ["OPENROUTER_API_KEY"],
            "google/gemini-2.5-pro", supports_logprobs=False,
            extra_body={"reasoning": {"max_tokens": 128}}),
        k=4, temp=0.8),
    "llama-3.3-70b": dict(
        client=lambda: ChatClient(
            "https://openrouter.ai/api/v1", os.environ["OPENROUTER_API_KEY"],
            "meta-llama/llama-3.3-70b-instruct", supports_logprobs=True,
            extra_body={"provider": {"order": ["novita"], "allow_fallbacks": False,
                                     "require_parameters": True}}),
        k=10, temp=1.0),  # comparability anchor per pre-registration
}


def main(model_key: str, workers: int = 6):
    cfg = MODELS[model_key]
    client = cfg["client"]()
    out_path = RESULTS / f"grid_{model_key}.jsonl"
    done = set()
    if out_path.exists():
        for l in out_path.read_text().splitlines():
            try:
                done.add(json.loads(l)["id"])
            except (json.JSONDecodeError, KeyError):
                pass

    todo = []
    for cat, cap in PLAN.items():
        for item, answer in load_category(cat, cap):
            if item["id"] in done:
                continue
            if answer is None and "irrelevance" not in cat:
                continue
            todo.append((cat, item, answer))
    print(f"[{model_key}] {len(todo)} items to run ({len(done)} already done)")

    lock = threading.Lock()
    n_done, n_err = 0, 0

    def work(job):
        cat, item, answer = job
        rec = run_item(client, item, answer, k_samples=cfg["k"], sample_temp=cfg["temp"])
        rec["category"] = cat
        return rec

    with out_path.open("a") as f, ThreadPoolExecutor(max_workers=workers) as ex:
        futs = {ex.submit(work, j): j for j in todo}
        for fut in as_completed(futs):
            cat, item, _ = futs[fut]
            try:
                rec = fut.result()
                with lock:
                    f.write(json.dumps(rec) + "\n")
                    f.flush()
                    n_done += 1
                    if n_done % 50 == 0:
                        print(f"[{model_key}] {n_done}/{len(todo)} done, {n_err} errors")
            except Exception as e:
                n_err += 1
                print(f"  ! {item['id']}: {str(e)[:150]}")

    print(f"[{model_key}] COMPLETE: {n_done} ok, {n_err} failed")


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 6)
