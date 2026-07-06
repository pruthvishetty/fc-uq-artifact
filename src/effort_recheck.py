"""W5 confound check: re-collect all three gpt-5.5 effort arms
CONTEMPORANEOUSLY on a 200-item subset (primary + verbalized conf only)
and test whether the low-vs-high McNemar decline survives when batch-timing
cannot explain it.
"""

import json
import os
import sys
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

sys.path.insert(0, os.path.dirname(__file__))
from effort_batch import effort_items
from harness import (CONFIDENCE_PROMPT, ChatClient, build_messages,
                     parse_confidence, score, try_decode)

RESULTS = Path(__file__).resolve().parent.parent / "results"
LEVELS = ["low", "medium", "high"]
N_ITEMS = 200


def main(workers=8):
    items = effort_items()[:N_ITEMS]
    client = ChatClient("https://api.openai.com/v1", os.environ["OPENAI_API_KEY"],
                        "gpt-5.5", supports_logprobs=False,
                        supports_temperature=False)
    out_path = RESULTS / "effort_recheck.jsonl"
    done = set()
    if out_path.exists():
        for l in out_path.read_text().splitlines():
            r = json.loads(l)
            done.add((r["id"], r["effort"]))

    jobs = [(cat, item, ans, lvl) for lvl in LEVELS
            for cat, item, ans in items if (item["id"], lvl) not in done]
    print(f"{len(jobs)} jobs (interleaved by level for contemporaneity)")
    # interleave levels so all three arms progress together in time
    jobs.sort(key=lambda j: j[1]["id"])

    lock = threading.Lock()

    def work(job):
        cat, item, answer, lvl = job
        messages = build_messages(item)
        body_extra = {"reasoning_effort": lvl}
        old = client.extra_body
        client_l = ChatClient(client.base_url, client.api_key, client.model,
                              supports_logprobs=False, supports_temperature=False,
                              extra_body=body_extra)
        g = client_l.chat(messages, max_tokens=4000)
        gtext = g["choices"][0]["message"]["content"] or ""
        rec = {"id": item["id"], "effort": lvl, "category": cat,
               "snapshot": g.get("model"), "greedy_text": gtext}
        rec.update(score(item, answer, try_decode(gtext)))
        conf_m = messages + [{"role": "assistant", "content": gtext},
                             {"role": "user", "content": CONFIDENCE_PROMPT}]
        c = client_l.chat(conf_m, max_tokens=2000)
        rec["verbalized_conf"] = parse_confidence(c["choices"][0]["message"]["content"])
        return rec

    with out_path.open("a") as f, ThreadPoolExecutor(max_workers=workers) as ex:
        futs = {ex.submit(work, j): j for j in jobs}
        n = 0
        for fut in as_completed(futs):
            j = futs[fut]
            try:
                rec = fut.result()
                with lock:
                    f.write(json.dumps(rec) + "\n")
                    f.flush()
                    n += 1
                    if n % 60 == 0:
                        print(f"{n}/{len(jobs)}")
            except Exception as e:
                print(f"  ! {j[1]['id']}/{j[3]}: {str(e)[:100]}")
    print("recheck collection complete")


if __name__ == "__main__":
    main()
