"""Multi-turn case study: run gpt-4.1-mini through BFCL v4 multi_turn_base in
prompting mode, collecting per-step uncertainty signals, and score episodes
with the official multi_turn_checker.

Per model step:
  - primary generation at T=0 with logprobs=true, top_logprobs=10
  - k=3 extra samples at T=0.8 -> step agreement (fraction of samples whose
    decoded call list matches the primary's, canonicalized on the AST decode)
  - execution of the primary's calls against the BFCL mock APIs (reusing
    bfcl_eval's execute_multi_turn_func_call), errors recorded
The turn/step protocol replicates bfcl_eval.model_handler.base_handler
.inference_multi_turn_prompting exactly (same decode helper, same tool-result
formatting, same MAXIMUM_STEP_LIMIT=20 force-quit rule).

Also provides replay_with_substitution(): deterministically replays a recorded
episode prefix (no API calls -- the mock APIs are deterministic so identical
step texts reproduce identical context), substitutes a majority-vote output at
one flagged step, then continues live greedy generation. Used by the gating
simulation in multiturn_analysis.py.

Usage:  .venv/bin/python src/multiturn.py  [n_episodes] [n_threads]
Writes: results/multiturn_gpt-4.1-mini.jsonl (one record per episode).
"""

import json
import os
import re
import sys
import threading
import uuid
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from copy import deepcopy
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from harness import ChatClient, canonicalize, logprob_stats

from bfcl_eval.constants.default_prompts import MAXIMUM_STEP_LIMIT
from bfcl_eval.eval_checker.multi_turn_eval import multi_turn_utils
from bfcl_eval.eval_checker.multi_turn_eval.multi_turn_checker import (
    multi_turn_checker,
)
from bfcl_eval.eval_checker.multi_turn_eval.multi_turn_utils import (
    execute_multi_turn_func_call,
    is_empty_execute_response,
)
from bfcl_eval.model_handler.utils import (
    default_decode_ast_prompting,
    default_decode_execute_prompting,
    system_prompt_pre_processing_chat_model,
)
from bfcl_eval.utils import load_dataset_entry, load_ground_truth_entry

CATEGORY = "multi_turn_base"
NO_CALL = "__NO_CALL__"
RESULTS = Path(__file__).resolve().parent.parent / "results"

_cleanup_lock = threading.Lock()


# ---------------------------------------------------------------- decode ----

def decode_execute_step(text: str):
    """BFCL's decode for execution; None if undecodable or empty (=turn end)."""
    try:
        d = default_decode_execute_prompting(text, has_tool_call_tag=False)
        if is_empty_execute_response(d):
            return None
        return d
    except Exception:
        return None


def step_canon(text: str) -> str:
    """Canonical form of a step output for agreement comparison.

    Canonicalized on the AST decode (kwarg order / spacing insensitive).
    Undecodable or empty output canonicalizes to NO_CALL: in multi-turn, "no
    call" is the model's end-of-turn action, so two samples that both stop
    talking agree with each other.
    """
    try:
        d = default_decode_ast_prompting(text)
    except Exception:
        return NO_CALL
    if not d:
        return NO_CALL
    return canonicalize(d)


def _is_exec_error(result: str) -> bool:
    if result.startswith("Error during execution:"):
        return True
    try:
        j = json.loads(result)
        return isinstance(j, dict) and "error" in j
    except (json.JSONDecodeError, TypeError):
        return "'error'" in result[:40] or '"error"' in result[:40]


def _cleanup_instances(tag: str):
    """Drop cached API instances created under this tag (multi_turn_utils
    caches them in its module globals keyed by model_name)."""
    with _cleanup_lock:
        for k in [k for k in multi_turn_utils.__dict__ if tag in k]:
            multi_turn_utils.__dict__.pop(k, None)


# --------------------------------------------------------------- episode ----

def run_episode(client: ChatClient, entry: dict, tag: str, k_samples: int = 3,
                sample_temp: float = 0.8, step_override=None,
                collect_signals: bool = True) -> dict:
    """Run one multi_turn_base episode, mirroring BFCL's
    inference_multi_turn_prompting protocol.

    step_override: optional callable flat_step_idx -> str|None. If it returns
    a string, that text is used as the model output for the step (no API
    call); if None, the model is queried live. Used for deterministic replay.
    """
    entry = deepcopy(entry)
    eid = entry["id"]
    exec_name = re.sub(r"[-./:]", "_", f"mt_{tag}")
    questions = deepcopy(entry["question"])
    questions[0] = system_prompt_pre_processing_chat_model(
        questions[0], entry["function"], eid
    )

    messages: list[dict] = []
    all_model_response: list[list[str]] = []
    steps: list[dict] = []
    usage = {"in": 0, "out": 0, "cached_in": 0, "n_requests": 0}
    force_quit = False
    flat_idx = 0

    try:
        for turn_idx, turn_msgs in enumerate(questions):
            messages.extend(deepcopy(turn_msgs))
            turn_responses: list[str] = []
            count = 0
            while True:
                override_text = step_override(flat_idx) if step_override else None
                rec = {"turn": turn_idx, "step": count, "flat_idx": flat_idx}

                if override_text is not None:
                    text = override_text
                    rec["overridden"] = True
                else:
                    resp = client.chat(messages, temperature=0.0,
                                       logprobs=collect_signals,
                                       max_tokens=2048)
                    _add_usage(usage, resp)
                    choice = resp["choices"][0]
                    text = choice["message"]["content"] or ""
                    if collect_signals:
                        lp = logprob_stats(choice)
                        rec["mean_logprob"] = lp.get("mean_logprob")
                        rec["min_logprob"] = lp.get("min_logprob")
                        rec["n_tokens"] = lp.get("n_tokens")

                        sresp = client.chat(messages, temperature=sample_temp,
                                            n=k_samples, max_tokens=2048)
                        _add_usage(usage, sresp)
                        sample_texts = [c["message"]["content"] or ""
                                        for c in sresp["choices"]]
                        pcanon = step_canon(text)
                        scanons = [step_canon(t) for t in sample_texts]
                        rec["agreement"] = (
                            sum(c == pcanon for c in scanons) / len(scanons)
                            if scanons else None
                        )
                        # majority vote over primary + samples; ties -> primary
                        counts = Counter([pcanon] + scanons)
                        maj_canon, maj_n = max(
                            counts.items(),
                            key=lambda kv: (kv[1], kv[0] == pcanon),
                        )
                        rec["majority_frac"] = maj_n / (len(scanons) + 1)
                        rec["majority_differs"] = maj_canon != pcanon
                        if maj_canon == pcanon:
                            maj_text = text
                        else:
                            maj_text = next(t for t, c in zip(sample_texts, scanons)
                                            if c == maj_canon)
                        rec["majority_text"] = maj_text
                        rec["sample_texts"] = sample_texts

                rec["primary_text"] = text
                messages.append({"role": "assistant", "content": text})
                turn_responses.append(text)

                decoded = decode_execute_step(text)
                if decoded is None:
                    rec["ended_turn"] = True
                    rec["n_calls"] = 0
                    steps.append(rec)
                    flat_idx += 1
                    break

                execution_results, _ = execute_multi_turn_func_call(
                    decoded, entry["initial_config"], entry["involved_classes"],
                    exec_name, eid, long_context=False, is_evaL_run=False,
                )
                rec["decoded_calls"] = decoded
                rec["n_calls"] = len(decoded)
                rec["n_exec_errors"] = sum(
                    _is_exec_error(r) for r in execution_results)
                rec["ended_turn"] = False
                steps.append(rec)
                flat_idx += 1

                # BFCL's tool-result formatting for prompting mode
                tool_results = [
                    {"role": "tool", "name": d, "content": r}
                    for d, r in zip(decoded, execution_results)
                ]
                messages.append({"role": "user", "content": repr(tool_results)})

                count += 1
                if count > MAXIMUM_STEP_LIMIT:
                    force_quit = True
                    break

            all_model_response.append(turn_responses)
            if force_quit:
                break
    finally:
        _cleanup_instances(exec_name)

    return {"model_result": all_model_response, "steps": steps,
            "force_quit": force_quit, "usage": usage}


def _add_usage(usage: dict, resp: dict):
    u = resp.get("usage") or {}
    usage["in"] += u.get("prompt_tokens", 0)
    usage["out"] += u.get("completion_tokens", 0)
    usage["cached_in"] += ((u.get("prompt_tokens_details") or {})
                           .get("cached_tokens", 0))
    usage["n_requests"] += 1


# --------------------------------------------------------------- scoring ----

def score_episode(entry: dict, gt_turns: list, model_result: list,
                  force_quit: bool, tag: str) -> dict:
    """Score with the official multi_turn_checker, replicating eval_runner's
    _evaluate_single_multi_turn_entry decode + force-quit handling."""
    if force_quit or len(model_result) != len(gt_turns):
        return {"valid": False, "error_type": "multi_turn:force_terminated"}

    decoded_all: list[list[list[str]]] = []
    for turn in model_result:
        turn_decoded = []
        for text in turn:
            d = decode_execute_step(text)
            if d is not None:
                turn_decoded.append(d)
        decoded_all.append(turn_decoded)

    slim_entry = {"id": entry["id"],
                  "initial_config": deepcopy(entry["initial_config"]),
                  "involved_classes": entry["involved_classes"]}
    chk_name = re.sub(r"[-./:]", "_", f"chk_{tag}")
    try:
        res = multi_turn_checker(decoded_all, gt_turns, slim_entry,
                                 CATEGORY, chk_name)
        out = {"valid": bool(res["valid"]),
               "error_type": res.get("error_type", "")}
    except Exception as e:
        out = {"valid": False,
               "error_type": f"checker_exception:{type(e).__name__}"}
    finally:
        _cleanup_instances(chk_name)
    return out


# ---------------------------------------------------------------- replay ----

def replay_with_substitution(client: ChatClient, entry: dict,
                             recorded_steps: list[dict], sub_flat_idx: int,
                             sub_text: str, tag: str) -> dict:
    """Replay an episode: steps before sub_flat_idx reuse the recorded primary
    texts (zero API calls; mock APIs are deterministic so the context is
    reproduced exactly), the flagged step is substituted with sub_text, and
    all later steps are generated live at T=0."""
    def override(flat_idx):
        if flat_idx < sub_flat_idx:
            return recorded_steps[flat_idx]["primary_text"]
        if flat_idx == sub_flat_idx:
            return sub_text
        return None

    return run_episode(client, entry, tag, step_override=override,
                       collect_signals=False)


# ------------------------------------------------------------------ main ----

def make_client(model: str = "gpt-4.1-mini") -> ChatClient:
    return ChatClient(
        base_url="https://api.openai.com/v1",
        api_key=os.environ["OPENAI_API_KEY"],
        model=model,
        supports_logprobs=True,
    )


def load_episodes(n: int):
    entries = load_dataset_entry(CATEGORY)[:n]
    gts = {g["id"]: g["ground_truth"] for g in load_ground_truth_entry(CATEGORY)}
    return [(e, gts[e["id"]]) for e in entries]


def main():
    n_episodes = int(sys.argv[1]) if len(sys.argv) > 1 else 100
    n_threads = int(sys.argv[2]) if len(sys.argv) > 2 else 6
    model = "gpt-4.1-mini"
    out_path = RESULTS / f"multiturn_{model}.jsonl"

    done = set()
    if out_path.exists():
        for line in out_path.read_text().splitlines():
            try:
                done.add(json.loads(line)["id"])
            except (json.JSONDecodeError, KeyError):
                pass

    episodes = [(e, gt) for e, gt in load_episodes(n_episodes)
                if e["id"] not in done]
    print(f"{len(episodes)} episodes to run ({len(done)} already done)")
    client = make_client(model)
    write_lock = threading.Lock()

    def run_one(entry, gt):
        tag = f"{entry['id']}_{uuid.uuid4().hex[:8]}"
        ep = run_episode(client, entry, tag)
        sc = score_episode(entry, gt, ep["model_result"], ep["force_quit"], tag)
        rec = {
            "id": entry["id"], "model": model,
            "valid": sc["valid"], "error_type": sc["error_type"],
            "force_quit": ep["force_quit"],
            "n_turns_gt": len(gt), "n_turns_run": len(ep["model_result"]),
            "n_steps": len(ep["steps"]),
            "usage": ep["usage"],
            "steps": ep["steps"],
        }
        return rec

    with out_path.open("a") as f, ThreadPoolExecutor(n_threads) as pool:
        futs = {pool.submit(run_one, e, gt): e["id"] for e, gt in episodes}
        n_ok = 0
        for fut in as_completed(futs):
            eid = futs[fut]
            try:
                rec = fut.result()
            except Exception as exc:
                print(f"  ! {eid}: {type(exc).__name__}: {exc}")
                continue
            with write_lock:
                f.write(json.dumps(rec) + "\n")
                f.flush()
            n_ok += 1
            print(f"[{n_ok}/{len(episodes)}] {eid} "
                  f"valid={rec['valid']} steps={rec['n_steps']} "
                  f"tok_in={rec['usage']['in']}")

    print("done ->", out_path)


if __name__ == "__main__":
    main()
