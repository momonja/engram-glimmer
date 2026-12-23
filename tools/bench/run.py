#!/usr/bin/env python3
"""Ask every question of the benchmark to a llama-server and record the answers.

One JSON line per question in --out; questions already there are skipped, so a run can be resumed.
The server is expected to run with --reasoning-budget N; a reply whose thinking is at least
--budget tokens long is counted as cut off by the budget.
"""

import argparse
import json
import os
import threading
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor


def post(base: str, path: str, body: dict, timeout: float = 43200) -> dict:
    req = urllib.request.Request(base + path, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.load(resp)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--base-url", default="http://127.0.0.1:8090")
    ap.add_argument("--questions", default="data/bench/questions.jsonl")
    ap.add_argument("--out", required=True)
    ap.add_argument("--config", required=True, help="label stored with every answer")
    ap.add_argument("--parallel", type=int, default=32)
    ap.add_argument("--budget", type=int, default=2048, help="thinking budget the server runs with")
    ap.add_argument("--max-tokens", type=int, default=4096, help="thinking and answer together")
    ap.add_argument("--limit", type=int, default=0, help="only the first N questions of every dataset (pilot)")
    args = ap.parse_args()

    questions = [json.loads(line) for line in open(args.questions, encoding="utf-8")]
    if args.limit:
        seen: dict[str, int] = {}
        kept = []
        for q in questions:
            seen[q["dataset"]] = seen.get(q["dataset"], 0) + 1
            if seen[q["dataset"]] <= args.limit:
                kept.append(q)
        questions = kept
    done = set()
    if os.path.exists(args.out):
        done = {json.loads(line)["id"] for line in open(args.out, encoding="utf-8")}
    todo = [q for q in questions if q["id"] not in done]
    lock = threading.Lock()
    t_start = time.time()

    def one(q: dict) -> None:
        body = {"messages": q["messages"], "temperature": 0, "max_tokens": args.max_tokens, "cache_prompt": False}
        t0 = time.time()
        for attempt in range(3):
            try:
                resp = post(args.base_url, "/v1/chat/completions", body)
                break
            except Exception as err:  # noqa: BLE001 - retried, then recorded
                if attempt == 2:
                    resp = {"error": repr(err)}
                time.sleep(5)
        wall = time.time() - t0
        record = {"id": q["id"], "dataset": q["dataset"], "config": args.config, "wall_s": round(wall, 2),
                  "finished_at_s": round(time.time() - t_start, 1)}
        if "error" in resp:
            record["error"] = resp["error"]
        else:
            message = resp["choices"][0]["message"]
            reasoning = message.get("reasoning_content") or ""
            n_reasoning = len(post(args.base_url, "/tokenize", {"content": reasoning})["tokens"]) if reasoning else 0
            record.update({
                "content": message.get("content") or "", "reasoning": reasoning,
                "finish_reason": resp["choices"][0].get("finish_reason"),
                "completion_tokens": resp["usage"]["completion_tokens"], "prompt_tokens": resp["usage"]["prompt_tokens"],
                "reasoning_tokens": n_reasoning, "budget_hit": n_reasoning >= args.budget,
                "prompt_ms": resp.get("timings", {}).get("prompt_ms"), "predicted_ms": resp.get("timings", {}).get("predicted_ms"),
            })
        with lock:
            with open(args.out, "a", encoding="utf-8") as f:
                f.write(json.dumps(record, ensure_ascii=False) + "\n")

    with ThreadPoolExecutor(args.parallel) as pool:
        list(pool.map(one, todo))
    print(f"{args.config}: {len(todo)} questions in {time.time() - t_start:.0f} s ({len(done)} were already done)")


if __name__ == "__main__":
    main()
