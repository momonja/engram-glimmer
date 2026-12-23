#!/usr/bin/env python3
"""Keep the idle slots of llama-server busy while the last questions of a run are generated.

With one KV stream per slot, llama.cpp puts only slots with consecutive numbers into one
computation. Once the queue is empty and slots fall idle, the remaining questions sit in
scattered slots and are computed one token at a time, so each of them slows from about
5 tokens/s to under 1. Throwaway generations in the idle slots make the batch contiguous again.
Their output is discarded; they are cancelled when the run has written all its results.

  tools/bench/fill_idle.py --results data/bench/results/base.jsonl
"""
from __future__ import annotations

import argparse
import json
import threading
import time
import urllib.request

PROMPT = "Count upward from 1, one number per line.\n1\n2\n3\n"


def count_lines(path: str) -> int:
    try:
        with open(path, "rb") as f:
            return sum(1 for _ in f)
    except FileNotFoundError:
        return 0


def filler(base: str, n_predict: int, stop: threading.Event) -> None:
    body = {"prompt": PROMPT, "n_predict": n_predict, "stream": True, "ignore_eos": True,
            "temperature": 0.0, "cache_prompt": False}
    while not stop.is_set():
        try:
            req = urllib.request.Request(base + "/completion", data=json.dumps(body).encode(),
                                         headers={"Content-Type": "application/json"})
            with urllib.request.urlopen(req, timeout=600) as resp:
                for _ in resp:
                    if stop.is_set():
                        break          # closing the connection cancels the task on the server
        except Exception:
            time.sleep(5)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", required=True, help="the file run.py is writing")
    ap.add_argument("--questions", default="data/bench/questions.jsonl")
    ap.add_argument("--base", default="http://127.0.0.1:8090")
    ap.add_argument("--parallel", type=int, default=32)
    ap.add_argument("--n-predict", type=int, default=6000)
    ap.add_argument("--poll", type=float, default=10.0)
    args = ap.parse_args()

    total = count_lines(args.questions)
    stop = threading.Event()
    threads: list[threading.Thread] = []
    previous = 0
    while True:
        done = count_lines(args.results)
        if done >= total:
            break
        # One poll behind, so a slot that has just finished can take its next question first.
        target = max(0, min(args.parallel - 1, previous - (total - args.parallel)))
        while len(threads) < target:
            t = threading.Thread(target=filler, args=(args.base, args.n_predict, stop), daemon=True)
            t.start()
            threads.append(t)
            print(f"{time.strftime('%T')} {done}/{total} done, {len(threads)} idle slots filled", flush=True)
        previous = done
        time.sleep(args.poll)
    stop.set()
    time.sleep(2)
    print(f"{time.strftime('%T')} run finished, fillers stopped", flush=True)


if __name__ == "__main__":
    main()
