#!/usr/bin/env python3
"""List the judged answers to open questions for review, without the configuration they come from.

Every distinct (question, answer) pair appears once, in question order, with the reference answer
and the judge's label. --labels restricts the list (default: everything the judge did not call
INCORRECT, which is where a lenient judge does damage)."""

import argparse
import json
import os


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("graded", nargs="+")
    ap.add_argument("--questions", default="data/bench/questions.jsonl")
    ap.add_argument("--labels", nargs="*", default=["CORRECT", "PARTIAL_ANSWER", "UNPARSED", "NOT_ATTEMPTED"])
    ap.add_argument("--dataset")
    ap.add_argument("--tail", type=int, default=300, help="characters of the answer to show")
    args = ap.parse_args()
    questions = {q["id"]: q for q in map(json.loads, open(args.questions, encoding="utf-8"))}
    seen: dict[tuple[str, str], dict] = {}
    for path in args.graded:
        for r in map(json.loads, open(path, encoding="utf-8")):
            if questions[r["id"]]["kind"] == "open":
                seen.setdefault((r["id"], r.get("content", "")), r)
    for i, q in questions.items():
        if args.dataset and q["dataset"] != args.dataset:
            continue
        for (qid, content), r in seen.items():
            if qid == i and r.get("judge_label", r["label"]) in args.labels:
                print(f'{i} [{r.get("judge_label", r["label"])}{" -> " + r["label"] if r.get("override_reason") else ""}] reference: {q["answer"]!r}')
                print(f"    answer: {content[-args.tail:]!r}")


if __name__ == "__main__":
    main()
