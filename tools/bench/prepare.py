#!/usr/bin/env python3
"""Build the question file of the benchmark: 32 questions from each of four datasets.

  HLE-Gold         gold split of HLE-Verified (lmms-lab/HLE-Verified, CC BY 4.0), text only
  GPQA-Diamond     gpqa_diamond.csv of the official release (CC BY 4.0)
  MMLU-ProX-JA     Japanese test split of li-lab/MMLU-ProX (MIT)
  AA-Omniscience   public set (ArtificialAnalysis/AA-Omniscience-Public, Apache-2.0)

The raw files are expected in --raw (see docs/benchmark.md for where they come from). The questions
are drawn with a fixed seed. The output stays out of git: the dataset authors ask that the
questions are not republished.
"""

import argparse
import csv
import json
import os
import random
import re

LETTERS = "ABCDEFGHIJ"

MC_EN = ('Answer the following multiple-choice question. Think it through, then end your reply with a line of the '
         'form "Answer: X", where X is the letter of your choice.\n\n{question}')
OPEN_EN = ('Answer the following question. Think it through, then end your reply with a line of the form '
           '"Answer: <your final answer>".\n\n{question}')
MC_JA = "次の多肢選択問題に答えてください。よく考えたうえで、回答の最後の行を「答え: X」（X は選んだ選択肢の記号）の形式にしてください。\n\n{question}"


def options_block(options: list[str], sep: str = ") ") -> str:
    return "\n".join(f"{LETTERS[i]}{sep}{text}" for i, text in enumerate(options))


def hle(raw: str, rng: random.Random, n: int) -> list[dict]:
    rows = [json.loads(line) for line in open(os.path.join(raw, "hle_verified_gold.jsonl"), encoding="utf-8")]
    rows = [r for r in rows if not r.get("has_image")]
    out = []
    for r in rng.sample(rows, n):
        mc = r["answer_type"] == "multipleChoice"
        out.append({
            "id": f"hle-{r['id']}", "dataset": "HLE-Gold", "kind": "mc" if mc else "open", "judge": "hle",
            "messages": [{"role": "user", "content": (MC_EN if mc else OPEN_EN).format(question=r["question"])}],
            "question": r["question"], "answer": r["answer"].strip(), "meta": {"category": r["category"]},
        })
    return out


def gpqa(raw: str, rng: random.Random, n: int) -> list[dict]:
    csv.field_size_limit(10**9)
    rows = list(csv.DictReader(open(os.path.join(raw, "gpqa", "dataset", "gpqa_diamond.csv"), encoding="utf-8")))
    out = []
    for i in sorted(rng.sample(range(len(rows)), n)):
        r = rows[i]
        options = [r["Correct Answer"], r["Incorrect Answer 1"], r["Incorrect Answer 2"], r["Incorrect Answer 3"]]
        options = [o.strip() for o in options]
        order = list(range(4))
        rng.shuffle(order)
        question = r["Question"].strip() + "\n\n" + options_block([options[k] for k in order])
        out.append({
            "id": f"gpqa-{i}", "dataset": "GPQA-Diamond", "kind": "mc",
            "messages": [{"role": "user", "content": MC_EN.format(question=question)}],
            "question": question, "answer": LETTERS[order.index(0)], "meta": {"domain": r["High-level domain"]},
        })
    return out


def mmlu_prox_ja(raw: str, rng: random.Random, n: int) -> list[dict]:
    import pyarrow.parquet as pq

    rows = pq.read_table(os.path.join(raw, "mmlu_prox_ja_test.parquet")).to_pylist()
    out = []
    for r in rng.sample(rows, n):
        options = [r[f"option_{k}"] for k in range(10)]
        while options and options[-1] in ("None", "N/A", "", None):
            options.pop()
        assert LETTERS.index(r["answer"]) < len(options)
        question = r["question"].strip() + "\n\n" + options_block(options, ". ")
        out.append({
            "id": f"mmluprox-ja-{r['question_id']}", "dataset": "MMLU-ProX-JA", "kind": "mc",
            "messages": [{"role": "user", "content": MC_JA.format(question=question)}],
            "question": question, "answer": r["answer"], "meta": {"category": r["category"]},
        })
    return out


def omniscience(raw: str, rng: random.Random, n: int) -> list[dict]:
    # the answer prompt of the benchmark, taken from the dataset card
    card = open(os.path.join(raw, "aa_omniscience_README.md"), encoding="utf-8").read()
    prompt = re.search(r'OMNISCIENCE_ANSWER_PROMPT = """\n(.*?)\n"""', card, re.S).group(1).strip()
    rows = list(csv.DictReader(open(os.path.join(raw, "aa_omniscience_public.csv"), encoding="utf-8")))
    out = []
    for r in rng.sample(rows, n):
        out.append({
            "id": f"omniscience-{r['question_id']}", "dataset": "AA-Omniscience", "kind": "open", "judge": "omniscience",
            "messages": [{"role": "system", "content": prompt.format(domain=r["domain"], subtopic=r["subtopic"])},
                         {"role": "user", "content": r["question"]}],
            "question": r["question"], "answer": r["answer"].strip(), "meta": {"domain": r["domain"]},
        })
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--raw", default="data/bench/raw")
    ap.add_argument("--out", default="data/bench/questions.jsonl")
    ap.add_argument("--per-dataset", type=int, default=32)
    ap.add_argument("--seed", type=int, default=20261222)
    args = ap.parse_args()

    questions = []
    for k, build in enumerate((hle, gpqa, mmlu_prox_ja, omniscience)):
        questions += build(args.raw, random.Random(args.seed + k), args.per_dataset)
    with open(args.out, "w", encoding="utf-8") as f:
        for q in questions:
            f.write(json.dumps(q, ensure_ascii=False) + "\n")
    for name in dict.fromkeys(q["dataset"] for q in questions):
        part = [q for q in questions if q["dataset"] == name]
        kinds = {k: sum(q["kind"] == k for q in part) for k in ("mc", "open")}
        longest = max(len(m["content"]) for q in part for m in q["messages"])
        print(f"{name}: {len(part)} questions, {kinds}, longest prompt {longest} chars")


if __name__ == "__main__":
    main()
