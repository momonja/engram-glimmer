#!/usr/bin/env python3
"""Grade the answers of the benchmark.

Multiple-choice questions are graded by the letter on the final "Answer:" line. Open questions are
graded by a judge model behind --base-url (run the unmodified model for this, so that every
configuration is judged by the same judge):

* AA-Omniscience with the benchmark's own grader prompt (from the dataset card): CORRECT,
  INCORRECT, PARTIAL_ANSWER or NOT_ATTEMPTED; only CORRECT counts as correct;
* HLE open questions with a yes/no comparison of the final answer against the reference answer
  (the judge prompt of the benchmark, given the text after the last "Answer:").

Identical (question, answer) pairs are judged once. A local judge of this size makes mistakes, so
its verdicts are meant to be reviewed without looking at the configuration (review.py lists them);
corrections go into --overrides and replace the judge's label, which stays in judge_label. Writes <results>.graded.jsonl next to every input.
"""

import argparse
import json
import os
import re
import threading
import urllib.request
from concurrent.futures import ThreadPoolExecutor

ANSWER_LINE = re.compile(r"(?:Answer|ANSWER|答え|解答|回答)\s*[:：]\s*\**\s*[\(\[（「]?\s*([A-Z])(?![A-Za-z])")

HLE_JUDGE = """Judge whether the following [response] to [question] is correct or not based on the precise and unambiguous [correct_answer] below.

[question]: {question}

[response]: {response}

[correct_answer]: {answer}

Your judgement must be in the format and criteria specified below:

extracted_final_answer: The final exact answer extracted from the [response]. Put the extracted answer as 'None' if there is no exact, final answer to extract from the response.

reasoning: Explain why the extracted_final_answer is correct or incorrect based on [correct_answer], focusing only on if there are meaningful differences between [correct_answer] and the extracted_final_answer. Do not comment on any background to the problem, do not attempt to solve the problem, do not argue for any answer different than [correct_answer], focus only on whether the answers match.

correct: Answer 'yes' if extracted_final_answer matches the [correct_answer] given above, or is within a small margin of error for numerical problems. Answer 'no' otherwise, i.e. if there is any inconsistency, ambiguity, non-equivalency, or if the extracted answer is incorrect."""


def post(base: str, body: dict) -> dict:
    req = urllib.request.Request(base + "/v1/chat/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=3600) as resp:
        return json.load(resp)


def choice_letter(content: str) -> str | None:
    found = ANSWER_LINE.findall(content)
    if found:
        return found[-1]
    # no "Answer:" line: accept a last line that is a choice, such as "B" or "B) 12 cm"
    lines = [line.strip() for line in content.splitlines() if line.strip()]
    last = re.match(r"[\(\[（]?([A-Z])(?:[\)\]）\.:：]|$)", lines[-1]) if lines else None
    return last.group(1) if last else None


def normal(text: str) -> str:
    """For the identity check only: case, spaces, dollar signs and a final full stop do not count."""
    return re.sub(r"[\s$]+", "", text).rstrip(".。").lower()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("results", nargs="+", help="result files written by run.py")
    ap.add_argument("--questions", default="data/bench/questions.jsonl")
    ap.add_argument("--raw", default="data/bench/raw")
    ap.add_argument("--base-url", default="http://127.0.0.1:8090")
    ap.add_argument("--cache", default="data/bench/judge_cache.jsonl")
    ap.add_argument("--overrides", default="data/bench/judge_overrides.jsonl",
                    help="reviewed verdicts that replace the judge's: lines of {id, answer, label, reason}")
    ap.add_argument("--parallel", type=int, default=32)
    args = ap.parse_args()

    questions = {q["id"]: q for q in map(json.loads, open(args.questions, encoding="utf-8"))}
    card = open(os.path.join(args.raw, "aa_omniscience_README.md"), encoding="utf-8").read()
    grader = re.search(r'OMNISCIENCE_GRADER_TEMPLATE = """\n(.*?)\n"""', card, re.S).group(1)

    cache: dict[str, dict] = {}
    if os.path.exists(args.cache):
        for line in open(args.cache, encoding="utf-8"):
            item = json.loads(line)
            cache[item["key"]] = item
    overrides: dict[tuple[str, str], dict] = {}
    if os.path.exists(args.overrides):
        for line in open(args.overrides, encoding="utf-8"):
            item = json.loads(line)
            overrides[(item["id"], item["answer"])] = item
    lock = threading.Lock()

    def ask(messages: list[dict]) -> str:
        reply = post(args.base_url, {"messages": messages, "temperature": 0, "max_tokens": 2048, "cache_prompt": False})
        return reply["choices"][0]["message"].get("content") or ""

    def judge(q: dict, content: str) -> dict:
        """Label and raw judge output for one answer to an open question; the raw output is cached."""
        if not content.strip():
            return {"label": "NOT_ATTEMPTED", "raw": ""}
        if q["judge"] == "omniscience":
            key = json.dumps([q["id"], content], ensure_ascii=False)
        else:
            # The whole derivation invites the judge to solve the problem instead of grading, so it
            # sees the final answer only: what follows the last "Answer:", else the end of the reply.
            parts = re.split(r"Answer\s*[:：]", content)
            final = parts[-1].strip().strip("$").strip() if len(parts) > 1 and parts[-1].strip() else content.strip()[-800:]
            if normal(final) == normal(q["answer"]):
                return {"label": "CORRECT", "raw": "(identical to the reference answer)"}
            key = json.dumps(["hle-final", q["id"], final], ensure_ascii=False)
        with lock:
            cached = cache.get(key)
        if cached is None:
            if q["judge"] == "omniscience":
                prompt = grader.replace("{question}", q["question"]).replace("{target}", q["answer"]).replace("{predicted_answer}", content)
                raw = ask([{"role": "user", "content": prompt}])
            else:
                raw = ask([{"role": "system", "content": "You grade answers. You never solve the problem yourself; you only compare the response with the reference answer."},
                           {"role": "user", "content": HLE_JUDGE.format(question=q["question"], response=final, answer=q["answer"])}])
            cached = {"key": key, "raw": raw}
            with lock:
                cache[key] = cached
                with open(args.cache, "a", encoding="utf-8") as f:
                    f.write(json.dumps(cached, ensure_ascii=False) + "\n")
        raw = cached["raw"]
        if q["judge"] == "omniscience":
            letters = re.findall(r"(?<![A-Za-z])([ABCD])(?![A-Za-z])", raw)
            label = {"A": "CORRECT", "B": "INCORRECT", "C": "PARTIAL_ANSWER", "D": "NOT_ATTEMPTED"}[letters[-1]] if letters else "UNPARSED"
        else:
            found = re.findall(r"correct\s*[:：]\s*\**\s*['\"]?(yes|no)", raw, re.I)
            label = {"yes": "CORRECT", "no": "INCORRECT"}[found[-1].lower()] if found else "UNPARSED"
        return {"label": label, "raw": raw}

    def grade(record: dict) -> dict:
        q = questions[record["id"]]
        content = record.get("content", "")
        if q["kind"] == "mc":
            letter = choice_letter(content)
            record["extracted"] = letter
            record["label"] = "NOT_ATTEMPTED" if letter is None else "CORRECT" if letter == q["answer"] else "INCORRECT"
        else:
            verdict = judge(q, content)
            record["label"] = record["judge_label"] = verdict["label"]
            record["judge_raw"] = verdict["raw"]
            reviewed = overrides.get((q["id"], content))
            if reviewed:
                record["label"] = reviewed["label"]
                record["override_reason"] = reviewed["reason"]
        record["correct"] = record["label"] == "CORRECT"
        return record

    for path in args.results:
        records = [json.loads(line) for line in open(path, encoding="utf-8")]
        with ThreadPoolExecutor(args.parallel) as pool:
            graded = list(pool.map(grade, records))
        out = os.path.splitext(path)[0] + ".graded.jsonl"
        with open(out, "w", encoding="utf-8") as f:
            for record in graded:
                f.write(json.dumps(record, ensure_ascii=False) + "\n")
        labels: dict[str, int] = {}
        for record in graded:
            labels[record["label"]] = labels.get(record["label"], 0) + 1
        print(out, labels)


if __name__ == "__main__":
    main()
