#!/usr/bin/env python3
"""Summarise the graded answers: accuracy per dataset and overall, the derived figures, and the
paired tests between configurations. Prints Markdown and writes the same figures as JSON."""

import argparse
import json
import math
import os
import re

DATASETS = ["HLE-Gold", "GPQA-Diamond", "MMLU-ProX-JA", "AA-Omniscience"]

# Words that mark hesitation or a change of mind in the thinking text. This list is ours; the
# figures only mean something as a comparison between configurations counted with the same list.
HESITATION = [
    r"\bwait\b", r"\bhmm+\b", r"\bactually\b", r"\bnot sure\b", r"\bunsure\b", r"\buncertain\b", r"\bnot certain\b",
    r"\bmaybe\b", r"\bperhaps\b", r"\balternatively\b", r"\bon second thought\b", r"\breconsider\b", r"\bre-?examine\b",
    r"\bi might be wrong\b", r"\bconfus\w+\b", r"\bor is it\b", r"\bhold on\b", r"\blet me re-?think\b",
    "いや", "待って", "待てよ", "かもしれない", "わからない", "分からない", "おそらく", "たぶん", "多分", "迷", "自信がない", "あるいは", "考え直",
]
HESITATION_RE = re.compile("|".join(HESITATION), re.I)


def mcnemar(first: list[bool], second: list[bool]) -> dict:
    """Exact two-sided McNemar test of second against first on the same questions."""
    gained = sum(1 for a, b in zip(first, second) if not a and b)
    lost = sum(1 for a, b in zip(first, second) if a and not b)
    n = gained + lost
    p = 1.0 if n == 0 else min(1.0, 2 * sum(math.comb(n, k) for k in range(min(gained, lost) + 1)) / 2 ** n)
    return {"gained": gained, "lost": lost, "p": p}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--results", default="data/bench/results")
    ap.add_argument("--configs", nargs="+", default=["base", "graft", "prefill", "shuffled"])
    ap.add_argument("--questions", default="data/bench/questions.jsonl")
    ap.add_argument("--json", default="data/bench/results/summary.json")
    args = ap.parse_args()

    order = [json.loads(line)["id"] for line in open(args.questions, encoding="utf-8")]
    stats: dict[str, dict] = {}
    correct: dict[str, list[bool]] = {}
    for config in args.configs:
        records = {r["id"]: r for r in map(json.loads, open(os.path.join(args.results, f"{config}.graded.jsonl"), encoding="utf-8"))}
        assert set(records) == set(order), f"{config}: {len(records)} answers for {len(order)} questions"
        rows = [records[i] for i in order]
        errors = sum(1 for r in rows if "error" in r)
        correct[config] = [r["correct"] for r in rows]
        per = {}
        for d in DATASETS:
            sub = [r for r in rows if r["dataset"] == d]
            per[d] = {"n": len(sub), "correct": sum(r["correct"] for r in sub),
                      "labels": {label: sum(1 for r in sub if r["label"] == label) for label in sorted({r["label"] for r in sub})}}
        n_correct = sum(correct[config])
        reasoning_tokens = sum(r.get("reasoning_tokens", 0) for r in rows)
        hesitation = sum(len(HESITATION_RE.findall(r.get("reasoning", ""))) for r in rows)
        stats[config] = {
            "n": len(rows), "errors": errors, "correct": n_correct, "accuracy": n_correct / len(rows), "datasets": per,
            "completion_tokens_mean": sum(r.get("completion_tokens", 0) for r in rows) / len(rows),
            "reasoning_tokens_mean": reasoning_tokens / len(rows),
            "budget_hits": sum(bool(r.get("budget_hit")) for r in rows),
            "length_stops": sum(r.get("finish_reason") == "length" for r in rows),
            "no_answer": sum(r["label"] in ("NOT_ATTEMPTED", "UNPARSED") for r in rows),
            "hesitation": hesitation, "hesitation_per_1k_reasoning_tokens": 1000 * hesitation / max(1, reasoning_tokens),
            "server_s": sum((r.get("prompt_ms") or 0) + (r.get("predicted_ms") or 0) for r in rows) / 1000,
            "batch_wall_s": max(r["finished_at_s"] for r in rows),
        }
        s = stats[config]
        s["server_s_per_correct"] = s["server_s"] / max(1, n_correct)
        s["batch_wall_s_per_correct"] = s["batch_wall_s"] / max(1, n_correct)

    base = stats[args.configs[0]]
    for config in args.configs[1:]:
        s = stats[config]
        s["vs_base"] = {
            "relative_gain": (s["accuracy"] - base["accuracy"]) / base["accuracy"],
            "error_reduction": (s["accuracy"] - base["accuracy"]) / (1 - base["accuracy"]),
            "server_s_per_correct_change": s["server_s_per_correct"] / base["server_s_per_correct"] - 1,
            "batch_wall_s_per_correct_change": s["batch_wall_s_per_correct"] / base["batch_wall_s_per_correct"] - 1,
            "mcnemar": mcnemar(correct[args.configs[0]], correct[config]),
        }
    tests = {}
    for first, second in (("shuffled", "graft"), ("prefill", "graft"), ("base", "base2")):
        if first in correct and second in correct:
            tests[f"{second}_vs_{first}"] = mcnemar(correct[first], correct[second])
    if "graft" in stats and "prefill" in stats and stats["graft"]["accuracy"] != base["accuracy"]:
        tests["prefill_share_of_gain"] = (stats["prefill"]["accuracy"] - base["accuracy"]) / (stats["graft"]["accuracy"] - base["accuracy"])

    pct = lambda x: f"{100 * x:.2f}%"
    print("| | " + " | ".join(args.configs) + " |")
    print("|---|" + "---:|" * len(args.configs))
    for d in DATASETS:
        print(f"| {d} | " + " | ".join(f"{pct(stats[c]['datasets'][d]['correct'] / stats[c]['datasets'][d]['n'])} ({stats[c]['datasets'][d]['correct']}/{stats[c]['datasets'][d]['n']})" for c in args.configs) + " |")
    print("| overall | " + " | ".join(f"{pct(stats[c]['accuracy'])} ({stats[c]['correct']}/{stats[c]['n']})" for c in args.configs) + " |")
    rows = [
        ("relative gain vs base", lambda s: f"{100 * s['vs_base']['relative_gain']:+.2f}%" if "vs_base" in s else "-"),
        ("error reduction vs base", lambda s: f"{100 * s['vs_base']['error_reduction']:+.2f}%" if "vs_base" in s else "-"),
        ("McNemar vs base (gained/lost, p)", lambda s: f"{s['vs_base']['mcnemar']['gained']}/{s['vs_base']['mcnemar']['lost']}, p={s['vs_base']['mcnemar']['p']:.4f}" if "vs_base" in s else "-"),
        ("server s per correct answer", lambda s: f"{s['server_s_per_correct']:.1f}" + (f" ({100 * s['vs_base']['server_s_per_correct_change']:+.1f}%)" if "vs_base" in s else "")),
        ("batch wall s per correct answer", lambda s: f"{s['batch_wall_s_per_correct']:.1f}" + (f" ({100 * s['vs_base']['batch_wall_s_per_correct_change']:+.1f}%)" if "vs_base" in s else "")),
        ("mean generated tokens", lambda s: f"{s['completion_tokens_mean']:.0f}"),
        ("mean thinking tokens", lambda s: f"{s['reasoning_tokens_mean']:.0f}"),
        ("thinking cut off by the budget", lambda s: str(s["budget_hits"])),
        ("stopped at max_tokens", lambda s: str(s["length_stops"])),
        ("no answer extracted", lambda s: str(s["no_answer"])),
        ("hesitation words (total)", lambda s: str(s["hesitation"])),
        ("hesitation words per 1k thinking tokens", lambda s: f"{s['hesitation_per_1k_reasoning_tokens']:.2f}"),
        ("request errors", lambda s: str(s["errors"])),
    ]
    for name, fmt in rows:
        print(f"| {name} | " + " | ".join(fmt(stats[c]) for c in args.configs) + " |")
    print()
    for name, value in tests.items():
        print(name, json.dumps(value))
    with open(args.json, "w", encoding="utf-8") as f:
        json.dump({"configs": stats, "tests": tests}, f, indent=1, ensure_ascii=False)


if __name__ == "__main__":
    main()
