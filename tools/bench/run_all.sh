#!/usr/bin/env bash
# The whole benchmark: every configuration against the same questions with the same server settings,
# then the open questions are judged by the unmodified model.
#   tools/bench/run_all.sh [configuration ...]      (default: base graft prefill shuffled)
# Environment: RESULTS (output directory, data/bench/results) and what tools/bench/server.sh reads.
set -uo pipefail
configs=("$@")
[ ${#configs[@]} -eq 0 ] && configs=(base graft prefill shuffled)
py=${PYTHON:-.venv/bin/python}
out=${RESULTS:-data/bench/results}
logs=data/bench/logs
mkdir -p "$out" "$logs"

stop_server() {
  local pid; pid=$(cat "$logs/server.pid")
  kill "$pid" 2>/dev/null
  while kill -0 "$pid" 2>/dev/null; do sleep 1; done
}

for config in "${configs[@]}"; do
  echo "$(date +%T) $config: start"
  tools/bench/server.sh "$config" || exit 1
  "$py" tools/bench/run.py --config "$config" --out "$out/$config.jsonl" --parallel "${NP:-32}"
  stop_server
done

echo "$(date +%T) judge: start"
BUDGET=${JUDGE_BUDGET:-1024} tools/bench/server.sh judge || exit 1
files=()
for config in "${configs[@]}"; do files+=("$out/$config.jsonl"); done
"$py" tools/bench/judge.py "${files[@]}"
stop_server
echo "$(date +%T) done"
