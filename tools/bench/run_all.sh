#!/usr/bin/env bash
# The whole benchmark: every configuration against the same questions with the same server settings,
# then the open questions are judged by the unmodified model.
#   tools/bench/run_all.sh [configuration ...]      (default: base graft prefill shuffled)
# Environment: RESULTS (output directory, data/bench/results), BUDGET (thinking budget, 2048),
# MAX_TOKENS (thinking and answer together, BUDGET + 2048), FILL_IDLE (0 to leave idle slots idle at
# the end of a run, see tools/bench/fill_idle.py) and what tools/bench/server.sh reads.
set -uo pipefail
configs=("$@")
[ ${#configs[@]} -eq 0 ] && configs=(base graft prefill shuffled)
py=${PYTHON:-.venv/bin/python}
out=${RESULTS:-data/bench/results}
logs=data/bench/logs
budget=${BUDGET:-2048}
export BUDGET=$budget
mkdir -p "$out" "$logs"

stop_server() {
  local pid; pid=$(cat "$logs/server.pid")
  kill "$pid" 2>/dev/null
  while kill -0 "$pid" 2>/dev/null; do sleep 1; done
}

for config in "${configs[@]}"; do
  echo "$(date +%T) $config: start"
  tools/bench/server.sh "$config" || exit 1
  fill_pid=
  if [ "${FILL_IDLE:-1}" = 1 ]; then
    "$py" tools/bench/fill_idle.py --results "$out/$config.jsonl" --parallel "${NP:-32}" > "$logs/fill_$config.log" 2>&1 &
    fill_pid=$!
  fi
  "$py" tools/bench/run.py --config "$config" --out "$out/$config.jsonl" --parallel "${NP:-32}" \
      --budget "$budget" --max-tokens "${MAX_TOKENS:-$((budget + 2048))}"
  [ -n "$fill_pid" ] && kill "$fill_pid" 2>/dev/null
  stop_server
done

echo "$(date +%T) judge: start"
BUDGET=${JUDGE_BUDGET:-1024} tools/bench/server.sh judge || exit 1
files=()
for config in "${configs[@]}"; do files+=("$out/$config.jsonl"); done
"$py" tools/bench/judge.py "${files[@]}"
stop_server
echo "$(date +%T) done"
