#!/usr/bin/env bash
# Start llama-server for one configuration of the benchmark and wait until it answers.
#   tools/bench/server.sh <base|graft|prefill|shuffled|judge> [port]
# Environment: LLAMA_BIN (build/bin of the patched llama.cpp), GLIMMER_GGUF, ADAPTER_GGUF,
# ENGRAM_TABLE, DONOR_VOCAB, NP (parallel slots, 32), BUDGET (thinking budget, 2048),
# CTX_PER_SLOT (context of one slot, 8192), SCRAMBLE_SEED.
set -euo pipefail
config=$1
port=${2:-8090}
LLAMA_BIN=${LLAMA_BIN:-$HOME/develop/llama.cpp/build/bin}
GLIMMER_GGUF=${GLIMMER_GGUF:-$HOME/.lmstudio/models/Kujirachan/Muse-Glimmer-1.5-30B-CHiPS-Abliterated-GGUF/Muse-Glimmer-1.5-30B-CHiPS-Abliterated-Q8_0.gguf}
ADAPTER_GGUF=${ADAPTER_GGUF:-out/adapter_D.gguf}
ENGRAM_TABLE=${ENGRAM_TABLE:-$HOME/models/DeepSeek-V4.1-Flash-1214-GGUF/engram/DeepSeek-V4.1-Flash-1214-engram-IQ4_NL.gguf_file}
DONOR_VOCAB=${DONOR_VOCAB:-$HOME/models/DeepSeek-V4.1-Flash-1214-GGUF/vocab-only/DeepSeek-V4.1-Flash-1214-vocab.gguf}
NP=${NP:-32}
BUDGET=${BUDGET:-2048}
CTX_PER_SLOT=${CTX_PER_SLOT:-8192}
logs=data/bench/logs
mkdir -p "$logs"

args=(-m "$GLIMMER_GGUF" -ngl 999 -c $((NP * CTX_PER_SLOT)) -np "$NP" --reasoning-budget "$BUDGET"
      --host 127.0.0.1 --port "$port" --no-webui --cache-ram 0)
env=()
case $config in
  base|base2|judge) ;;
  graft|prefill|shuffled)
    args+=(--shard "$ADAPTER_GGUF")
    env+=(LLAMA_ENGRAM_TABLE="$ENGRAM_TABLE" LLAMA_ENGRAM_DONOR="$DONOR_VOCAB" LLAMA_ENGRAM_THREADS=64 LLAMA_ENGRAM_CACHE_MB=256)
    [ "$config" = prefill ] && env+=(LLAMA_ENGRAM_PREFILL_ONLY=1)
    [ "$config" = shuffled ] && env+=(LLAMA_ENGRAM_SCRAMBLE="${SCRAMBLE_SEED:-20261222}")
    ;;
  *) echo "unknown configuration $config" >&2; exit 2 ;;
esac

setsid nohup env "${env[@]}" "$LLAMA_BIN/llama-server" "${args[@]}" > "$logs/server_$config.log" 2>&1 < /dev/null &
echo $! > "$logs/server.pid"
for _ in $(seq 600); do
  if curl -sf "http://127.0.0.1:$port/health" > /dev/null; then echo "server ($config) ready, pid $(cat "$logs/server.pid")"; exit 0; fi
  kill -0 "$(cat "$logs/server.pid")" 2>/dev/null || { echo "server died, see $logs/server_$config.log" >&2; exit 1; }
  sleep 1
done
echo "server did not come up" >&2; exit 1
