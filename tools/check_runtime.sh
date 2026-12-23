#!/usr/bin/env bash
# Run the llama.cpp branch with and without the graft and compare it with the reference.
#
#   tools/check_runtime.sh ADAPTER.pt ADAPTER.gguf [CORPUS=eval_wiki_ja] [TOKENS=4096]
#
# Needs: the token/hidden/engram files of the corpus under data/ (see docs/phase2.md) and
#   LLAMA_CPP   llama.cpp checkout with the engram-glimmer branch built in build/
#   RECIPIENT   Muse Glimmer GGUF
#   DONOR       donor vocab GGUF (tools/make_vocab_only_gguf.py)
#   TABLE       Engram table GGUF
#   DATA_DIR    optional: data directory with tokens/, hidden/ and engram/ (default: data)
set -euo pipefail

ADAPTER_PT=$1
ADAPTER_GGUF=$2
NAME=${3:-eval_wiki_ja}
N=${4:-4096}
: "${LLAMA_CPP:?}" "${RECIPIENT:?}" "${DONOR:?}" "${TABLE:?}"

HERE=$(cd "$(dirname "$0")/.." && pwd)
PY=$HERE/.venv/bin/python
DUMP=$LLAMA_CPP/build/bin/llama-engram-dump
TMP=$(mktemp -d)
trap 'rm -rf "$TMP"' EXIT
DATA_DIR=${DATA_DIR:-data}
TOKENS=$HERE/$DATA_DIR/tokens/$NAME.i32

run() { # label, then extra arguments; prints the tool's own timing line
    local label=$1; shift
    /usr/bin/time -f "$label: max RSS %M KiB, %e s wall" "$DUMP" -m "$RECIPIENT" --tokens "$TOKENS" --max-tokens "$N" "$@" 2>&1 |
        grep -E "^done|max RSS|engram graft:|failed|error" || true
}

echo "== unmodified model"
run base --out-check "$TMP/base.check"

echo "== graft, whole chunks per decode"
LLAMA_ENGRAM_TABLE=$TABLE LLAMA_ENGRAM_DONOR=$DONOR LLAMA_ENGRAM_TRACE=$TMP/batch.trace \
    run graft --shard "$ADAPTER_GGUF" --out-check "$TMP/batch.check"

echo "== graft, one token per decode"
LLAMA_ENGRAM_TABLE=$TABLE LLAMA_ENGRAM_DONOR=$DONOR LLAMA_ENGRAM_TRACE=$TMP/single.trace \
    run graft-single --shard "$ADAPTER_GGUF" --single --out-check "$TMP/single.check"

echo "== unmodified model, one token per decode"
run base-single --single --out-check "$TMP/base_single.check"

echo "== graft scaled to zero"
LLAMA_ENGRAM_TABLE=$TABLE LLAMA_ENGRAM_DONOR=$DONOR LLAMA_ENGRAM_SCALE=0 \
    run graft-zero --shard "$ADAPTER_GGUF" --out-check "$TMP/zero.check"

echo "== results"
cmp -s "$TMP/base.check" "$TMP/zero.check" && echo "scale 0: output identical to the unmodified model" ||
    echo "scale 0: output DIFFERS from the unmodified model"
cmp -s "$TMP/batch.trace" "$TMP/single.trace" && echo "row ids: identical between whole-chunk and one-token decoding" ||
    echo "row ids: DIFFER between whole-chunk and one-token decoding"
cd "$HERE"
echo "-- unmodified model against the reference"
"$PY" tools/check_runtime.py --data-dir "$DATA_DIR" --name "$NAME" --check "$TMP/base.check" --recipient "$RECIPIENT"
echo "-- graft (whole chunks) against the reference"
"$PY" tools/check_runtime.py --data-dir "$DATA_DIR" --name "$NAME" --trace "$TMP/batch.trace" --check "$TMP/batch.check" \
    --adapter "$ADAPTER_PT" --recipient "$RECIPIENT"
echo "-- graft (one token per decode) against the reference"
"$PY" tools/check_runtime.py --data-dir "$DATA_DIR" --name "$NAME" --trace "$TMP/single.trace" --check "$TMP/single.check" \
    --adapter "$ADAPTER_PT" --recipient "$RECIPIENT"
