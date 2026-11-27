#!/usr/bin/env bash
# Round 3 R3-02: start the small-model run on dell CPU in the background (nohup); no GPU is visible.
#   bash start_small.sh small_01 [workers]
set -euo pipefail
PKG="$(cd "$(dirname "$0")" && pwd)"
WORK="$(dirname "$PKG")"
NAME="${1:?output name}"
WORKERS="${2:-16}"
OUT="$WORK/$NAME"
[ -e "$OUT" ] && { echo "STOP: $OUT exists"; exit 2; }
mkdir -p "$WORK/launch"
CONSOLE="$WORK/launch/$NAME.console.log"
CUDA_VISIBLE_DEVICES="" PYTHONPATH="$PKG/code" PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 \
  nohup nice -n 10 "$WORK/venv_small/bin/python" -m intentcot.round3.small.run --package "$PKG" --out "$OUT" \
  --workers "$WORKERS" > "$CONSOLE" 2>&1 < /dev/null &
PID=$!
echo "$PID" > "$WORK/launch/$NAME.pid"
echo "started small pid=$PID out=$OUT console=$CONSOLE workers=$WORKERS"
