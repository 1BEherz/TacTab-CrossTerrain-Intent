#!/usr/bin/env bash
# Round 3 LLM package 1: start a run in the background (nohup), GPU0-2 only.
#   bash start.sh selftest selftest_01
#   bash start.sh formal   formal_01
#   bash start.sh resume   formal_01      # only after a reviewed interruption; completed jobs are skipped
set -euo pipefail
PKG="$(cd "$(dirname "$0")" && pwd)"
WORK="$(dirname "$PKG")"
MODEL=/home/user/nuist/jzr/redblue_train/models/Qwen2.5-7B-Instruct
MODE="${1:?selftest|formal|resume}"
NAME="${2:?output name}"
OUT="$WORK/$NAME"
case "$MODE" in
  selftest) EXTRA=(--selftest); [ -e "$OUT" ] && { echo "STOP: $OUT exists"; exit 2; } ;;
  formal)   EXTRA=();           [ -e "$OUT" ] && { echo "STOP: $OUT exists"; exit 2; } ;;
  resume)   EXTRA=(--resume);   [ -d "$OUT" ] || { echo "STOP: $OUT not found"; exit 2; } ;;
  *) echo "mode must be selftest, formal or resume"; exit 2 ;;
esac
mkdir -p "$WORK/launch"
CONSOLE="$WORK/launch/$NAME.$MODE.console.log"
PYTHONPATH="$PKG/code" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1 \
  nohup "$WORK/venv/bin/python" -m intentcot.round3.llm.run --package "$PKG" --model-dir "$MODEL" \
  --out "$OUT" --gpus 0,1,2 "${EXTRA[@]}" > "$CONSOLE" 2>&1 < /dev/null &
PID=$!
echo "$PID" > "$WORK/launch/$NAME.$MODE.pid"
echo "started $MODE pid=$PID out=$OUT console=$CONSOLE"
echo "status: cat $OUT/run_status.json    stop: kill $PID (running jobs: see $OUT/jobs/*/status.json pid)"
