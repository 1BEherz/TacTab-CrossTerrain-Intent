#!/usr/bin/env bash
# Round 3 LLM package 2 (test stage): start the run in the background (nohup), GPU0-2 only.
#   bash start2.sh formal test_01
#   bash start2.sh resume test_01      # only after a reviewed interruption; completed jobs are skipped
# Uses the package-1 venv ($WORK/venv) and the base model already on dell; adapters by path + SHA (plan.json).
set -euo pipefail
PKG="$(cd "$(dirname "$0")" && pwd)"
WORK="$(dirname "$PKG")"
MODEL=/home/user/nuist/jzr/redblue_train/models/Qwen2.5-7B-Instruct
MODE="${1:?formal|resume}"
NAME="${2:?output name}"
OUT="$WORK/$NAME"
case "$MODE" in
  formal) EXTRA=();         [ -e "$OUT" ] && { echo "STOP: $OUT exists"; exit 2; } ;;
  resume) EXTRA=(--resume); [ -d "$OUT" ] || { echo "STOP: $OUT not found"; exit 2; } ;;
  *) echo "mode must be formal or resume"; exit 2 ;;
esac
(cd "$PKG" && sha256sum -c --quiet --strict MANIFEST.sha256)
mkdir -p "$WORK/launch"
CONSOLE="$WORK/launch/$NAME.$MODE.console.log"
PYTHONPATH="$PKG/code" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1 \
  nohup "$WORK/venv/bin/python" -m intentcot.round3.llm.testrun --package "$PKG" --model-dir "$MODEL" \
  --out "$OUT" --gpus 0,1,2 "${EXTRA[@]}" > "$CONSOLE" 2>&1 < /dev/null &
PID=$!
echo "$PID" > "$WORK/launch/$NAME.$MODE.pid"
echo "started $MODE pid=$PID out=$OUT console=$CONSOLE"
echo "status: cat $OUT/run_status.json    stop: kill $PID (running jobs: see $OUT/jobs/*/status.json pid)"
