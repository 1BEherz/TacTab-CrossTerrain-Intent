#!/usr/bin/env bash
# Round 3 exploratory X1 / X2 (supplement_v1_addendum4): start in the background (nohup).
#   bash start_x.sh dell|asus formal <name>
#   bash start_x.sh dell|asus resume <name>   # only after a reviewed interruption; completed jobs are skipped
set -euo pipefail
PKG="$(cd "$(dirname "$0")" && pwd)"
WORK="$(dirname "$PKG")"
HOST="${1:?dell|asus}"
MODE="${2:?formal|resume}"
NAME="${3:?output name}"
OUT="$WORK/$NAME"
PY="$(cat "$PKG/python_path.txt")"
case "$MODE" in
  formal) EXTRA=();         [ -e "$OUT" ] && { echo "STOP: $OUT exists"; exit 2; } ;;
  resume) EXTRA=(--resume); [ -d "$OUT" ] || { echo "STOP: $OUT not found"; exit 2; } ;;
  *) echo "mode must be formal or resume"; exit 2 ;;
esac
(cd "$PKG" && sha256sum -c --quiet --strict MANIFEST.sha256)
mkdir -p "$WORK/launch"
CONSOLE="$WORK/launch/$NAME.$MODE.console.log"
PYTHONPATH="$PKG/code" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1 \
  nohup "$PY" -m intentcot.round3.llm.xrun --host "$HOST" --package "$PKG" --out "$OUT" "${EXTRA[@]}" \
  > "$CONSOLE" 2>&1 < /dev/null &
PID=$!
echo "$PID" > "$WORK/launch/$NAME.$MODE.pid"
echo "started $MODE pid=$PID out=$OUT console=$CONSOLE"
echo "status: cat $OUT/run_status.json    stop: kill $PID"
