#!/usr/bin/env bash
# Round 3 LLM package 1: build the venv on dell (amendment A2). No network, no sudo.
#   bash setup_env.sh            # creates ../venv next to this package directory
# Reads (never changes) the existing dell wheelhouse; installs only into the new venv.
set -euo pipefail
PKG="$(cd "$(dirname "$0")" && pwd)"
WORK="$(dirname "$PKG")"
DELL_WH=/home/user/nuist/jzr/redblue_train/wheelhouse_py310_cu121
VENV="$WORK/venv"
LOG="$WORK/launch/setup_env.log"
mkdir -p "$WORK/launch"
exec > >(tee -a "$LOG") 2>&1
echo "setup_env start $(date -Is) pkg=$PKG venv=$VENV"
if [ -e "$VENV" ]; then echo "STOP: venv already exists: $VENV"; exit 2; fi
echo "== package files"
(cd "$PKG" && sha256sum -c --quiet --strict MANIFEST.sha256)
echo "== dell wheelhouse files used"
(cd "$DELL_WH" && sha256sum -c --quiet --strict "$PKG/dell_wheelhouse_expected.sha256")
echo "== venv"
/usr/bin/python3 "$DELL_WH/virtualenv.pyz" --no-download --no-periodic-update "$VENV"
"$VENV/bin/pip" install --no-index --find-links "$PKG/wheels" --find-links "$DELL_WH" -r "$PKG/requirements_r3_llm.txt"
"$VENV/bin/pip" check
"$VENV/bin/python" - <<'PY'
import importlib.metadata as m
import torch
names = ("torch", "transformers", "peft", "accelerate", "tokenizers", "huggingface-hub", "safetensors", "numpy")
print({n: m.version(n) for n in names}, "torch.cuda", torch.version.cuda)
PY
echo "SETUP_ENV_DONE $(date -Is)"
