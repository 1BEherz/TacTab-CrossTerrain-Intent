#!/usr/bin/env bash
# Round 3 R3-02 package: build the CPU venv (venv_small) on dell. No network, no sudo; the LLM venv is not touched.
set -euo pipefail
PKG="$(cd "$(dirname "$0")" && pwd)"
WORK="$(dirname "$PKG")"
DELL_WH=/home/user/nuist/jzr/redblue_train/wheelhouse_py310_cu121
VENV="$WORK/venv_small"
mkdir -p "$WORK/launch"
exec > >(tee -a "$WORK/launch/setup_env_small.log") 2>&1
echo "setup_env_small start $(date -Is) pkg=$PKG venv=$VENV"
if [ -e "$VENV" ]; then echo "STOP: venv already exists: $VENV"; exit 2; fi
(cd "$PKG" && sha256sum -c --quiet --strict MANIFEST.sha256)
(cd "$DELL_WH" && sha256sum -c --quiet --strict "$PKG/dell_wheelhouse_expected.sha256")
/usr/bin/python3 "$DELL_WH/virtualenv.pyz" --no-download --no-periodic-update "$VENV"
"$VENV/bin/pip" install --no-index --find-links "$PKG/wheels" --find-links "$DELL_WH" -r "$PKG/requirements_r3_small.txt"
"$VENV/bin/pip" check
CUDA_VISIBLE_DEVICES="" "$VENV/bin/python" -c "import importlib.metadata as m; print({n: m.version(n) for n in ('torch','numpy','scikit-learn','scipy','joblib','threadpoolctl')})"
echo "SETUP_ENV_SMALL_DONE $(date -Is)"
