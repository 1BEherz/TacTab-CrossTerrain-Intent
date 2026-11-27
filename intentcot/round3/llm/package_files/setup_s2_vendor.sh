#!/usr/bin/env bash
# RR-03 S2: install lm-format-enforcer 0.11.3 and its dependencies (wheels in this package, SHA-checked by
# MANIFEST.sha256) with pip --no-deps --target into a directory beside the package; dell's venv is not changed.
#   bash setup_s2_vendor.sh
set -euo pipefail
PKG="$(cd "$(dirname "$0")" && pwd)"
WORK="$(dirname "$PKG")"
PY="$(cat "$PKG/python_path.txt")"
V="$WORK/s2_vendor_20261106"
(cd "$PKG" && sha256sum -c --quiet --strict MANIFEST.sha256)
if [ -e "$V" ]; then
  echo "vendor exists: $V (not reinstalled)"
else
  "$PY" -m pip install --no-index --no-deps --no-compile --target "$V" "$PKG"/wheels/*.whl
fi
"$PY" -I - "$V" <<'PYEOF'
import sys
from importlib import metadata
v = sys.argv[1]
want = {"lm-format-enforcer": "0.11.3", "interegular": "0.3.3", "pydantic": "2.14.2", "pydantic-core": "2.50.2",
        "annotated-types": "0.8.0", "typing-inspection": "0.4.5"}
got = {d.metadata["Name"].lower().replace("_", "-"): d.version for d in metadata.distributions(path=[v])}
bad = {k: (w, got.get(k)) for k, w in want.items() if got.get(k) != w}
sys.path.insert(0, v)
import pydantic, lmformatenforcer  # noqa: E402,F401
from lmformatenforcer.integrations.transformers import build_transformers_prefix_allowed_tokens_fn  # noqa: E402,F401
print("versions", got)
print("STOP: version mismatch %s" % bad if bad else "vendor OK")
sys.exit(2 if bad else 0)
PYEOF
(cd "$V" && find . -type f -print0 | LC_ALL=C sort -z | xargs -0 sha256sum) > "$WORK/s2_vendor_20261106.sha256"
echo "file list: $WORK/s2_vendor_20261106.sha256"
