"""Load the vendored upstream model files (runs/round3/X7/implementation_note.md section 2).

The upstream files import their siblings as top-level packages (``from layers.Embed import ...``,
``from models.ModernTCN_Layer import ...``). Both upstreams use the package names ``layers`` and ``models``, so each
load puts its vendor root first on ``sys.path``, imports, and then removes ``layers*`` / ``models*`` from
``sys.modules`` and restores ``sys.path``. The loaded module objects stay usable.
"""
from __future__ import annotations

import hashlib
import importlib
from pathlib import Path
import sys

VENDOR = Path(__file__).resolve().parent / "vendor"

# upstream git blob ids (implementation note section 2)
BLOBS = {
    "tslib/models/TimesNet.py": "8977428617dbe85dc1cf9862b112a1d3a4b30a59",
    "tslib/layers/Embed.py": "977e25568d37b9dd0efd442dcc5b33eab9843d71",
    "tslib/layers/Conv_Blocks.py": "8eddfa382fe888e141a72769040e11705e019a3c",
    "tslib/LICENSE": "278c2678a6167d7c110b4451c7fd1f2e51f4b532",
    "moderntcn/models/ModernTCN.py": "99469c80959b2a778d2dcb2f622f39ab41bd8d34",
    "moderntcn/models/ModernTCN_Layer.py": "e079997e6a138fa7e2b92610c0513e24b5652e97",
    "moderntcn/layers/RevIN.py": "890017090077019d8fa15d19c79cf4d31d63869f",
    "moderntcn/LICENSE": "dda9154e6a8f8882cc21212b264ad5ee86c69a01",
}
UPSTREAM = {"tslib": ("github.com/thuml/Time-Series-Library", "4e938a1767106324dd753b2a44832bf870a0252e"),
            "moderntcn": ("github.com/luodhhh/ModernTCN (ModernTCN-classification/)",
                          "56a9a2c018385cd5acef015378cae7f084d1b11c")}
_CACHE = {}


def _blob(data):
    return hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest()


def git_blob_sha1(path):
    """git's blob id of the file content with line endings normalised to LF."""
    return _blob(Path(path).read_bytes().replace(b"\r\n", b"\n"))


def matches_upstream(path, blob):
    """The vendored file is the upstream blob up to line endings: its LF form, or its LF form with every line ending
    written as CRLF (the two ModernTCN model files are stored upstream with CRLF), has the upstream blob id."""
    lf = Path(path).read_bytes().replace(b"\r\n", b"\n")
    return blob in (_blob(lf), _blob(lf.replace(b"\n", b"\r\n")))


def check_blobs():
    """Problems (empty when every vendored file matches its upstream blob id up to line endings)."""
    return ["vendored %s differs from upstream blob %s" % (rel, blob) for rel, blob in BLOBS.items()
            if not (VENDOR / rel).is_file() or not matches_upstream(VENDOR / rel, blob)]


def _load(root, module):
    key = (root, module)
    if key in _CACHE:
        return _CACHE[key]
    saved_path = list(sys.path)
    clash = {k: v for k, v in sys.modules.items() if k.split(".")[0] in ("layers", "models")}
    for k in clash:
        del sys.modules[k]
    sys.path.insert(0, str(VENDOR / root))
    try:
        mod = importlib.import_module(module)
    finally:
        sys.path[:] = saved_path
        for k in [k for k in sys.modules if k.split(".")[0] in ("layers", "models")]:
            del sys.modules[k]
        sys.modules.update(clash)
    _CACHE[key] = mod
    return mod


def timesnet():
    """The vendored ``models.TimesNet`` module (Time-Series-Library)."""
    return _load("tslib", "models.TimesNet")


def moderntcn():
    """The vendored ``models.ModernTCN`` module (ModernTCN-classification)."""
    return _load("moderntcn", "models.ModernTCN")
