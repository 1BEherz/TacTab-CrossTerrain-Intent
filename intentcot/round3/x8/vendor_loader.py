"""Load the vendored MambaSL files (runs/round3/X8/implementation_note.md section 2).

The upstream files import their siblings as top-level packages (``from layers.MambaBlock import ...``) and MambaBlock
imports ``mamba_ssm.ops.selective_scan_interface``. The load puts vendor/mambasl first on ``sys.path``, imports, and then
removes ``layers*`` / ``models*`` / ``mamba_ssm*`` from ``sys.modules`` and restores ``sys.path`` (the X7 loader does the
same for its two upstreams, so the vendors stay apart). The loaded module objects stay usable.
"""
from __future__ import annotations

import ast
import hashlib
import importlib
from pathlib import Path
import sys

from intentcot.round3.x7.vendor_loader import matches_upstream

VENDOR = Path(__file__).resolve().parent / "vendor"
PACKAGES = ("layers", "models", "mamba_ssm")

# upstream git blob ids (implementation note section 2)
BLOBS = {
    "mambasl/models/MambaSingleLayer.py": "96af7d6d1316020d9f56c1a30df3f6ee590a3e5e",
    "mambasl/layers/MambaBlock.py": "0455e320d620a88c06ecbc7f4e1465161dbad964",
    "mambasl/layers/Embed.py": "e2bc3b9da43eec87f335cd7db2352a575f12c6d3",
    "mambasl/layers/RevIN.py": "890017090077019d8fa15d19c79cf4d31d63869f",
    "mambasl/LICENSE": "2458dac4727ddf48d33f72844d368cf1a0a7141b",
    "mambasl/mamba_ssm/LICENSE": "f4abe24eb520fbb077753ae4f34bfaa43cb3b83f",
}
UPSTREAM = {"mambasl": ("github.com/yoom618/MambaSL", "3b319dce2f03df0356301d2aa524bc7857518981"),
            "mamba": ("github.com/state-spaces/mamba tag v2.2.4", "95d8aba8a8c75aedcaa6143713b11e745e7cd0d9")}
SHIM = "mambasl/mamba_ssm/ops/selective_scan_interface.py"
# SHA-256 of lines 113-179 of the upstream mamba_ssm/ops/selective_scan_interface.py (v2.2.4), LF, with the final newline
SHIM_FUNCTION_SHA256 = "61364612bc9d15630c28d0a09933ae895b4fcb88db3e9a855542e3b291c7774a"
_CACHE = {}


def shim_function_source(path=None):
    """The text of ``selective_scan_ref`` in the stand-in module, lines as in the file, LF, with the final newline."""
    text = Path(path or VENDOR / SHIM).read_bytes().replace(b"\r\n", b"\n").decode("utf-8")
    tree = ast.parse(text)
    fn = [n for n in tree.body if isinstance(n, ast.FunctionDef)]
    if [n.name for n in fn] != ["selective_scan_ref"]:
        raise ValueError("the stand-in module must define selective_scan_ref only, found %s" % [n.name for n in fn])
    lines = text.split("\n")
    return "\n".join(lines[fn[0].lineno - 1:fn[0].end_lineno]) + "\n"


def check_shim(path=None):
    """Problems with the stand-in module (empty when the function is the upstream text and the alias is the only other
    top-level binding besides the imports)."""
    path = Path(path or VENDOR / SHIM)
    try:
        src = shim_function_source(path)
    except (OSError, ValueError, SyntaxError) as error:
        return ["stand-in module: %s" % error]
    problems = []
    if hashlib.sha256(src.encode("utf-8")).hexdigest() != SHIM_FUNCTION_SHA256:
        problems.append("stand-in selective_scan_ref differs from the upstream lines 113-179")
    tree = ast.parse(path.read_text(encoding="utf-8"))
    assigns = [ast.unparse(n) for n in tree.body if isinstance(n, ast.Assign)]
    if assigns != ["selective_scan_fn = selective_scan_ref"]:
        problems.append("stand-in module assignments are %s" % assigns)
    imports = sorted(ast.unparse(n) for n in tree.body if isinstance(n, (ast.Import, ast.ImportFrom)))
    if imports != ["from einops import rearrange, repeat", "import torch", "import torch.nn.functional as F"]:
        problems.append("stand-in module imports are %s" % imports)
    return problems


def check_blobs():
    """Problems (empty when every vendored file matches its upstream blob id up to line endings and the stand-in
    function is the upstream text)."""
    return (["vendored %s differs from upstream blob %s" % (rel, blob) for rel, blob in BLOBS.items()
             if not (VENDOR / rel).is_file() or not matches_upstream(VENDOR / rel, blob)] + check_shim())


def _clear():
    return {k: v for k, v in sys.modules.items() if k.split(".")[0] in PACKAGES}


def _load(root, module):
    key = (root, module)
    if key in _CACHE:
        return _CACHE[key]
    saved_path = list(sys.path)
    clash = _clear()
    for k in clash:
        del sys.modules[k]
    sys.path.insert(0, str(VENDOR / root))
    try:
        mod = importlib.import_module(module)
    finally:
        sys.path[:] = saved_path
        for k in list(_clear()):
            del sys.modules[k]
        sys.modules.update(clash)
    _CACHE[key] = mod
    return mod


def mambasl():
    """The vendored ``models.MambaSingleLayer`` module (MambaSL)."""
    return _load("mambasl", "models.MambaSingleLayer")
