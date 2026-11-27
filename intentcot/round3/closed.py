"""Round 3 closed data: test-map records, plans and collection logs, the planner-shift set, test features.

Round 3 training and selection code calls `enforce()` at start-up. An audit hook then refuses every
open / listdir / scandir of a closed path, whatever library does the reading. `check()` is the same
test for code that wants to refuse a path explicitly. Paths are normalised (absolute, `..` removed,
case folded on Windows) before matching. Closed until the preregistered test stage
(runs/round3/prereg/round3_prereg.yaml test_access_gate).
"""
from __future__ import annotations

from contextlib import contextmanager
import fnmatch
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
TEST_MAPS = ("FractureLE", "OdysseyLE", "RedshiftLE")
V2 = "sc2_terrain_function_v2_20261030"
SHIFT = "sc2_terrain_function_v2_shift_20261031"

CLOSED_DIRS = tuple("data/intent/%s/%s" % (V2, m) for m in TEST_MAPS) + (
    "data/intent/%s" % SHIFT,
    "reports/%s" % SHIFT,
)
CLOSED_GLOBS = tuple("reports/%s/%s/%s.jsonl" % (V2, d, m) for d in ("plans", "plans_eff") for m in TEST_MAPS) + (
    "reports/%s/logs/collect_*" % V2,
    "data/intent/round3_features_v1/test_*",
)
EVENTS = ("open", "os.listdir", "os.scandir")


class ClosedDataError(PermissionError):
    pass


class Guard:
    def __init__(self, root=ROOT, dirs=CLOSED_DIRS, globs=CLOSED_GLOBS):
        self.root = os.path.normcase(os.path.abspath(str(root)))
        self.dirs = tuple(os.path.normcase(d).replace("\\", "/") for d in dirs)
        self.globs = tuple(os.path.normcase(g).replace("\\", "/") for g in globs)

    def relative(self, path):
        full = os.path.normcase(os.path.abspath(os.fsdecode(path)))
        if full != self.root and not full.startswith(self.root + os.sep):
            return None
        return full[len(self.root) + 1:].replace(os.sep, "/")

    def is_closed(self, path):
        rel = self.relative(path)
        if rel is None:
            return False
        if any(rel == d or rel.startswith(d + "/") for d in self.dirs):
            return True
        return any(fnmatch.fnmatchcase(rel, g) for g in self.globs)

    def check(self, path):
        if self.is_closed(path):
            raise ClosedDataError("closed until the Round 3 test stage: %s" % path)
        return path


GUARD = Guard()
_active = []
_installed = False


def is_closed(path):
    return GUARD.is_closed(path)


def check(path):
    return GUARD.check(path)


def _hook(event, args):
    if not _active or event not in EVENTS or not args:
        return
    path = args[0]
    if not isinstance(path, (str, bytes, os.PathLike)):
        return
    for guard in tuple(_active):
        if guard.is_closed(path):
            raise ClosedDataError("closed until the Round 3 test stage: %s" % os.fsdecode(path))


def enforce(guard=GUARD):
    """Refuse closed paths for the rest of this process."""
    global _installed
    if not _installed:
        sys.addaudithook(_hook)
        _installed = True
    _active.append(guard)


@contextmanager
def enforcing(guard=GUARD):
    enforce(guard)
    try:
        yield guard
    finally:
        _active.remove(guard)
