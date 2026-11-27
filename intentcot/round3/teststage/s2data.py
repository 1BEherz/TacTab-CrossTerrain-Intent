"""RR-03 R-S2 data loading without torch (implementation_note_supplement4.md): the S2 sample groups, the returned
explanations and the npz arrays. Moved unchanged from intentcot/round3/llm/s2package.py (78f2902) so that the desktop
report never imports torch (two OpenMP runtimes in one process stopped the first report). _selected_adapter is the
same code as intentcot/round3/llm/s1package.py; SELECTION, SELECTION_REGISTRY and TEST_RUN have the same values.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from intentcot.round3 import closed
from intentcot.round3.llm import run as RUN
from intentcot.round3.llm import testrun as TR
from intentcot.round3.teststage import s1 as S1
from intentcot.round3.teststage import s2 as S2

ROOT = closed.ROOT
TEST_MAPS = ("FractureLE", "OdysseyLE", "RedshiftLE")
GROUPS = TEST_MAPS + ("validation",)
RECORD = ROOT / "runs/round3/reruns/s2"
VAL_SCORES = ROOT / "runs/round3/R3-03/formal_01"
VAL_SCORE_FILE = VAL_SCORES / "jobs/A1_primary_s0/scores/epoch_3.jsonl"
FEAT_MANIFEST = ROOT / "runs/round3/R3-01/features_manifest.json"
SELECTION = ROOT / "runs/round3/selection/selection_v1.json"
SELECTION_REGISTRY = ROOT / "runs/round3/selection/SHA256.json"
TEST_RUN = ROOT / "runs/round3/R3-05/test_01"


def _selected_adapter():
    reg = json.loads(SELECTION_REGISTRY.read_text(encoding="utf-8"))
    want = next(v for k, v in reg.items() if k.endswith("selection_v1.json"))
    if RUN._sha(SELECTION) != want:
        raise SystemExit("STOP: selection_v1.json SHA changed")
    return TR.adapters_from_selection(json.loads(SELECTION.read_text(encoding="utf-8")))["A1_primary_s0"]



def _rows(path):
    return [json.loads(l) for l in Path(path).read_text(encoding="utf-8").splitlines() if l.strip()]


def _check_validation(name):
    want = json.loads(FEAT_MANIFEST.read_text(encoding="utf-8"))["files_sha256"][name]
    if S1.sha256(S1.FEAT / name) != want:
        raise SystemExit("STOP: %s changed since R3-01" % name)


def load_groups():
    """{group: [(sample_id, prompt, true label, A1 prediction)] in the drawn order}."""
    from intentcot.round3 import select as SEL
    sel = json.loads(SELECTION.read_text(encoding="utf-8"))["runs"]["A1"]["primary"]["0"]["selected_epoch"]
    if sel != 3:
        raise SystemExit("STOP: A1 primary seed 0 selected epoch is %r, not 3" % sel)
    _selected_adapter()  # selection_v1.json SHA
    SEL.verify_files(TEST_RUN)
    SEL.verify_files(VAL_SCORES)
    S1.check_test_features(("test_full_T16_prompts.jsonl",))
    _check_validation("validation_full_T16_prompts.jsonl")
    a1 = {r["sample_id"]: r["pred"] for r in _rows(S1.A1_TEST)}
    a1.update({r["sample_id"]: r["pred"] for r in _rows(VAL_SCORE_FILE)})
    test = {r["sample_id"]: r for r in _rows(S1.FEAT / "test_full_T16_prompts.jsonl")}
    val = {r["sample_id"]: r for r in _rows(S1.FEAT / "validation_full_T16_prompts.jsonl")}
    out = {}
    for g in GROUPS:
        pool = val if g == "validation" else {k: v for k, v in test.items() if k.split("/", 1)[0] == g}
        ids = S2.sample_ids(list(pool))
        out[g] = [(i, pool[i]["prompt"], pool[i]["label"], a1[i]) for i in ids]
    return out


def parse_outputs(gen_run):
    from intentcot.round3 import select as SEL
    SEL.verify_files(gen_run)
    out = {}
    for g in GROUPS:
        for r in _rows(Path(gen_run) / "jobs" / ("S2_gen_%s" % g) / "outputs.jsonl"):
            out[r["sample_id"]] = dict(S2.parse_output(r["text"]), group=g, n_tokens=r["n_tokens"],
                                       ended_with_eos=r["ended_with_eos"])
    return out


def _arrays():
    S1.check_test_features(("test_full_T16.npz",))
    _check_validation("validation_full_T16.npz")
    arrs = {}
    for split in ("test", "validation"):
        with np.load(S1.FEAT / ("%s_full_T16.npz" % split)) as z:
            arrs[split] = {k: z[k] for k in ("sample_id", "seq", "patch", "never_seen")}
    return arrs
