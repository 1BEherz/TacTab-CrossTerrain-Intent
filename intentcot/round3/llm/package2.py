"""Build R3-05 package 2 on the desktop (test stage, after the gate): code, test / planner-shift prompts, the selected
adapters by dell path + SHA, validation reproduction-check rows, content-free prompts, start script.

    python -m intentcot.round3.llm.package2 --out <dir>/r3_llm_pkg2_<date>

The venv, base model and adapters already sit on dell (package 1 / formal_01); none of them is shipped.
"""
from __future__ import annotations

import argparse
import json
import lzma
from pathlib import Path

from intentcot.round3 import closed
from intentcot.round3.llm import calibration as CAL
from intentcot.round3.llm import package as P1
from intentcot.round3.llm import run as RUN
from intentcot.round3.llm import testrun as TR
from intentcot.round3.teststage import gate as G

ROOT = closed.ROOT
HERE = Path(__file__).resolve().parent
CODE_FILES = ("intentcot/__init__.py", "intentcot/round2_1/__init__.py", "intentcot/round2_1/train/__init__.py",
              "intentcot/round2_1/train/trainer.py", "intentcot/round3/__init__.py", "intentcot/round3/closed.py",
              "intentcot/round3/features.py", "intentcot/round3/llm/__init__.py", "intentcot/round3/llm/data.py",
              "intentcot/round3/llm/score.py", "intentcot/round3/llm/job.py", "intentcot/round3/llm/run.py",
              "intentcot/round3/llm/calibration.py", "intentcot/round3/llm/testjob.py", "intentcot/round3/llm/testrun.py")
FEAT = ROOT / "data/intent/round3_features_v1"
SHIFT_FEAT = ROOT / "data/intent/round3_shift_features_v1"
SELECTION = ROOT / "runs/round3/selection/selection_v1.json"
R3_03 = ROOT / "runs/round3/R3-03/formal_01/jobs"
TEST_PROMPTS = ("test_full_T16_prompts.jsonl", "test_full_T8_prompts.jsonl", "test_natural_T16_prompts.jsonl")
VAL_PROMPTS = {"primary": "validation_full_T16_prompts.jsonl", "S5": "validation_full_T8_prompts.jsonl",
               "S4": "validation_natural_T16_prompts.jsonl"}
VALCHECK_N = 48
SCRIPTS = ("start2.sh", "README2.md")


def _rows(path):
    return [json.loads(l) for l in Path(path).read_text(encoding="utf-8").splitlines() if l.strip()]


def _jsonl(path, rows):
    Path(path).write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8", newline="\n")


def build(pkg_dir):
    pkg = Path(pkg_dir)
    if pkg.exists():
        raise FileExistsError(pkg)
    selection = json.loads(SELECTION.read_text(encoding="utf-8"))
    adapters = TR.adapters_from_selection(selection)
    manifest = json.loads((ROOT / "runs/round3/R3-05/test_features_manifest.json").read_text(encoding="utf-8"))
    pkg.mkdir(parents=True)
    for rel in CODE_FILES:
        P1._copy_lf(ROOT / rel, pkg / "code" / rel)
    data = pkg / "data"
    data.mkdir()
    for name in TEST_PROMPTS:
        src = FEAT / name
        if RUN._sha(src) != manifest["files_sha256"]["round3_features_v1/" + name]:
            raise ValueError("test prompt file changed since the build: %s" % name)
        (data / (name + ".xz")).write_bytes(lzma.compress(src.read_bytes(), preset=9))
    n_shift = 0
    for sh in ("SH1", "SH2", "SH3"):
        name = "shift_%s_full_T16_prompts.jsonl" % sh
        src = SHIFT_FEAT / name
        if RUN._sha(src) != manifest["files_sha256"]["round3_shift_features_v1/" + name]:
            raise ValueError("shift prompt file changed since the build: %s" % name)
        n_shift += manifest["counts"]["shift_%s_full_T16" % sh]
        (data / (name + ".xz")).write_bytes(lzma.compress(src.read_bytes(), preset=9))
    for cond, name in VAL_PROMPTS.items():
        _jsonl(data / ("valcheck_%s_prompts.jsonl" % cond), _rows(FEAT / name)[:VALCHECK_N])
    keep = [r["sample_id"] for r in _rows(FEAT / VAL_PROMPTS["primary"])[:VALCHECK_N]]
    for job, a in adapters.items():
        ids = [r["sample_id"] for r in _rows(FEAT / VAL_PROMPTS[a["condition"]])[:VALCHECK_N]]
        stored = {r["sample_id"]: r for r in _rows(R3_03 / job / "scores" / ("epoch_%d.jsonl" % a["epoch"]))}
        _jsonl(data / ("valcheck_%s_scores.jsonl" % job), [stored[i] for i in ids])
    stored = {r["sample_id"]: r for r in _rows(R3_03 / "A7_primary" / "scores" / "zero_shot.jsonl")}
    _jsonl(data / "valcheck_A7_primary_scores.jsonl", [stored[i] for i in keep])
    _jsonl(data / "cf_prompts.jsonl", CAL.content_free_prompts())
    plan = {"adapters": adapters, "expected": {"test": manifest["expected_test"], "shift": n_shift},
            "selection_sha256": RUN._sha(SELECTION), "test_features_manifest_sha256":
            RUN._sha(ROOT / "runs/round3/R3-05/test_features_manifest.json"), "valcheck_n": VALCHECK_N}
    (pkg / "plan.json").write_text(json.dumps(plan, indent=1) + "\n", encoding="utf-8", newline="\n")
    for name in SCRIPTS:
        P1._copy_lf(HERE / "package_files" / name, pkg / name)
    P1._copy_lf(P1.MODEL_SHA, pkg / "model_expected.sha256")
    RUN.write_manifest(pkg, pkg / "MANIFEST.sha256")
    return pkg


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    closed.enforce(G.TEST_GUARD)
    pkg = build(args.out)
    tar_path, digest = P1.archive(pkg)
    print("%s  %s (%d bytes)" % (digest, tar_path, tar_path.stat().st_size))


if __name__ == "__main__":
    main()
