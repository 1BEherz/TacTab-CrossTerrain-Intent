"""Packages for the exploratory X1 / X2 runs (supplement_v1_addendum4).

    python -m intentcot.round3.llm.xpackage train --exp X1|X2 --out <dir>/<name>
    python -m intentcot.round3.llm.xpackage test  --exp X1|X2 --selection <selection_x*.json> --run-dir <returned run> --out <dir>/<name>

train: code, the train / validation prompts of the needed condition(s), plan.json, model SHA lists, start script.
test (only after the X selection file is committed): test prompts, 48-row validation check rows with the stored
scores of the selected epochs, plan.json with the selected adapters by host path + SHA.
"""
from __future__ import annotations

import argparse
import json
import lzma
from pathlib import Path
import subprocess

from intentcot.round3 import closed
from intentcot.round3.llm import data as D
from intentcot.round3.llm import package as P1
from intentcot.round3.llm import run as RUN

ROOT = closed.ROOT
HERE = Path(__file__).resolve().parent
FEAT = ROOT / "data/intent/round3_features_v1"
SUPP = ROOT / "data/intent/round3_supp_features_v1"
X1_SHA = ROOT / "runs/round3/X1"
CODE_FILES = ("intentcot/__init__.py", "intentcot/round2_1/__init__.py", "intentcot/round2_1/train/__init__.py",
              "intentcot/round2_1/train/trainer.py", "intentcot/round3/__init__.py", "intentcot/round3/closed.py",
              "intentcot/round3/features.py", "intentcot/round3/llm/__init__.py", "intentcot/round3/llm/data.py",
              "intentcot/round3/llm/score.py", "intentcot/round3/llm/job.py", "intentcot/round3/llm/run.py",
              "intentcot/round3/llm/calibration.py", "intentcot/round3/llm/testjob.py", "intentcot/round3/llm/xrun.py")
HOSTS = {"dell": {"work": "/home/user/redblue_round3_llm_20261031", "python": "/home/user/redblue_round3_llm_20261031/venv/bin/python"},
         "asus": {"work": "/home/asus/intentcot_round3_x1", "python": "/home/asus/intentcot_round2_20261027/runtime/bin/python"}}
MODELS = {
    "0.5B": {"id": "Qwen/Qwen2.5-0.5B-Instruct@7ae557604adf67be50417f59c2c2f167def9a775",
             "dir": "/home/asus/intentcot_round3_x1/models/Qwen2.5-0.5B-Instruct",
             "sha": X1_SHA / "model_sha256_Qwen2.5-0.5B-Instruct.txt", "cost": 1},
    "1.5B": {"id": "Qwen/Qwen2.5-1.5B-Instruct@989aa7980e4cf806f80c7fef2b1adb7bc71aa306",
             "dir": "/home/asus/intentcot_round3_x1/models/Qwen2.5-1.5B-Instruct",
             "sha": X1_SHA / "model_sha256_Qwen2.5-1.5B-Instruct.txt", "cost": 3},
    "7B": {"id": "Qwen/Qwen2.5-7B-Instruct@a09a35458c702b33eeacc393d103063234e8bc28",
           "dir": "/home/user/nuist/jzr/redblue_train/models/Qwen2.5-7B-Instruct", "sha": P1.MODEL_SHA, "cost": 10}}
EXPERIMENTS = {"X1": {"host": "asus", "models": ("0.5B", "1.5B"), "conditions": ("primary",)},
               "X2": {"host": "dell", "models": ("7B",), "conditions": ("T2", "T4")}}
SEEDS = (0, 1, 2)
VALCHECK_N = 48


def _source(split, condition):
    obs, T = D.window(condition)
    name = "%s_%s_T%d_prompts.jsonl" % (split, obs, T)
    return (SUPP if T in (2, 4) and split != "test" else FEAT) / name


def _job_id(exp, model, condition, seed):
    return "X1_%s_s%d" % (model, seed) if exp == "X1" else "X2_%s_s%d" % (condition, seed)


def train_plan(exp):
    e = EXPERIMENTS[exp]
    jobs = []
    for m in e["models"]:
        for c in e["conditions"]:
            for s in SEEDS:
                jobs.append({"job_id": _job_id(exp, m, c, s), "kind": "train_score", "condition": c, "seed": s,
                             "model": m, "base_model_id": MODELS[m]["id"], "epochs": 3, "cost": MODELS[m]["cost"]})
    return {"exp": exp, "stage": "train", "host": e["host"], "jobs": jobs,
            "models": {m: {"dir": MODELS[m]["dir"], "expected": "model_expected_%s.sha256" % m} for m in e["models"]}}


def _common(pkg, plan):
    for rel in CODE_FILES:
        P1._copy_lf(ROOT / rel, pkg / "code" / rel)
    for m in plan["models"]:
        P1._copy_lf(MODELS[m]["sha"], pkg / ("model_expected_%s.sha256" % m))
    (pkg / "plan.json").write_text(json.dumps(plan, indent=1) + "\n", encoding="utf-8", newline="\n")
    (pkg / "python_path.txt").write_text(HOSTS[plan["host"]]["python"] + "\n", encoding="utf-8", newline="\n")
    P1._copy_lf(HERE / "package_files" / "start_x.sh", pkg / "start_x.sh")
    RUN.write_manifest(pkg, pkg / "MANIFEST.sha256")
    return pkg


def build_train(pkg_dir, exp):
    pkg = Path(pkg_dir)
    if pkg.exists():
        raise FileExistsError(pkg)
    plan = train_plan(exp)
    (pkg / "data").mkdir(parents=True)
    for c in EXPERIMENTS[exp]["conditions"]:
        for split in ("train", "validation"):
            src = closed.check(_source(split, c))
            (pkg / "data" / (src.name + ".xz")).write_bytes(lzma.compress(src.read_bytes(), preset=9))
    return _common(pkg, plan)


def _rows(path):
    return [json.loads(l) for l in Path(path).read_text(encoding="utf-8").splitlines() if l.strip()]


def build_test(pkg_dir, exp, selection_path, run_dir):
    pkg = Path(pkg_dir)
    if pkg.exists():
        raise FileExistsError(pkg)
    rel = Path(selection_path).resolve().relative_to(ROOT).as_posix()
    tracked = subprocess.run(["git", "ls-files", "--error-unmatch", rel], cwd=ROOT, capture_output=True).returncode == 0
    dirty = subprocess.run(["git", "status", "--porcelain", "--", rel], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    if not tracked or dirty:
        raise RuntimeError("the X selection file must be committed before the test package: %s" % rel)
    sel = json.loads(Path(selection_path).read_text(encoding="utf-8"))
    train = train_plan(exp)
    jobs = []
    (pkg / "data").mkdir(parents=True)
    for j in train["jobs"]:
        r = sel["runs"][j["job_id"]]
        jobs.append({"job_id": j["job_id"], "kind": "a1_test", "condition": j["condition"], "seed": j["seed"],
                     "model": j["model"], "base_model_id": j["base_model_id"], "adapter_dir": r["adapter_dir"],
                     "adapter_sha256": r["adapter_sha256"], "shift": False, "cost": j["cost"]})
        stored = {x["sample_id"]: x for x in _rows(Path(run_dir) / "jobs" / j["job_id"] / "scores" / ("epoch_%d.jsonl" % r["selected_epoch"]))}
        ids = [x["sample_id"] for x in _rows(_source("validation", j["condition"]))[:VALCHECK_N]]
        (pkg / "data" / ("valcheck_%s_scores.jsonl" % j["job_id"])).write_text(
            "".join(json.dumps(stored[i]) + "\n" for i in ids), encoding="utf-8", newline="\n")
    for c in EXPERIMENTS[exp]["conditions"]:
        rows = _rows(_source("validation", c))[:VALCHECK_N]
        (pkg / "data" / ("valcheck_%s_prompts.jsonl" % c)).write_text("".join(json.dumps(x) + "\n" for x in rows),
                                                                       encoding="utf-8", newline="\n")
        src = _source("test", c)
        (pkg / "data" / (src.name + ".xz")).write_bytes(lzma.compress(src.read_bytes(), preset=9))
    plan = dict(train, stage="test", jobs=jobs, selection_sha256=RUN._sha(selection_path))
    return _common(pkg, plan)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stage", choices=("train", "test"))
    ap.add_argument("--exp", required=True, choices=sorted(EXPERIMENTS))
    ap.add_argument("--out", required=True)
    ap.add_argument("--selection")
    ap.add_argument("--run-dir")
    args = ap.parse_args()
    if args.stage == "train":
        closed.enforce()
        pkg = build_train(args.out, args.exp)
    else:
        from intentcot.round3.teststage import gate as G
        closed.enforce(G.TEST_GUARD)
        pkg = build_test(args.out, args.exp, args.selection, args.run_dir)
    tar_path, digest = P1.archive(pkg)
    print("%s  %s (%d bytes)" % (digest, tar_path, tar_path.stat().st_size))


if __name__ == "__main__":
    main()
