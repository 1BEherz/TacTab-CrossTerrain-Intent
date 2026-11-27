"""Packages for the exploratory X3 runs (supplement_v1_addendum5) on dell GPU0-2.

    python -m intentcot.round3.llm.x3package train --out <dir>/<name>
    python -m intentcot.round3.llm.x3package test --selection runs/round3/selection/selection_x3_scratch.json \
        --run-dir <returned train run> --out <dir>/<name>

train: code, the primary train / validation prompts, the 0.5B config and tokenizer files (no model.safetensors) with
their SHAs from the X1 record, plan.json (nine runs), start script.
test (only after the X3 selection file is committed): primary test prompts, the 48-row validation check rows with
the stored scores of the selected epochs, plan.json with the selected weights by dell path + SHA.
"""
from __future__ import annotations

import argparse
import json
import lzma
from pathlib import Path
import shutil
import subprocess

from intentcot.round3 import closed
from intentcot.round3.llm import package as P1
from intentcot.round3.llm import run as RUN
from intentcot.round3.llm import xpackage as XP
from intentcot.round3.llm import xscratch as X

ROOT = closed.ROOT
FEAT = ROOT / "data/intent/round3_features_v1"
MODEL_SRC = Path("C:/Users/user/models/Qwen2.5-0.5B-Instruct")
MODEL_SHA = ROOT / "runs/round3/X1/model_sha256_Qwen2.5-0.5B-Instruct.txt"
MODEL_FILES = ("config.json", "generation_config.json", "merges.txt", "tokenizer.json", "tokenizer_config.json", "vocab.json")
CODE_FILES = XP.CODE_FILES + ("intentcot/round3/llm/xscratch.py",)
HOST = "dell"
VALCHECK_N = 48


def _src(split):
    return FEAT / ("%s_full_T16_prompts.jsonl" % split)


def _model(pkg, model_src, model_sha):
    lines = {}
    for line in Path(model_sha).read_text(encoding="utf-8").splitlines():
        if line.strip():
            digest, name = line.split(None, 1)
            lines[name.lstrip("*")] = digest
    keep = []
    for name in MODEL_FILES:
        dst = pkg / "model" / name
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(Path(model_src) / name, dst)  # byte copy: the SHAs must stay those of the registered revision
        if RUN._sha(dst) != lines[name]:
            raise ValueError("%s does not match the registered SHA" % name)
        keep.append("%s  %s\n" % (lines[name], name))
    (pkg / ("model_expected_%s.sha256" % X.MODEL_KEY)).write_text("".join(keep), encoding="utf-8", newline="\n")


def _common(pkg, plan):
    for rel in CODE_FILES:
        P1._copy_lf(ROOT / rel, pkg / "code" / rel)
    (pkg / "plan.json").write_text(json.dumps(plan, indent=1) + "\n", encoding="utf-8", newline="\n")
    (pkg / "python_path.txt").write_text(XP.HOSTS[HOST]["python"] + "\n", encoding="utf-8", newline="\n")
    P1._copy_lf(XP.HERE / "package_files" / "start_x.sh", pkg / "start_x.sh")
    RUN.write_manifest(pkg, pkg / "MANIFEST.sha256")
    return pkg


def build_train(pkg_dir, model_src=MODEL_SRC, model_sha=MODEL_SHA, exp="X3"):
    pkg = Path(pkg_dir)
    if pkg.exists():
        raise FileExistsError(pkg)
    (pkg / "data").mkdir(parents=True)
    for split in ("train", "validation"):
        src = closed.check(_src(split))
        (pkg / "data" / (src.name + ".xz")).write_bytes(lzma.compress(src.read_bytes(), preset=9))
    _model(pkg, model_src, model_sha)
    return _common(pkg, X.train_plan(exp))


def build_test(pkg_dir, selection_path, run_dir, model_src=MODEL_SRC, model_sha=MODEL_SHA, exp="X3"):
    pkg = Path(pkg_dir)
    if pkg.exists():
        raise FileExistsError(pkg)
    rel = Path(selection_path).resolve().relative_to(ROOT).as_posix()
    tracked = subprocess.run(["git", "ls-files", "--error-unmatch", rel], cwd=ROOT, capture_output=True).returncode == 0
    dirty = subprocess.run(["git", "status", "--porcelain", "--", rel], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    if not tracked or dirty:
        raise RuntimeError("the X3 selection file must be committed before the test package: %s" % rel)
    sel = json.loads(Path(selection_path).read_text(encoding="utf-8"))
    (pkg / "data").mkdir(parents=True)
    val = XP._rows(_src("validation"))[:VALCHECK_N]
    ids = [x["sample_id"] for x in val]
    (pkg / "data" / "valcheck_primary_prompts.jsonl").write_text("".join(json.dumps(x) + "\n" for x in val),
                                                                 encoding="utf-8", newline="\n")
    jobs = []
    for j, r in sel["selected"].items():
        jobs.append({"job_id": j, "kind": "scratch_test", "condition": "primary", "seed": r["seed"], "lr": r["lr"],
                     "model": X.MODEL_KEY, "base_model_id": X.ARCH, "weights_path": r["weights_path"],
                     "weights_sha256": r["weights_sha256"], "cost": 1})
        stored = {x["sample_id"]: x for x in XP._rows(Path(run_dir) / "jobs" / j / "scores" / ("epoch_%d.jsonl" % r["selected_epoch"]))}
        (pkg / "data" / ("valcheck_%s_scores.jsonl" % j)).write_text("".join(json.dumps(stored[i]) + "\n" for i in ids),
                                                                     encoding="utf-8", newline="\n")
    src = _src("test")
    (pkg / "data" / (src.name + ".xz")).write_bytes(lzma.compress(src.read_bytes(), preset=9))
    _model(pkg, model_src, model_sha)
    plan = dict(X.train_plan(exp), stage="test", jobs=jobs, selection_sha256=RUN._sha(selection_path))
    return _common(pkg, plan)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stage", choices=("train", "test"))
    ap.add_argument("--exp", default="X3", choices=sorted(X.EXPS))
    ap.add_argument("--out", required=True)
    ap.add_argument("--selection")
    ap.add_argument("--run-dir")
    args = ap.parse_args()
    if args.stage == "train":
        closed.enforce()
        pkg = build_train(args.out, exp=args.exp)
    else:
        from intentcot.round3.teststage import gate as G
        closed.enforce(G.TEST_GUARD)
        pkg = build_test(args.out, args.selection, args.run_dir, exp=args.exp)
    tar_path, digest = P1.archive(pkg)
    print("%s  %s (%d bytes)" % (digest, tar_path, tar_path.stat().st_size))


if __name__ == "__main__":
    main()
