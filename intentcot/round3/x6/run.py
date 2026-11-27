"""X6 training on the desktop CPU (supplement_v1_addendum8 section 3; runs/round3/X6/implementation_note.md section 4).

    python -m intentcot.round3.x6.run --out runs/round3/X6/train_01 [--workers 6]

Preflight (feature SHAs against the R3-01 manifest, train / validation counts for both conditions, library versions)
stops before any job. Twelve jobs (X6-ID / X6-TG x primary / S4 x seeds 0, 1, 2) run as separate single-threaded processes
with no GPU visible, longest first; after a failure no new job starts. OUT is packed into OUT.tar.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

from intentcot.round3 import closed

ROOT = closed.ROOT
DATA = ROOT / "data/intent/round3_features_v1"
MANIFEST = ROOT / "runs/round3/R3-01/features_manifest.json"
FILES = ("train_full_T16.npz", "validation_full_T16.npz", "train_natural_T16.npz", "validation_natural_T16.npz")
EXPECTED_COUNTS = {"train": 11823, "validation": 2400}
SEEDS = (0, 1, 2)
COST = {"X6-TG": 100, "X6-ID": 30}


def plan_jobs():
    jobs = [{"job_id": "%s_%s_s%d" % (m, c, s), "model": m, "condition": c, "seed": s, "cost": COST[m]}
            for m in ("X6-ID", "X6-TG") for c in ("primary", "S4") for s in SEEDS]
    return sorted(jobs, key=lambda j: -j["cost"])


def _sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def preflight(out, python):
    from intentcot.round3.small import data as D
    problems = []
    registered = json.loads(MANIFEST.read_text(encoding="utf-8"))["files_sha256"]
    shas = {}
    for name in FILES:
        shas[name] = _sha(DATA / name)
        if shas[name] != registered.get(name):
            problems.append("feature file %s SHA differs from the R3-01 manifest" % name)
    counts = {"%s_%s" % (s, c): int(len(D.load(DATA, s, c)["label"])) for s in D.SPLITS for c in ("primary", "S4")}
    problems += ["%s has %d rows, expected %d" % (k, n, EXPECTED_COUNTS[k.split("_")[0]]) for k, n in counts.items()
                 if n != EXPECTED_COUNTS[k.split("_")[0]]]
    code = ("import json, importlib.metadata as m\n"
            "print(json.dumps({n: m.version(n) for n in ('numpy', 'scikit-learn', 'scipy', 'torch', 'threadpoolctl')}))")
    r = subprocess.run([python, "-c", code], capture_output=True, text=True, cwd=str(ROOT),
                       env=dict(os.environ, CUDA_VISIBLE_DEVICES="", PYTHONPATH=str(ROOT)))
    versions = json.loads(r.stdout) if r.returncode == 0 else None
    if versions is None:
        problems.append("library version check failed: %s" % r.stderr.strip().splitlines()[-1:])
    report = {"feature_sha256": shas, "counts": counts, "versions": versions, "python": sys.version, "problems": problems}
    (out / "preflight.json").write_text(json.dumps(report, indent=1) + "\n", encoding="utf-8", newline="\n")
    return problems


def _launcher(python, out):
    def launch(job, slot):
        jdir = out / "jobs" / job["job_id"]
        jdir.mkdir(parents=True, exist_ok=False)
        spec = dict(job, data_dir=str(DATA), out_dir=str(jdir), slot=slot)
        (jdir / "spec.json").write_text(json.dumps(spec, indent=1) + "\n", encoding="utf-8", newline="\n")
        env = dict(os.environ, CUDA_VISIBLE_DEVICES="", PYTHONPATH=str(ROOT), OMP_NUM_THREADS="1", MKL_NUM_THREADS="1",
                   OPENBLAS_NUM_THREADS="1", PYTHONDONTWRITEBYTECODE="1")
        return subprocess.Popen([python, "-m", "intentcot.round3.x6.job", "--spec", str(jdir / "spec.json")],
                                env=env, cwd=str(ROOT), stdout=(jdir / "stdout.log").open("w"),
                                stderr=(jdir / "stderr.log").open("w"), stdin=subprocess.DEVNULL)
    return launch


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--poll-seconds", type=float, default=30)
    args = ap.parse_args(argv)
    out, python = Path(args.out).resolve(), sys.executable
    if out.exists():
        sys.exit("output directory exists; use a new one: %s" % out)
    out.mkdir(parents=True)
    closed.enforce()
    from intentcot.round3.llm.run import Scheduler, make_tar
    problems = preflight(out, python)
    if problems:
        (out / "run_status.json").write_text(json.dumps({"state": "PREFLIGHT_FAILED", "problems": problems}) + "\n")
        print("PREFLIGHT_FAILED", *problems, sep="\n", flush=True)
        sys.exit(2)
    jobs = plan_jobs()
    (out / "jobs_plan.json").write_text(json.dumps(jobs, indent=1) + "\n", encoding="utf-8", newline="\n")
    state = Scheduler(jobs, tuple(range(args.workers)), _launcher(python, out), out, poll_seconds=args.poll_seconds).run()
    tar_path, digest = make_tar(out)
    print("RUN_%s %s\n%s  %s" % (state, out, digest, tar_path.name), flush=True)
    sys.exit(0 if state == "COMPLETED" else 1)


if __name__ == "__main__":
    main()
