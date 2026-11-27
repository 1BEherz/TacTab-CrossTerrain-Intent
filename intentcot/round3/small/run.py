"""R3-02 entry point on dell CPU (authorization round3_R3_02_dell_cpu.yaml).

    python -m intentcot.round3.small.run --package PKG --out OUT [--workers 16] [--resume]

Preflight (package SHA, library versions, sample counts) stops before any job. Jobs run as separate
single-threaded processes with no GPU visible (CUDA_VISIBLE_DEVICES empty), at most --workers at a time,
longest first; after a failure no new job starts. OUT is packed into OUT.tar with OUT.tar.sha256.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

EXPECTED_VERSIONS = {"numpy": "1.26.4", "scikit-learn": "1.5.2", "scipy": "1.15.3", "joblib": "1.6.0",
                     "threadpoolctl": "3.7.0", "torch": "2.5.1+cu121"}
EXPECTED_COUNTS = {"train": 11823, "validation": 2400}
COST = {"A4": 100, "A3": 30, "A2": 5, "A5": 1, "A6": 1}


def plan_jobs():
    from intentcot.round3.small.data import CONDITIONS
    jobs = [{"job_id": "A2_%s" % c, "arm": "A2", "condition": c, "seed": 0} for c in CONDITIONS]
    jobs += [{"job_id": "%s_%s_s%d" % (a, c, s), "arm": a, "condition": c, "seed": s}
             for a in ("A3", "A4") for c in CONDITIONS for s in (0, 1, 2)]
    jobs += [{"job_id": "A5_S4", "arm": "A5", "condition": "S4", "seed": 0},
             {"job_id": "A6", "arm": "A6", "condition": None, "seed": 0}]
    for j in jobs:
        j["cost"] = COST[j["arm"]]
    return sorted(jobs, key=lambda j: -j["cost"])


def preflight(package, out, python):
    from intentcot.round3.llm.run import verify_manifest
    from intentcot.round3.small import data as D
    problems = verify_manifest(package, package / "MANIFEST.sha256")
    code = ("import json, importlib.metadata as m\nprint(json.dumps({n: m.version(n) for n in %r}))" % list(EXPECTED_VERSIONS))
    versions = json.loads(subprocess.run([python, "-c", code], capture_output=True, text=True, check=True,
                                         env=dict(os.environ, CUDA_VISIBLE_DEVICES="")).stdout)
    problems += ["version %s=%s, expected %s" % (k, versions.get(k), v) for k, v in EXPECTED_VERSIONS.items()
                 if versions.get(k) != v]
    counts = {}
    for split in D.SPLITS:
        for c in D.CONDITIONS:
            n = len(D.load(package / "data", split, c)["label"])
            counts["%s/%s" % (split, c)] = n
            if n != EXPECTED_COUNTS[split]:
                problems.append("%s/%s has %d rows, preregistered %d" % (split, c, n, EXPECTED_COUNTS[split]))
    freeze = subprocess.run([python, "-m", "pip", "freeze"], capture_output=True, text=True).stdout
    (out / "env").mkdir(exist_ok=True)
    (out / "env" / "pip_freeze.txt").write_text(freeze, encoding="utf-8", newline="\n")
    report = {"versions": versions, "counts": counts, "problems": problems}
    (out / "preflight.json").write_text(json.dumps(report, indent=1) + "\n", encoding="utf-8", newline="\n")
    return problems


def _launcher(python, package, out):
    def launch(job, slot):
        jdir = out / "jobs" / job["job_id"]
        jdir.mkdir(parents=True, exist_ok=False)
        spec = dict(job, data_dir=str(package / "data"), out_dir=str(jdir), slot=slot)
        (jdir / "spec.json").write_text(json.dumps(spec, indent=1) + "\n", encoding="utf-8", newline="\n")
        env = dict(os.environ, CUDA_VISIBLE_DEVICES="", PYTHONPATH=str(package / "code"), OMP_NUM_THREADS="1",
                   MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", PYTHONDONTWRITEBYTECODE="1")
        return subprocess.Popen([python, "-m", "intentcot.round3.small.job", "--spec", str(jdir / "spec.json")],
                                env=env, cwd=str(jdir), stdout=(jdir / "stdout.log").open("w"),
                                stderr=(jdir / "stderr.log").open("w"), stdin=subprocess.DEVNULL)
    return launch


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--package", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--poll-seconds", type=float, default=15)
    args = ap.parse_args()
    if not 1 <= args.workers <= 24:
        sys.exit("workers must be 1..24 so the LLM jobs keep CPU headroom")
    package, out, python = Path(args.package).resolve(), Path(args.out).resolve(), sys.executable
    if out.exists() and not args.resume:
        sys.exit("output directory exists; use a new one or --resume: %s" % out)
    out.mkdir(parents=True, exist_ok=True)
    sys.path.insert(0, str(package / "code"))
    from intentcot.round3 import closed
    from intentcot.round3.llm.run import Scheduler, make_tar
    closed.enforce()
    problems = preflight(package, out, python)
    if problems:
        (out / "run_status.json").write_text(json.dumps({"state": "PREFLIGHT_FAILED", "problems": problems}) + "\n")
        print("PREFLIGHT_FAILED", *problems, sep="\n", flush=True)
        make_tar(out)
        sys.exit(2)
    jobs = plan_jobs()
    (out / "jobs_plan.json").write_text(json.dumps(jobs, indent=1) + "\n", encoding="utf-8", newline="\n")
    state = Scheduler(jobs, tuple(range(args.workers)), _launcher(python, package, out), out,
                      poll_seconds=args.poll_seconds, resume=args.resume).run()
    tar_path, digest = make_tar(out)
    print("RUN_%s %s\n%s  %s" % (state, out, digest, tar_path.name), flush=True)
    sys.exit(0 if state == "COMPLETED" else 1)


if __name__ == "__main__":
    main()
