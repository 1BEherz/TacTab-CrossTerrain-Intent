"""X7 training on the desktop (supplement_v1_addendum9 section 2; implementation note section 10).

    python -m intentcot.round3.x7.run --queue cpu --out runs/round3/X7/train_cpu_01 [--workers 4]
    python -m intentcot.round3.x7.run --queue gpu --out runs/round3/X7/train_gpu_01 [--workers 1]

Run with .venv/x7. Preflight (feature SHAs against the R3-01 manifest, train / validation counts for both conditions,
library versions, GPT-2 and TabPFN checkpoint SHAs, vendored blob ids) stops before any job. Jobs run as separate
processes, longest first; after a failure no new job starts. OUT is packed into OUT.tar.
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
CONDITIONS = ("primary", "S4")
# longest first within a queue; "gpu" is the desktop RTX 5060, "pf" is mu72 GPU 0 (implementation note supplement 3)
QUEUES = {"cpu": ("X7-TN", "X7-MT", "X7-GR", "X7-GM"), "gpu": ("X7-OF",), "pf": ("X7-PF",),
          "cpu_mu72": ("X7-TN", "X7-MT", "X7-GR", "X7-GM")}
GPU_QUEUES = ("gpu", "pf")
# "-1" hides every GPU from CPU jobs (on Windows an empty environment variable is removed, so "" would not hide them)
VISIBLE = {"cpu": "-1", "gpu": "0", "pf": "0", "cpu_mu72": "-1"}
# implementation note supplement 4: the cpu-queue jobs the desktop dispatcher of train_cpu_02 had not started when it was
# stopped (2026-11-17), run on the mu72 CPU, one single-threaded process each, all in parallel
MU72_CPU_JOBS = ("X7-MT_S4_s1", "X7-MT_S4_s2") + tuple("X7-%s_%s_s%d" % (m, c, s) for m in ("GR", "GM")
                                                       for c in ("primary", "S4") for s in (0, 1, 2))
EXPECTED_VERSIONS = {"numpy": "2.2.5", "scipy": "1.15.3", "torch": "2.11.0+cu128", "scikit-learn": "1.5.2",
                     "transformers": "4.57.6", "tabpfn": "10.0.0", "threadpoolctl": "3.7.0"}
# mu72 (supplement 3): system torch 2.6.0+cu118, only recorded; the packages TabPFN computes with are pinned
PF_EXPECTED_VERSIONS = {"numpy": "2.2.5", "scipy": "1.15.3", "scikit-learn": "1.5.2", "tabpfn": "10.0.0",
                        "threadpoolctl": "3.7.0"}


def plan_jobs(queue):
    order = QUEUES[queue]
    jobs = [{"job_id": "%s_%s_s%d" % (m, c, s), "model": m, "condition": c, "seed": s, "queue": queue}
            for m in order for c in CONDITIONS for s in SEEDS]
    if queue == "cpu_mu72":
        jobs = [j for j in jobs if j["job_id"] in MU72_CPU_JOBS]
    return jobs


def _sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def preflight(out, python, queue):
    from intentcot.round3.small import data as D
    from intentcot.round3.x7 import models as XM
    from intentcot.round3.x7 import pfn
    from intentcot.round3.x7 import vendor_loader as VL
    problems = []
    registered = json.loads(MANIFEST.read_text(encoding="utf-8"))["files_sha256"]
    shas = {}
    for name in FILES:
        shas[name] = _sha(DATA / name)
        if shas[name] != registered.get(name):
            problems.append("feature file %s SHA differs from the R3-01 manifest" % name)
    counts = {"%s_%s" % (s, c): int(len(D.load(DATA, s, c)["label"])) for s in D.SPLITS for c in CONDITIONS}
    problems += ["%s has %d rows, expected %d" % (k, n, EXPECTED_COUNTS[k.split("_")[0]]) for k, n in counts.items()
                 if n != EXPECTED_COUNTS[k.split("_")[0]]]
    problems += VL.check_blobs()
    if queue == "gpu":
        problems += XM.check_gpt2_files()
    if queue == "pf":
        problems += pfn.check_checkpoint()
    expected = PF_EXPECTED_VERSIONS if queue in ("pf", "cpu_mu72") else EXPECTED_VERSIONS
    code = ("import json, importlib.metadata as m, torch\n"
            "cuda = torch.cuda.is_available()\n"
            "print(json.dumps({'versions': {n: m.version(n) for n in %r}, 'torch': torch.__version__, 'cuda': cuda,"
            " 'gpu': torch.cuda.get_device_name(0) if %r and cuda else None}))" % (sorted(expected), queue in GPU_QUEUES))
    env = dict(os.environ, PYTHONPATH=str(ROOT), CUDA_VISIBLE_DEVICES=VISIBLE[queue])
    r = subprocess.run([python, "-c", code], capture_output=True, text=True, cwd=str(ROOT), env=env)
    info = json.loads(r.stdout) if r.returncode == 0 else None
    if info is None:
        problems.append("library version check failed: %s" % r.stderr.strip().splitlines()[-1:])
    else:
        problems += ["%s is %s, expected %s" % (n, info["versions"][n], v) for n, v in expected.items()
                     if info["versions"][n] != v]
        if queue in GPU_QUEUES and not info["cuda"]:
            problems.append("CUDA not available for the GPU queue")
    freeze = subprocess.run([python, "-m", "pip", "freeze"], capture_output=True, text=True, cwd=str(ROOT)).stdout
    (out / "pip_freeze.txt").write_text(freeze, encoding="utf-8", newline="\n")
    report = {"queue": queue, "feature_sha256": shas, "counts": counts, "environment": info, "python": sys.version,
              "interpreter": python, "problems": problems}
    (out / "preflight.json").write_text(json.dumps(report, indent=1) + "\n", encoding="utf-8", newline="\n")
    return problems


def _launcher(python, out, queue):
    def launch(job, slot):
        jdir = out / "jobs" / job["job_id"]
        jdir.mkdir(parents=True, exist_ok=False)
        spec = dict(job, data_dir=str(DATA), out_dir=str(jdir), slot=slot)
        (jdir / "spec.json").write_text(json.dumps(spec, indent=1) + "\n", encoding="utf-8", newline="\n")
        env = dict(os.environ, PYTHONPATH=str(ROOT), OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1",
                   PYTHONDONTWRITEBYTECODE="1", HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1",
                   CUDA_VISIBLE_DEVICES=VISIBLE[queue])
        if queue in GPU_QUEUES:
            env["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
        return subprocess.Popen([python, "-m", "intentcot.round3.x7.job", "--spec", str(jdir / "spec.json")],
                                env=env, cwd=str(ROOT), stdout=(jdir / "stdout.log").open("w"),
                                stderr=(jdir / "stderr.log").open("w"), stdin=subprocess.DEVNULL)
    return launch


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--queue", choices=sorted(QUEUES), required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=None)
    ap.add_argument("--poll-seconds", type=float, default=30)
    args = ap.parse_args(argv)
    workers = args.workers or {"cpu": 4, "cpu_mu72": len(MU72_CPU_JOBS)}.get(args.queue, 1)
    if args.queue in GPU_QUEUES and workers != 1:
        sys.exit("the GPU queue runs one job at a time")
    out, python = Path(args.out).resolve(), sys.executable
    if out.exists():
        sys.exit("output directory exists; use a new one: %s" % out)
    out.mkdir(parents=True)
    closed.enforce()
    from intentcot.round3.llm.run import Scheduler, make_tar
    problems = preflight(out, python, args.queue)
    if problems:
        (out / "run_status.json").write_text(json.dumps({"state": "PREFLIGHT_FAILED", "problems": problems}) + "\n")
        print("PREFLIGHT_FAILED", *problems, sep="\n", flush=True)
        sys.exit(2)
    jobs = plan_jobs(args.queue)
    (out / "jobs_plan.json").write_text(json.dumps(jobs, indent=1) + "\n", encoding="utf-8", newline="\n")
    state = Scheduler(jobs, tuple(range(workers)), _launcher(python, out, args.queue), out,
                      poll_seconds=args.poll_seconds).run()
    tar_path, digest = make_tar(out)
    print("RUN_%s %s\n%s  %s" % (state, out, digest, tar_path.name), flush=True)
    sys.exit(0 if state == "COMPLETED" else 1)


if __name__ == "__main__":
    main()
