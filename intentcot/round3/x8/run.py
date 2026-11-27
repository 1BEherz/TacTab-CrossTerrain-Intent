"""X8 training on the desktop RTX 5060 (supplement_v1_addendum10 section 2; implementation note section 6), and on the
two mu72 RTX 4090s for the jobs the desktop dispatcher had not started (implementation note supplement 2).

    python -m intentcot.round3.x8.run --out runs/round3/X8/train_gpu_01
    python -m intentcot.round3.x8.run --host mu72 --out runs/round3/X8/train_gpu_mu72_01

Run with .venv/x7. Preflight (feature SHAs against the R3-01 manifest, train / validation counts for both conditions,
library versions, mamba_ssm / causal_conv1d not importable from the environment, vendored blob ids and the stand-in
scan, CUDA and the GPU UUID) stops before any job. One GPU job at a time, X8-MS first; after a failure no new job
starts. OUT is packed into OUT.tar.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

from intentcot.round3 import closed
from intentcot.round3.x7 import run as XR7

ROOT = closed.ROOT
DATA = XR7.DATA
MANIFEST = XR7.MANIFEST
FILES = XR7.FILES
EXPECTED_COUNTS = XR7.EXPECTED_COUNTS
SEEDS = (0, 1, 2)
CONDITIONS = ("primary", "S4")
ORDER = ("X8-MS", "X8-TS")
EXPECTED_VERSIONS = dict(XR7.EXPECTED_VERSIONS, einops="0.8.2")
MUST_BE_ABSENT = ("mamba_ssm", "causal_conv1d")
GPU_UUID = "688f9602-de99-fa39-bc78-e8b36db058df"
# supplement 2: mu72 (system torch 2.6.0+cu118, only recorded; the other packages pinned as for X7-PF), both GPUs
MU72_EXPECTED_VERSIONS = {"numpy": "2.2.5", "scipy": "1.15.3", "scikit-learn": "1.5.2", "threadpoolctl": "3.7.0",
                          "einops": "0.8.2"}
MU72_GPUS = ("0", "1")
MU72_GPU_NAME = "NVIDIA GeForce RTX 4090"
MU72_JOBS = ("X8-MS_S4_s1", "X8-MS_S4_s2") + tuple("X8-TS_%s_s%d" % (c, s) for c in CONDITIONS for s in SEEDS)


def plan_jobs(host="desktop"):
    jobs = [{"job_id": "%s_%s_s%d" % (m, c, s), "model": m, "condition": c, "seed": s, "queue": "gpu"}
            for m in ORDER for c in CONDITIONS for s in SEEDS]
    if host == "mu72":
        jobs = [dict(j, queue="gpu_mu72") for j in jobs if j["job_id"] in MU72_JOBS]
    return jobs


def visible(host, slot):
    """CUDA_VISIBLE_DEVICES of a job: the desktop GPU, or mu72 GPU slot mod 2 (several jobs per GPU)."""
    return "0" if host == "desktop" else MU72_GPUS[slot % len(MU72_GPUS)]


def preflight(out, python, host="desktop"):
    from intentcot.round3.small import data as D
    from intentcot.round3.x8 import vendor_loader as VL
    problems = []
    registered = json.loads(MANIFEST.read_text(encoding="utf-8"))["files_sha256"]
    shas = {}
    for name in FILES:
        shas[name] = XR7._sha(DATA / name)
        if shas[name] != registered.get(name):
            problems.append("feature file %s SHA differs from the R3-01 manifest" % name)
    counts = {"%s_%s" % (s, c): int(len(D.load(DATA, s, c)["label"])) for s in D.SPLITS for c in CONDITIONS}
    problems += ["%s has %d rows, expected %d" % (k, n, EXPECTED_COUNTS[k.split("_")[0]]) for k, n in counts.items()
                 if n != EXPECTED_COUNTS[k.split("_")[0]]]
    problems += VL.check_blobs()
    expected = EXPECTED_VERSIONS if host == "desktop" else MU72_EXPECTED_VERSIONS
    code = ("import json, importlib.metadata as m, importlib.util as u, torch\n"
            "cuda = torch.cuda.is_available()\n"
            "ps = [torch.cuda.get_device_properties(i) for i in range(torch.cuda.device_count())] if cuda else []\n"
            "print(json.dumps({'versions': {n: m.version(n) for n in %r}, 'torch': torch.__version__, 'cuda': cuda,"
            " 'gpus': [p.name for p in ps], 'gpu_uuids': [str(p.uuid) for p in ps],"
            " 'present': {n: u.find_spec(n) is not None for n in %r}}))" % (sorted(expected), MUST_BE_ABSENT))
    env = dict(os.environ, PYTHONPATH=str(ROOT), CUDA_VISIBLE_DEVICES="0" if host == "desktop" else ",".join(MU72_GPUS))
    r = subprocess.run([python, "-c", code], capture_output=True, text=True, cwd=str(ROOT), env=env)
    info = json.loads(r.stdout) if r.returncode == 0 else None
    if info is None:
        problems.append("environment check failed: %s" % r.stderr.strip().splitlines()[-1:])
    else:
        problems += ["%s is %s, expected %s" % (n, info["versions"][n], v) for n, v in expected.items()
                     if info["versions"][n] != v]
        problems += ["%s is importable from the environment" % n for n, here in info["present"].items() if here]
        if not info["cuda"]:
            problems.append("CUDA not available")
        elif host == "desktop" and info["gpu_uuids"] != [GPU_UUID]:
            problems.append("GPUs are %s (%s), expected the desktop RTX 5060 %s" % (info["gpus"], info["gpu_uuids"], GPU_UUID))
        elif host == "mu72" and info["gpus"] != [MU72_GPU_NAME] * len(MU72_GPUS):
            problems.append("GPUs are %s, expected %d x %s" % (info["gpus"], len(MU72_GPUS), MU72_GPU_NAME))
    freeze = subprocess.run([python, "-m", "pip", "freeze"], capture_output=True, text=True, cwd=str(ROOT)).stdout
    (out / "pip_freeze.txt").write_text(freeze, encoding="utf-8", newline="\n")
    report = {"queue": "gpu" if host == "desktop" else "gpu_mu72", "host": host, "feature_sha256": shas, "counts": counts, "environment": info, "python": sys.version,
              "interpreter": python, "problems": problems}
    (out / "preflight.json").write_text(json.dumps(report, indent=1) + "\n", encoding="utf-8", newline="\n")
    return problems


def _launcher(python, out, host="desktop"):
    def launch(job, slot):
        jdir = out / "jobs" / job["job_id"]
        jdir.mkdir(parents=True, exist_ok=False)
        spec = dict(job, data_dir=str(DATA), out_dir=str(jdir), slot=slot)
        (jdir / "spec.json").write_text(json.dumps(spec, indent=1) + "\n", encoding="utf-8", newline="\n")
        env = dict(os.environ, PYTHONPATH=str(ROOT), OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1",
                   PYTHONDONTWRITEBYTECODE="1", HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1",
                   CUDA_VISIBLE_DEVICES=visible(host, slot), CUBLAS_WORKSPACE_CONFIG=":4096:8")
        return subprocess.Popen([python, "-m", "intentcot.round3.x8.job", "--spec", str(jdir / "spec.json")],
                                env=env, cwd=str(ROOT), stdout=(jdir / "stdout.log").open("w"),
                                stderr=(jdir / "stderr.log").open("w"), stdin=subprocess.DEVNULL)
    return launch


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True)
    ap.add_argument("--host", choices=("desktop", "mu72"), default="desktop")
    ap.add_argument("--poll-seconds", type=float, default=30)
    args = ap.parse_args(argv)
    out, python = Path(args.out).resolve(), sys.executable
    if out.exists():
        sys.exit("output directory exists; use a new one: %s" % out)
    out.mkdir(parents=True)
    closed.enforce()
    from intentcot.round3.llm.run import Scheduler, make_tar
    problems = preflight(out, python, args.host)
    if problems:
        (out / "run_status.json").write_text(json.dumps({"state": "PREFLIGHT_FAILED", "problems": problems}) + "\n")
        print("PREFLIGHT_FAILED", *problems, sep="\n", flush=True)
        sys.exit(2)
    jobs = plan_jobs(args.host)
    (out / "jobs_plan.json").write_text(json.dumps(jobs, indent=1) + "\n", encoding="utf-8", newline="\n")
    slots = (0,) if args.host == "desktop" else tuple(range(len(jobs)))
    state = Scheduler(jobs, slots, _launcher(python, out, args.host), out, poll_seconds=args.poll_seconds).run()
    tar_path, digest = make_tar(out)
    print("RUN_%s %s\n%s  %s" % (state, out, digest, tar_path.name), flush=True)
    sys.exit(0 if state == "COMPLETED" else 1)


if __name__ == "__main__":
    main()
