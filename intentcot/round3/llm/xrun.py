"""Exploratory X1 / X2 runs (supplement_v1_addendum4) on dell GPU0-2 or asus GPU0.

    python -m intentcot.round3.llm.xrun --host dell|asus --package <pkg> --out <dir> [--gpus ...] [--resume]

The package's plan.json lists the jobs (train_score: train + per-epoch validation scores; a1_test: selected adapter
on the test prompts) and the base models with their expected SHA lists. Same checks and scheduler as package 1 / 2:
package manifest, model SHAs, library versions, GPU UUIDs and idle cards; a failed job stops new dispatches; the
result directory is packed into <out>.tar with FILES.sha256 (adapter weights are not copied).
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

from intentcot.round3.llm import run as RUN

UUIDS = {"dell": dict(RUN.EXPECTED_UUIDS), "asus": {0: "GPU-a5855d11-b59f-7393-0ed4-f262829341b5"}}
VERSIONS = {"dell": dict(RUN.EXPECTED_VERSIONS), "asus": dict(RUN.EXPECTED_VERSIONS, torch="2.5.1")}  # package metadata
TORCH_CUDA = {"dell": "12.1", "asus": "12.4"}
COUNTS = {"train": 11823, "validation": 2400, "test": 3537}
TRAIN_KINDS = ("train_score", "scratch_train_score")
MODULES = {"train_score": "intentcot.round3.llm.job", "a1_test": "intentcot.round3.llm.testjob",
           "scratch_train_score": "intentcot.round3.llm.xscratch", "scratch_test": "intentcot.round3.llm.xscratch",
           "s1_a1": "intentcot.round3.llm.s1a1job", "s1_a1_k0": "intentcot.round3.llm.s1a1job",
           "s2_gen": "intentcot.round3.llm.s2job", "s2_score": "intentcot.round3.llm.s2job"}


def module_for(kind):
    return MODULES[kind]


def model_dir(package, directory):
    """A model dir in plan.json is absolute on the host, or relative to the package (X3 ships config + tokenizer)."""
    return directory if str(directory).startswith("/") else str(Path(package) / directory)


def allowed(host):
    return tuple(sorted(UUIDS[host]))


def parse_gpus(host, text):
    try:
        gpus = tuple(int(x) for x in str(text).split(","))
    except ValueError:
        raise ValueError("bad gpu list %r" % text)
    if not gpus or len(set(gpus)) != len(gpus) or any(g not in UUIDS[host] for g in gpus):
        raise ValueError("gpus %r not allowed on %s (allowed %s)" % (text, host, allowed(host)))
    return gpus


def check_gpus(host, gpus, gpu_csv, apps_csv):
    rows = {}
    for line in gpu_csv.splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) >= 3 and parts[0].isdigit():
            rows[int(parts[0])] = parts
    busy = {}
    for line in apps_csv.splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) >= 2 and parts[0].startswith("GPU-"):
            busy.setdefault(parts[0], []).append(parts[1])
    problems = []
    for g in gpus:
        want = UUIDS[host][g]
        if g not in rows:
            problems.append("gpu %d not reported" % g)
        elif rows[g][1] != want:
            problems.append("gpu %d uuid %s is not %s" % (g, rows[g][1], want))
        elif want in busy:
            problems.append("gpu %d busy (pids %s)" % (g, ",".join(busy[want])))
        elif rows[g][2].split()[0].isdigit() and int(rows[g][2].split()[0]) > 1000:
            problems.append("gpu %d busy (%s used)" % (g, rows[g][2]))
    return problems


def env_problems(host, info):
    problems = ["version %s=%s, expected %s" % (k, info["versions"].get(k), v)
                for k, v in VERSIONS[host].items() if info["versions"].get(k) != v]
    if info.get("torch_cuda") != TORCH_CUDA[host] or not info.get("cuda_available"):
        problems.append("torch CUDA %s available=%s, expected %s" % (info.get("torch_cuda"), info.get("cuda_available"), TORCH_CUDA[host]))
    return problems


def _counts(package, jobs):
    from intentcot.round3.llm import data as D
    from intentcot.round3.llm import testjob as TJ
    data, stats = package / "data", {}
    for j in jobs:
        c = j["condition"]
        splits = ("train", "validation") if j["kind"] in TRAIN_KINDS else ("test",)
        for split in splits:
            key = "%s/%s" % (split, c)
            if key not in stats:
                rows = TJ.read_rows(TJ._find(data, TJ.prompt_stem(split, c)), "prompt")
                stats[key] = {"n": len(rows), "mean_chars": sum(len(r["prompt"]) for r in rows) / len(rows)}
    return stats


def preflight(host, package, plan, gpus, out, python):
    report = {"time": RUN._now(), "host": host, "package": str(package), "gpus": list(gpus)}
    problems = RUN.verify_manifest(package, package / "MANIFEST.sha256")
    for key, m in plan["models"].items():
        problems += ["%s: %s" % (key, p) for p in RUN.verify_model(model_dir(package, m["dir"]), package / m["expected"])]
    info, freeze = RUN._environment(python)
    (out / "env").mkdir(exist_ok=True)
    (out / "env" / "pip_freeze.txt").write_text(freeze, encoding="utf-8", newline="\n")
    report["environment"] = info
    problems += env_problems(host, info)
    gpu_csv, apps_csv = RUN._nvidia_smi()
    report["nvidia_smi"] = {"gpus": gpu_csv, "apps": apps_csv}
    problems += check_gpus(host, gpus, gpu_csv, apps_csv)
    stats = _counts(package, plan["jobs"])
    report["data"] = stats
    for key, v in stats.items():
        if v["n"] != COUNTS[key.split("/")[0]]:
            problems.append("%s has %d rows, expected %d" % (key, v["n"], COUNTS[key.split("/")[0]]))
    report["problems"] = problems
    RUN._write_json(out / "preflight.json", report)
    return problems


def _launcher(python, package, out, plan):
    def launch(job, gpu):
        jdir = out / "jobs" / job["job_id"]
        jdir.mkdir(parents=True, exist_ok=False)
        spec = dict(job, model_dir=model_dir(package, plan["models"][job["model"]]["dir"]), data_dir=str(package / "data"),
                    out_dir=str(jdir), device="cuda", gpu=gpu)
        spec.setdefault("epochs", RUN.EPOCHS)
        spec.setdefault("max_train", None)
        spec.setdefault("max_val", None)
        RUN._write_json(jdir / "spec.json", spec)
        module = module_for(job["kind"])
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu), PYTHONPATH=str(package / "code"), HF_HUB_OFFLINE="1",
                   TRANSFORMERS_OFFLINE="1", PYTHONDONTWRITEBYTECODE="1", TOKENIZERS_PARALLELISM="false")
        return subprocess.Popen([python, "-m", module, "--spec", str(jdir / "spec.json")], env=env, cwd=str(jdir),
                                stdout=(jdir / "stdout.log").open("w"), stderr=(jdir / "stderr.log").open("w"),
                                stdin=subprocess.DEVNULL)
    return launch


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--host", required=True, choices=sorted(UUIDS))
    ap.add_argument("--package", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--gpus")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--poll-seconds", type=float, default=30)
    args = ap.parse_args()
    gpus = parse_gpus(args.host, args.gpus or ",".join(map(str, allowed(args.host))))
    package, out, python = Path(args.package).resolve(), Path(args.out).resolve(), sys.executable
    if out.exists() and not args.resume:
        sys.exit("output directory exists; use a new one or --resume: %s" % out)
    out.mkdir(parents=True, exist_ok=True)
    plan = json.loads((package / "plan.json").read_text(encoding="utf-8"))
    if plan["host"] != args.host:
        sys.exit("package is for %s, not %s" % (plan["host"], args.host))
    problems = preflight(args.host, package, plan, gpus, out, python)
    if problems:
        RUN._write_json(out / "run_status.json", {"state": "PREFLIGHT_FAILED", "problems": problems, "updated": RUN._now()})
        print("PREFLIGHT_FAILED", *problems, sep="\n", flush=True)
        RUN.make_tar(out)
        sys.exit(2)
    jobs = sorted(plan["jobs"], key=lambda j: -j.get("cost", 0))
    RUN._write_json(out / "jobs_plan.json", jobs)
    state = RUN.Scheduler(jobs, gpus, _launcher(python, package, out, plan), out, poll_seconds=args.poll_seconds,
                          resume=args.resume).run()
    tar_path, digest = RUN.make_tar(out)
    print("%s %s\n%s  %s" % ("RUN_" + state, out, digest, tar_path.name), flush=True)
    sys.exit(0 if state == "COMPLETED" else 1)


if __name__ == "__main__":
    main()
