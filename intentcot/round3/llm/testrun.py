"""R3-05 package-2 run on dell GPU0-2 (amendment A2; supplement_v1_addendum3): 9 selected A1 adapters + A7.

    python -m intentcot.round3.llm.testrun --package <pkg2> --model-dir <model> --out <dir> [--gpus 0,1,2]

Reuses the package-1 checks and scheduler (intentcot/round3/llm/run.py): package manifest, base-model SHAs, library
versions, GPU UUIDs and idle cards, then one job per GPU; a failed job stops new dispatches. The result directory
is packed into <out>.tar with FILES.sha256 (adapters are never copied).
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

from intentcot.round3.llm import run as RUN

DELL_FORMAL = "/home/user/redblue_round3_llm_20261031/formal_01"
CONDITIONS = ("primary", "S4", "S5")
SEEDS = (0, 1, 2)


def adapters_from_selection(selection):
    out = {}
    for c in CONDITIONS:
        for s in SEEDS:
            run = selection["runs"]["A1"][c][str(s)]
            job = "A1_%s_s%d" % (c, s)
            out[job] = {"condition": c, "seed": s, "epoch": int(run["selected_epoch"]),
                        "adapter_dir": "%s/jobs/%s/train/epoch_%d/adapter" % (DELL_FORMAL, job, run["selected_epoch"]),
                        "adapter_sha256": dict(run["adapter_sha256"])}
            if run["adapter_dir_on_dell"] != out[job]["adapter_dir"]:
                raise ValueError("selection_v1 adapter path differs for %s" % job)
    return out


def plan_jobs(adapters, mean_chars, n_test, n_shift):
    jobs = []
    for job, a in adapters.items():
        n = n_test + (n_shift if a["condition"] == "primary" else 0)
        jobs.append({"job_id": job, "kind": "a1_test", "condition": a["condition"], "seed": a["seed"],
                     "adapter_dir": a["adapter_dir"], "adapter_sha256": a["adapter_sha256"],
                     "cost": n * mean_chars[a["condition"]]})
    jobs.append({"job_id": "A7_primary", "kind": "a7_test", "condition": "primary", "seed": None, "adapter_dir": None,
                 "adapter_sha256": None, "cost": (n_test + n_shift) * mean_chars["primary"] * 1.45})
    return sorted(jobs, key=lambda j: -j["cost"])


def _counts(package):
    from intentcot.round3.llm import testjob as TJ
    data = package / "data"
    stats = {}
    for c in CONDITIONS:
        rows = TJ.read_rows(TJ._find(data, TJ.prompt_stem("test", c)), "prompt")
        stats["test/" + c] = {"n": len(rows), "mean_chars": sum(len(r["prompt"]) for r in rows) / len(rows)}
    n_shift = 0
    for sh in TJ.SHIFTS:
        n_shift += len(TJ.read_rows(TJ._find(data, "shift_%s_full_T16_prompts.jsonl" % sh), "prompt_definitions"))
    stats["shift"] = {"n": n_shift}
    return stats


def preflight(package, model_dir, gpus, out, python, expected):
    report = {"time": RUN._now(), "package": str(package), "model_dir": str(model_dir), "gpus": list(gpus)}
    problems = RUN.verify_manifest(package, package / "MANIFEST.sha256")
    problems += RUN.verify_model(model_dir, package / "model_expected.sha256")
    info, freeze = RUN._environment(python)
    (out / "env").mkdir(exist_ok=True)
    (out / "env" / "pip_freeze.txt").write_text(freeze, encoding="utf-8", newline="\n")
    report["environment"] = info
    problems += ["version %s=%s, expected %s" % (k, info["versions"].get(k), v)
                 for k, v in RUN.EXPECTED_VERSIONS.items() if info["versions"].get(k) != v]
    gpu_csv, apps_csv = RUN._nvidia_smi()
    report["nvidia_smi"] = {"gpus": gpu_csv, "apps": apps_csv}
    problems += RUN.check_gpus(gpus, gpu_csv, apps_csv)
    stats = _counts(package)
    report["data"] = stats
    for c in CONDITIONS:
        if stats["test/" + c]["n"] != expected["test"]:
            problems.append("test/%s has %d rows, preregistered %d" % (c, stats["test/" + c]["n"], expected["test"]))
    if stats["shift"]["n"] != expected["shift"]:
        problems.append("shift prompts %d, expected %d" % (stats["shift"]["n"], expected["shift"]))
    report["problems"] = problems
    RUN._write_json(out / "preflight.json", report)
    return problems, stats


def _launcher(python, package, out, model_dir):
    def launch(job, gpu):
        jdir = out / "jobs" / job["job_id"]
        jdir.mkdir(parents=True, exist_ok=False)
        spec = {k: job[k] for k in ("job_id", "kind", "condition", "seed", "adapter_dir", "adapter_sha256")}
        spec.update(model_dir=str(model_dir), data_dir=str(package / "data"), out_dir=str(jdir), device="cuda", gpu=gpu)
        RUN._write_json(jdir / "spec.json", spec)
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu), PYTHONPATH=str(package / "code"), HF_HUB_OFFLINE="1",
                   TRANSFORMERS_OFFLINE="1", PYTHONDONTWRITEBYTECODE="1", TOKENIZERS_PARALLELISM="false")
        return subprocess.Popen([python, "-m", "intentcot.round3.llm.testjob", "--spec", str(jdir / "spec.json")],
                                env=env, cwd=str(jdir), stdout=(jdir / "stdout.log").open("w"),
                                stderr=(jdir / "stderr.log").open("w"), stdin=subprocess.DEVNULL)
    return launch


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--package", required=True)
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--gpus", default="0,1,2")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--poll-seconds", type=float, default=30)
    args = ap.parse_args()
    gpus = RUN.parse_gpus(args.gpus)
    package, out, python = Path(args.package).resolve(), Path(args.out).resolve(), sys.executable
    if out.exists() and not args.resume:
        sys.exit("output directory exists; use a new one or --resume: %s" % out)
    out.mkdir(parents=True, exist_ok=True)
    plan = json.loads((package / "plan.json").read_text(encoding="utf-8"))
    problems, stats = preflight(package, Path(args.model_dir), gpus, out, python, plan["expected"])
    if problems:
        RUN._write_json(out / "run_status.json", {"state": "PREFLIGHT_FAILED", "problems": problems, "updated": RUN._now()})
        print("PREFLIGHT_FAILED", *problems, sep="\n", flush=True)
        RUN.make_tar(out)
        sys.exit(2)
    mean = {c: stats["test/" + c]["mean_chars"] for c in CONDITIONS}
    jobs = plan_jobs(plan["adapters"], mean, plan["expected"]["test"], plan["expected"]["shift"])
    RUN._write_json(out / "jobs_plan.json", jobs)
    state = RUN.Scheduler(jobs, gpus, _launcher(python, package, out, Path(args.model_dir)), out,
                          poll_seconds=args.poll_seconds, resume=args.resume).run()
    tar_path, digest = RUN.make_tar(out)
    print("%s %s\n%s  %s" % ("RUN_" + state, out, digest, tar_path.name), flush=True)
    sys.exit(0 if state == "COMPLETED" else 1)


if __name__ == "__main__":
    main()
