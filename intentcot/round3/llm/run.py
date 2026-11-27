"""R3-03 entry point on dell (amendment A2): preflight, GPU0-2 scheduling, selftest, tar of the results.

    python -m intentcot.round3.llm.run --package PKG --model-dir MODEL --out OUT [--selftest] [--resume]

Preflight stops before any job when a package file, a model file, a library version, a GPU UUID, an
idle-GPU check or a sample count is wrong. Jobs run one per GPU (GPU0, GPU1, GPU2 only; GPU3 is never
used), longest first. After a failure no new job starts; running jobs finish and keep their files.
At the end OUT is packed into OUT.tar (adapters and optimizer states stay on dell; their SHA-256 are
inside) with OUT.tar.sha256 next to it.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tarfile
import time

ALLOWED_GPUS = (0, 1, 2)
EXPECTED_UUIDS = {0: "GPU-324f661f-3061-bf05-2d7d-ea80de5b671f",
                  1: "GPU-83725ded-37ae-ed6b-7ec6-c40d061dab04",
                  2: "GPU-eb5062fc-b9af-614e-ac5f-9533ab7e2293"}
EXPECTED_VERSIONS = {"torch": "2.5.1+cu121", "transformers": "4.57.6", "peft": "0.17.1", "accelerate": "1.10.1",
                     "tokenizers": "0.22.1", "huggingface_hub": "0.36.0", "safetensors": "0.8.0", "numpy": "1.26.4"}
EXPECTED_COUNTS = {"train": 11823, "validation": 2400}
EXCLUDE_FROM_TAR = ("adapter_model.safetensors", "resume_state.pt", "model.safetensors")
N_VAL = 2400
EPOCHS = 3


def _now():
    return datetime.now(timezone.utc).isoformat()


def _sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(1 << 22), b""):
            h.update(block)
    return h.hexdigest()


def _write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=1) + "\n", encoding="utf-8", newline="\n")


def parse_gpus(text):
    parts = [p.strip() for p in str(text).split(",")]
    if not parts or any(not p.isdigit() for p in parts):
        raise ValueError("GPU list must be digits separated by commas, got %r" % text)
    gpus = tuple(int(p) for p in parts)
    if len(set(gpus)) != len(gpus) or any(g not in ALLOWED_GPUS for g in gpus):
        raise ValueError("only GPU0, GPU1 and GPU2 may be used (amendment A2); got %r" % text)
    return gpus


def plan_jobs(n_train, mean_size, n_val=N_VAL):
    """n_train / mean_size per condition; cost is only used to order jobs and estimate time."""
    from intentcot.round3.llm.data import CONDITIONS, SEEDS
    jobs = [{"job_id": "A1_%s_s%d" % (c, s), "kind": "train_score", "condition": c, "seed": s,
             "cost": n_train[c] * mean_size[c] * EPOCHS} for c in CONDITIONS for s in SEEDS]
    jobs.append({"job_id": "A7_primary", "kind": "zero_shot", "condition": "primary", "seed": None,
                 "cost": n_val * mean_size["primary"] * 1.3})
    return sorted(jobs, key=lambda j: -j["cost"])


def estimate_makespan(costs, n_gpus):
    loads = [0.0] * n_gpus
    for cost in sorted(costs, reverse=True):
        i = loads.index(min(loads))
        loads[i] += cost
    return max(loads)


def write_manifest(root, manifest_path):
    root, manifest_path = Path(root), Path(manifest_path)
    lines = ["%s  %s" % (_sha(p), p.relative_to(root).as_posix()) for p in sorted(root.rglob("*"))
             if p.is_file() and p.resolve() != manifest_path.resolve()]
    manifest_path.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")


def verify_manifest(root, manifest_path):
    root, manifest_path = Path(root), Path(manifest_path)
    expected = {}
    for line in manifest_path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            digest, rel = line.split("  ", 1)
            expected[rel] = digest
    present = {p.relative_to(root).as_posix() for p in root.rglob("*")
               if p.is_file() and p.resolve() != manifest_path.resolve()}
    problems = ["missing %s" % rel for rel in sorted(set(expected) - present)]
    problems += ["extra %s" % rel for rel in sorted(present - set(expected))]
    problems += ["mismatch %s" % rel for rel in sorted(set(expected) & present) if _sha(root / rel) != expected[rel]]
    return problems


def verify_model(model_dir, expected_path):
    problems = []
    for line in Path(expected_path).read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        digest, name = line.split(None, 1)
        path = Path(model_dir) / name.lstrip("*")
        if not path.is_file():
            problems.append("model file missing %s" % name)
        elif _sha(path) != digest:
            problems.append("model file mismatch %s" % name)
    return problems


def check_gpus(gpus, gpu_csv, apps_csv):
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
        if g not in rows:
            problems.append("gpu %d not reported by nvidia-smi" % g)
            continue
        if rows[g][1] != EXPECTED_UUIDS[g]:
            problems.append("gpu %d uuid %s is not the recorded %s" % (g, rows[g][1], EXPECTED_UUIDS[g]))
        if EXPECTED_UUIDS[g] in busy:
            problems.append("gpu %d busy (pids %s)" % (g, ",".join(busy[EXPECTED_UUIDS[g]])))
        elif rows[g][2].split()[0].isdigit() and int(rows[g][2].split()[0]) > 1000:
            problems.append("gpu %d busy (%s MiB used)" % (g, rows[g][2]))
    return problems


class Scheduler:
    def __init__(self, jobs, gpus, launch, out_dir, poll_seconds=30, resume=False):
        self.jobs, self.gpus, self.launch = list(jobs), tuple(gpus), launch
        self.out, self.poll_seconds, self.resume = Path(out_dir), poll_seconds, resume
        self.completed, self.failed, self.skipped, self.running, self.pending = [], [], [], {}, []

    def _status(self, state):
        _write_json(self.out / "run_status.json", {
            "state": state, "updated": _now(), "gpus": list(self.gpus), "completed": self.completed,
            "failed": self.failed, "skipped_completed": self.skipped,
            "running": {str(g): j["job_id"] for g, (j, _) in self.running.items()},
            "not_started": [j["job_id"] for j in self.pending]})

    def _log(self, text):
        with (self.out / "scheduler.log").open("a", encoding="utf-8", newline="\n") as stream:
            stream.write("%s %s\n" % (_now(), text))

    def _done_before(self, job):
        path = self.out / "jobs" / job["job_id"] / "status.json"
        return self.resume and path.is_file() and json.loads(path.read_text(encoding="utf-8")).get("state") == "COMPLETED"

    def run(self):
        self.out.mkdir(parents=True, exist_ok=True)
        for job in self.jobs:
            (self.skipped if self._done_before(job) else self.pending).append(job if not self._done_before(job) else job["job_id"])
        free, stopping = list(self.gpus), False
        while self.pending or self.running:
            while not stopping and self.pending and free:
                gpu, job = free.pop(0), self.pending.pop(0)
                try:
                    self.running[gpu] = (job, self.launch(job, gpu))
                    self._log("start %s on gpu %d" % (job["job_id"], gpu))
                except Exception as error:
                    self.failed.append(job["job_id"])
                    self._log("launch failed %s on gpu %d: %s" % (job["job_id"], gpu, error))
                    free.append(gpu)
                    stopping = True
            self._status("STOPPING" if stopping else "RUNNING")
            for gpu, (job, handle) in list(self.running.items()):
                code = handle.poll()
                if code is None:
                    continue
                del self.running[gpu]
                free.append(gpu)
                free.sort()
                if code == 0:
                    self.completed.append(job["job_id"])
                    self._log("done %s" % job["job_id"])
                else:
                    self.failed.append(job["job_id"])
                    self._log("FAILED %s (exit %s); no new job will start" % (job["job_id"], code))
                    stopping = True
            if stopping and not self.running:
                break
            if self.running:
                time.sleep(self.poll_seconds)
        state = "FAILED" if self.failed else "COMPLETED"
        self._status(state)
        return state


def make_tar(out_dir):
    out = Path(out_dir)
    files = [p for p in sorted(out.rglob("*")) if p.is_file() and p.name not in EXCLUDE_FROM_TAR
             and p.name != "FILES.sha256"]
    listing = out / "FILES.sha256"
    listing.write_text("".join("%s  %s\n" % (_sha(p), p.relative_to(out).as_posix()) for p in files),
                       encoding="utf-8", newline="\n")
    tar_path = out.parent / (out.name + ".tar")
    with tarfile.open(tar_path, "w") as tf:
        for p in files + [listing]:
            tf.add(p, arcname="%s/%s" % (out.name, p.relative_to(out).as_posix()), recursive=False)
    digest = _sha(tar_path)
    Path(str(tar_path) + ".sha256").write_text("%s  %s\n" % (digest, tar_path.name), encoding="utf-8", newline="\n")
    return tar_path, digest


# ------------------------------------------------------------------ dell side

def _environment(python):
    code = ("import json, importlib.metadata as m, torch\n"
            "names = %r\n"
            "v = {n: m.version(n.replace('_', '-')) for n in names}\n"
            "print(json.dumps({'versions': v, 'torch_cuda': torch.version.cuda, 'cuda_available': torch.cuda.is_available()}))"
            % list(EXPECTED_VERSIONS))
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=",".join(str(g) for g in ALLOWED_GPUS))
    info = json.loads(subprocess.run([python, "-c", code], capture_output=True, text=True, env=env, check=True).stdout)
    freeze = subprocess.run([python, "-m", "pip", "freeze"], capture_output=True, text=True, env=env).stdout
    return info, freeze


def _nvidia_smi():
    gpu = subprocess.run(["nvidia-smi", "--query-gpu=index,uuid,memory.used", "--format=csv,noheader"],
                         capture_output=True, text=True, check=True).stdout
    apps = subprocess.run(["nvidia-smi", "--query-compute-apps=gpu_uuid,pid", "--format=csv,noheader"],
                          capture_output=True, text=True, check=True).stdout
    return gpu, apps


def _data_stats(data_dir):
    from intentcot.round3.llm import data as D
    stats = {}
    for split in D.SPLITS:
        for condition in D.CONDITIONS:
            rows = D.load_rows(D.prompt_file(data_dir, split, condition))
            stats["%s/%s" % (split, condition)] = {"n": len(rows), "mean_chars": sum(len(r["prompt"]) for r in rows) / len(rows)}
            if condition == "primary" and split == "validation":
                defs = D.load_rows(D.prompt_file(data_dir, split, condition), field="prompt_definitions")
                stats["validation/primary_definitions"] = {"n": len(defs), "mean_chars": sum(len(r["prompt_definitions"]) for r in defs) / len(defs)}
    return stats


def preflight(package, model_dir, gpus, out, python):
    report = {"time": _now(), "package": str(package), "model_dir": str(model_dir), "gpus": list(gpus)}
    problems = verify_manifest(package, package / "MANIFEST.sha256")
    problems += verify_model(model_dir, package / "model_expected.sha256")
    info, freeze = _environment(python)
    (out / "env").mkdir(exist_ok=True)
    (out / "env" / "pip_freeze.txt").write_text(freeze, encoding="utf-8", newline="\n")
    report["environment"] = info
    problems += ["version %s=%s, expected %s" % (k, info["versions"].get(k), v)
                 for k, v in EXPECTED_VERSIONS.items() if info["versions"].get(k) != v]
    if info["torch_cuda"] != "12.1" or not info["cuda_available"]:
        problems.append("torch CUDA %s available=%s" % (info["torch_cuda"], info["cuda_available"]))
    gpu_csv, apps_csv = _nvidia_smi()
    report["nvidia_smi"] = {"gpus": gpu_csv, "apps": apps_csv}
    problems += check_gpus(gpus, gpu_csv, apps_csv)
    stats = _data_stats(package / "data")
    report["data"] = stats
    for key, value in stats.items():
        split = key.split("/")[0]
        if value["n"] != EXPECTED_COUNTS[split]:
            problems.append("%s has %d rows, preregistered %d" % (key, value["n"], EXPECTED_COUNTS[split]))
    report["problems"] = problems
    _write_json(out / "preflight.json", report)
    return problems, stats


def _launcher(python, package, out, model_dir, overrides):
    def launch(job, gpu):
        jdir = out / "jobs" / job["job_id"]
        jdir.mkdir(parents=True, exist_ok=False)
        spec = {"job_id": job["job_id"], "kind": job["kind"], "condition": job["condition"], "seed": job["seed"],
                "model_dir": str(model_dir), "data_dir": str(package / "data"), "out_dir": str(jdir),
                "device": "cuda", "epochs": EPOCHS, "max_train": None, "max_val": None, "gpu": gpu}
        spec.update(overrides)
        _write_json(jdir / "spec.json", spec)
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu), PYTHONPATH=str(package / "code"),
                   HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", PYTHONDONTWRITEBYTECODE="1",
                   TOKENIZERS_PARALLELISM="false")
        return subprocess.Popen([python, "-m", "intentcot.round3.llm.job", "--spec", str(jdir / "spec.json")],
                                env=env, cwd=str(jdir), stdout=(jdir / "stdout.log").open("w"),
                                stderr=(jdir / "stderr.log").open("w"), stdin=subprocess.DEVNULL)
    return launch


def selftest_estimate(out, gpus, stats):
    rates = []
    for status_path in sorted((out / "jobs").glob("*/timing.json")):
        t = json.loads(status_path.read_text(encoding="utf-8"))
        rates.append({"job": status_path.parent.name, "train_tokens_per_s": t["train_tokens"] / t["train_seconds"],
                      "score_tokens_per_s": t["score_tokens"] / t["score_seconds"],
                      "train_chars_per_s": t["train_chars"] / t["train_seconds"],
                      "score_chars_per_s": t["score_chars"] / t["score_seconds"],
                      "load_seconds": t["load_seconds"], "peak_memory_gib": t.get("peak_memory_gib")})
    train_cps = sum(r["train_chars_per_s"] for r in rates) / len(rates)
    score_cps = sum(r["score_chars_per_s"] for r in rates) / len(rates)
    load = max(r["load_seconds"] for r in rates)
    hours = {}
    from intentcot.round3.llm.data import CONDITIONS, SEEDS
    for c in CONDITIONS:
        train = stats["train/%s" % c]["n"] * stats["train/%s" % c]["mean_chars"] * EPOCHS / train_cps
        score = stats["validation/%s" % c]["n"] * stats["validation/%s" % c]["mean_chars"] * EPOCHS / score_cps
        for s in SEEDS:
            hours["A1_%s_s%d" % (c, s)] = (load + train + score) / 3600
    d = stats["validation/primary_definitions"]
    hours["A7_primary"] = (load + d["n"] * d["mean_chars"] / score_cps) / 3600
    report = {"rates": rates, "job_hours": hours, "total_gpu_hours": sum(hours.values()),
              "estimated_wall_hours": estimate_makespan(list(hours.values()), len(gpus)), "gpus": list(gpus),
              "note": "from 16 training and 24 scoring samples per GPU; a rough estimate"}
    _write_json(out / "selftest_report.json", report)
    return report


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--package", required=True)
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--gpus", default="0,1,2")
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--poll-seconds", type=float, default=30)
    args = ap.parse_args()
    gpus = parse_gpus(args.gpus)
    package, out, python = Path(args.package).resolve(), Path(args.out).resolve(), sys.executable
    if out.exists() and not args.resume:
        sys.exit("output directory exists; use a new one or --resume: %s" % out)
    out.mkdir(parents=True, exist_ok=True)
    sys.path.insert(0, str(package / "code"))
    from intentcot.round3 import closed
    closed.enforce()
    problems, stats = preflight(package, Path(args.model_dir), gpus, out, python)
    if problems:
        _write_json(out / "run_status.json", {"state": "PREFLIGHT_FAILED", "problems": problems, "updated": _now()})
        print("PREFLIGHT_FAILED", *problems, sep="\n", flush=True)
        make_tar(out)
        sys.exit(2)
    if args.selftest:
        jobs = [{"job_id": "selftest_gpu%d" % g, "kind": "train_score", "condition": "primary", "seed": 0, "cost": 1}
                for g in gpus]
        overrides = {"epochs": 1, "max_train": 16, "max_val": 24}
    else:
        n_train = {c: stats["train/%s" % c]["n"] for c in ("primary", "S5", "S4")}
        size = {c: stats["train/%s" % c]["mean_chars"] for c in ("primary", "S5", "S4")}
        jobs, overrides = plan_jobs(n_train, size), {}
    _write_json(out / "jobs_plan.json", jobs)
    state = Scheduler(jobs, gpus, _launcher(python, package, out, Path(args.model_dir), overrides), out,
                      poll_seconds=args.poll_seconds, resume=args.resume).run()
    if args.selftest and state == "COMPLETED":
        report = selftest_estimate(out, gpus, stats)
        print(json.dumps({k: report[k] for k in ("total_gpu_hours", "estimated_wall_hours")}), flush=True)
    tar_path, digest = make_tar(out)
    print("%s %s\n%s  %s" % ("RUN_" + state, out, digest, tar_path.name), flush=True)
    sys.exit(0 if state == "COMPLETED" else 1)


if __name__ == "__main__":
    main()
