"""X1 test scoring on the desktop GPU (supplement_v1_addendum4; asus GPU0 was taken by other users after training).

    python -m intentcot.round3.llm.xlocal --package <X1 test package dir> --adapters <local adapter copies> --out <dir>

Same test job as on dell / asus (testjob.run_job): the selected adapter is SHA-checked against the committed
selection file, then 48 validation rows are re-scored and compared with the stored asus scores before the test
prompts are scored. Models are the registered revisions, SHA-checked. One job at a time on cuda:0.
"""
from __future__ import annotations

import argparse
import copy
from datetime import datetime, timezone
import json
from pathlib import Path
import platform

from intentcot.round3.llm import run as RUN

MODELS_LOCAL = {"0.5B": Path("C:/Users/user/models/Qwen2.5-0.5B-Instruct"),
                "1.5B": Path("C:/Users/user/models/Qwen2.5-1.5B-Instruct")}


def localize(plan, adapters_root, models):
    out = copy.deepcopy(plan)
    out["host"] = "desktop"
    for key in out["models"]:
        out["models"][key]["dir"] = str(models[key])
    for j in out["jobs"]:
        j["remote_adapter_dir"] = j["adapter_dir"]
        j["adapter_dir"] = str(Path(adapters_root) / j["job_id"])
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--package", required=True)
    ap.add_argument("--adapters", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    import torch
    from intentcot.round3.llm import testjob as TJ
    package, out = Path(args.package).resolve(), Path(args.out).resolve()
    if out.exists():
        raise SystemExit("output exists: %s" % out)
    problems = RUN.verify_manifest(package, package / "MANIFEST.sha256")
    plan = localize(json.loads((package / "plan.json").read_text(encoding="utf-8")), args.adapters, MODELS_LOCAL)
    for key, m in plan["models"].items():
        problems += ["%s: %s" % (key, p) for p in RUN.verify_model(m["dir"], package / m["expected"])]
    if problems:
        raise SystemExit("PREFLIGHT_FAILED %s" % problems)
    out.mkdir(parents=True)
    import importlib.metadata as md
    env = {"host": platform.node(), "gpu": torch.cuda.get_device_name(0), "torch": torch.__version__,
           "torch_cuda": torch.version.cuda, **{n: md.version(n) for n in ("transformers", "peft", "accelerate", "tokenizers", "numpy")}}
    RUN._write_json(out / "preflight.json", {"time": RUN._now(), "environment": env, "plan": plan, "problems": []})
    completed, failed = [], []
    for job in sorted(plan["jobs"], key=lambda j: -j.get("cost", 0)):
        jdir = out / "jobs" / job["job_id"]
        spec = dict(job, model_dir=plan["models"][job["model"]]["dir"], data_dir=str(package / "data"), out_dir=str(jdir),
                    device="cuda", gpu=0)
        jdir.mkdir(parents=True)
        RUN._write_json(jdir / "spec.json", spec)
        status = TJ.run_job(spec)
        (completed if status["state"] == "COMPLETED" else failed).append(job["job_id"])
        print(json.dumps({"job": job["job_id"], "state": status["state"], "valcheck": status.get("valcheck")}), flush=True)
        RUN._write_json(out / "run_status.json", {"state": "RUNNING", "updated": RUN._now(), "completed": completed,
                                                  "failed": failed})
        if failed:
            break
    RUN._write_json(out / "run_status.json", {"state": "FAILED" if failed else "COMPLETED", "updated": RUN._now(),
                                              "completed": completed, "failed": failed, "host": "desktop"})
    tar_path, digest = RUN.make_tar(out)
    print("RUN_%s %s %s" % ("FAILED" if failed else "COMPLETED", out, digest), flush=True)


if __name__ == "__main__":
    main()
