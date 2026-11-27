"""Exploratory X1 / X2 selection (supplement_v1_addendum4 section 3): per run, the validation epoch with the highest
macro-F1, ties to the earlier epoch (the selection_v1 functions); adapter path on the run host and its SHAs.

    python -m intentcot.round3.llm.xselect --exp X1|X2 --run-dir <returned run dir> --remote-dir <run dir on host> \
        --out runs/round3/selection/selection_x1_scale.json
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path

from intentcot.round3 import closed
from intentcot.round3 import select as SEL

ROOT = closed.ROOT


def check_remote_dir(remote_dir):
    """The run dir on the Linux host: an absolute POSIX path. Git Bash rewrites a leading /home/... argument into
    C:/Program Files/Git/home/..., which would put a wrong adapter path into the selection file."""
    r = str(remote_dir)
    if not r.startswith("/") or ":" in r or "\\" in r or r.endswith("/") or "//" in r:
        raise ValueError("remote dir %r is not an absolute POSIX path (in Git Bash set MSYS_NO_PATHCONV=1)" % r)
    return r


def repo_relative(path):
    return str(Path(path).resolve().relative_to(ROOT)).replace("\\", "/")


def select_runs(jobs_dir, job_ids, reference, remote_dir):
    remote_dir = check_remote_dir(remote_dir)
    out = {}
    for job in job_ids:
        rep = SEL.a1_job(Path(jobs_dir) / job, reference)
        rep["adapter_dir"] = "%s/jobs/%s/train/epoch_%d/adapter" % (remote_dir, job, rep["selected_epoch"])
        rep.pop("adapter_dir_on_dell", None)
        out[job] = rep
    return out


def main(argv=None):
    closed.enforce()
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp", required=True, choices=("X1", "X2"))
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--remote-dir", required=True)
    ap.add_argument("--host", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--supersedes", default=None, help="an earlier selection file this one replaces (same rule, corrected record)")
    ap.add_argument("--reason", default=None)
    args = ap.parse_args(argv)
    check_remote_dir(args.remote_dir)
    out = Path(args.out)
    if out.exists():
        raise SystemExit("%s exists" % out)
    run = Path(args.run_dir)
    checked = SEL.verify_files(run)
    status = json.loads((run / "run_status.json").read_text(encoding="utf-8"))
    if status["state"] != "COMPLETED" or status["failed"]:
        raise SystemExit("run not completed")
    reference = SEL.load_reference(SEL.REFERENCE)
    jobs = sorted(status["completed"])
    sel = select_runs(run / "jobs", jobs, reference, args.remote_dir)
    record = {"version": out.stem, "exploratory": True, "post_hoc": "designed after the test results (8248256)",
              "registration": "runs/round3/supplement/supplement_v1_addendum4.md", "time": datetime.now(timezone.utc).isoformat(),
              "code_commit": SEL._git_commit(), "host": args.host, "run_dir": repo_relative(run),
              "files_checked": checked, "files_sha256": SEL.sha256(run / "FILES.sha256"),
              "rule": "per run, the epoch with the highest validation macro-F1, ties to the earlier epoch (selection_v1 rule)",
              "test_scores_seen": False, "runs": sel}
    if args.supersedes:
        old = Path(args.supersedes)
        record["supersedes"] = {"file": repo_relative(old), "sha256": SEL.sha256(old), "reason": args.reason}
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(record, indent=1) + "\n", encoding="utf-8", newline="\n")
    reg = out.parent / "SHA256_x.json"
    entries = json.loads(reg.read_text(encoding="utf-8")) if reg.exists() else {}
    entries[out.name] = SEL.sha256(out)
    reg.write_text(json.dumps(entries, indent=1) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps({j: (r["selected_epoch"], round(r["validation_macro_f1"], 4)) for j, r in sel.items()}, indent=1))


if __name__ == "__main__":
    main()
