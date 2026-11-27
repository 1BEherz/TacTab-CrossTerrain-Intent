"""Close a run whose dispatcher was stopped (X7 implementation note supplement 4, X8 implementation note supplement 2).

    python -m intentcot.round3.x7.close_run --run runs/round3/X7/train_cpu_02 --authorization <yaml>

The scheduler's last run_status.json is left as it was. After every job the dispatcher started has ended (status.json
COMPLETED or FAILED, never RUNNING), this writes run_closed.json (state DISPATCH_STOPPED; completed, failed and
not-started jobs from jobs_plan.json) and packs the run as <run>.tar with FILES.sha256 (llm.run.make_tar). Selection
reads a closed run like a completed one: its completed jobs only, none failed.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path

from intentcot.round3 import closed

STATE = "DISPATCH_STOPPED"


def job_states(run):
    run = Path(run)
    states = {}
    for jdir in sorted((run / "jobs").iterdir()):
        st = jdir / "status.json"
        states[jdir.name] = json.loads(st.read_text(encoding="utf-8"))["state"] if st.is_file() else "NO_STATUS"
    return states


def close(run, authorization):
    run = Path(run).resolve()
    if (run / "run_closed.json").exists():
        raise SystemExit("%s is already closed" % run)
    status = json.loads((run / "run_status.json").read_text(encoding="utf-8"))
    if status["state"] in ("COMPLETED", "FAILED"):
        raise SystemExit("%s ended normally (%s); nothing to close" % (run, status["state"]))
    states = job_states(run)
    unfinished = sorted(j for j, s in states.items() if s not in ("COMPLETED", "FAILED"))
    if unfinished:
        raise SystemExit("jobs still running or without a final status: %s" % unfinished)
    planned = [j["job_id"] for j in json.loads((run / "jobs_plan.json").read_text(encoding="utf-8"))]
    record = {"state": STATE, "closed": datetime.now(timezone.utc).isoformat(), "authorization": authorization,
              "last_scheduler_status": status,
              "completed": [j for j in planned if states.get(j) == "COMPLETED"],
              "failed": [j for j in planned if states.get(j) == "FAILED"],
              "not_started": [j for j in planned if j not in states]}
    if set(states) - set(planned):
        raise SystemExit("job directories not in jobs_plan.json: %s" % sorted(set(states) - set(planned)))
    (run / "run_closed.json").write_text(json.dumps(record, indent=1) + "\n", encoding="utf-8", newline="\n")
    from intentcot.round3.llm.run import make_tar
    tar_path, digest = make_tar(run)
    return record, tar_path, digest


def run_ok(run):
    """(usable, state) for selection: a normally completed run, or a closed run, in either case with no failed job."""
    run = Path(run)
    if (run / "run_closed.json").is_file():
        c = json.loads((run / "run_closed.json").read_text(encoding="utf-8"))
        return c["state"] == STATE and not c["failed"], c["state"]
    status = json.loads((run / "run_status.json").read_text(encoding="utf-8"))
    return status["state"] == "COMPLETED" and not status["failed"], status["state"]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", required=True)
    ap.add_argument("--authorization", required=True)
    args = ap.parse_args(argv)
    closed.enforce()
    record, tar_path, digest = close(args.run, args.authorization)
    print(json.dumps({k: record[k] for k in ("state", "completed", "failed", "not_started")}, indent=1))
    print("%s  %s" % (digest, tar_path.name))


if __name__ == "__main__":
    main()
