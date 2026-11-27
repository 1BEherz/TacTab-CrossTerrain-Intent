"""Exploratory X3 selection (supplement_v1_addendum5 section 4), validation only.

1. per lr x seed: the epoch with the highest validation macro-F1, ties to the earlier epoch; a run with no completed
   epoch counts 0;
2. the lr with the highest mean over the three seeds, ties to the smaller lr;
3. the three seeds at that lr are the X3 runs (weights path on dell + SHA). All nine runs are reported.

    MSYS_NO_PATHCONV=1 python -m intentcot.round3.llm.x3select --run-dir <returned run> --remote-dir <run dir on dell> \
        --out runs/round3/selection/selection_x3_scratch.json
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path

import numpy as np

from intentcot.round3 import closed
from intentcot.round3 import select as SEL
from intentcot.round3.llm import xscratch as X
from intentcot.round3.llm import xselect as XS

ROOT = closed.ROOT


def run_report(job, reference, exp="X3"):
    job = Path(job)
    status = json.loads((job / "status.json").read_text(encoding="utf-8"))
    weights = json.loads((job / "weights_sha256.json").read_text(encoding="utf-8"))
    epochs = {}
    for e in range(1, X.EXPS[exp]["epochs"] + 1):
        path = job / "scores" / ("epoch_%d.jsonl" % e)
        if path.is_file():
            epochs[e] = SEL._report(SEL._scored(path, reference), SEL._rel(path))
    if sorted(epochs) != list(range(1, len(epochs) + 1)) or set(map(str, epochs)) != set(weights):
        raise ValueError("%s: scored epochs %s do not match the saved weights %s" % (job, sorted(epochs), sorted(weights)))
    rep = {"diverged": bool(status.get("diverged")), "diverged_at": status.get("diverged_at"),
           "epochs_completed": len(epochs), "stopped_early": status.get("stopped_early"),
           "epochs": {str(e): {"macro_f1": v["macro_f1"], "per_class_f1": v["per_class_f1"], "source": v["source"]}
                      for e, v in epochs.items()}}
    if not epochs:
        return dict(rep, selected_epoch=None, validation_macro_f1=0.0, weights_sha256=None)
    order = sorted(epochs)
    pick = order[SEL.first_max([epochs[e]["macro_f1"] for e in order])]
    return dict(rep, selected_epoch=pick, validation_macro_f1=epochs[pick]["macro_f1"],
                per_class_f1=epochs[pick]["per_class_f1"], confusion=epochs[pick]["confusion"], n=epochs[pick]["n"],
                weights_sha256=weights[str(pick)])


def choose_lr(reports, exp="X3"):
    lrs = X.EXPS[exp]["lrs"]
    means = {X.lr_tag(lr): float(np.mean([reports[X.job_id(lr, s, exp)]["validation_macro_f1"] for s in X.SEEDS])) for lr in lrs}
    best = None
    for lr in lrs:  # ascending, strict improvement: ties go to the smaller lr
        if best is None or means[X.lr_tag(lr)] > means[X.lr_tag(best)]:
            best = lr
    return best, means


def main(argv=None):
    closed.enforce()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--exp", default="X3", choices=sorted(X.EXPS))
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--remote-dir", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)
    remote = XS.check_remote_dir(args.remote_dir)
    out = Path(args.out)
    if out.exists():
        raise SystemExit("%s exists" % out)
    run = Path(args.run_dir)
    checked = SEL.verify_files(run)
    status = json.loads((run / "run_status.json").read_text(encoding="utf-8"))
    if status["state"] != "COMPLETED" or status["failed"]:
        raise SystemExit("run not completed")
    reference = SEL.load_reference(SEL.REFERENCE)
    exp = args.exp
    reports = {X.job_id(lr, s, exp): run_report(run / "jobs" / X.job_id(lr, s, exp), reference, exp)
               for lr in X.EXPS[exp]["lrs"] for s in X.SEEDS}
    lr, means = choose_lr(reports, exp)
    selected = {}
    for s in X.SEEDS:
        j = X.job_id(lr, s, exp)
        r = reports[j]
        if r["selected_epoch"] is None:
            raise SystemExit("%s has no completed epoch; nothing to test" % j)
        selected[j] = {"seed": s, "lr": lr, "selected_epoch": r["selected_epoch"], "validation_macro_f1": r["validation_macro_f1"],
                       "epochs_completed": r["epochs_completed"], "stopped_early": r["stopped_early"],
                       "weights_path": "%s/jobs/%s/train/epoch_%d/model.safetensors" % (remote, j, r["selected_epoch"]),
                       "weights_sha256": r["weights_sha256"]}
    reg_info = {"X3": ("designed after the test results (8248256) and the X1 / X2 results (9fb1bd7)", "supplement_v1_addendum5.md"),
                "X4": ("designed after the X3 results (a3b90a8)", "supplement_v1_addendum6.md")}[exp]
    record = {"version": out.stem, "exp": exp, "exploratory": True, "post_hoc": reg_info[0],
              "registration": "runs/round3/supplement/" + reg_info[1], "time": datetime.now(timezone.utc).isoformat(),
              "code_commit": SEL._git_commit(), "host": "dell", "run_dir": XS.repo_relative(run),
              "files_checked": checked, "files_sha256": SEL.sha256(run / "FILES.sha256"),
              "rule": "per lr x seed the epoch with the highest validation macro-F1 (ties earlier, no completed epoch = 0); "
                      "the lr with the highest seed mean (ties smaller)",
              "test_scores_seen": False, "lr_seed_means": means, "selected_lr": lr, "selected": selected, "all_runs": reports}
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(record, indent=1) + "\n", encoding="utf-8", newline="\n")
    reg = out.parent / "SHA256_x.json"
    entries = json.loads(reg.read_text(encoding="utf-8")) if reg.exists() else {}
    entries[out.name] = SEL.sha256(out)
    reg.write_text(json.dumps(entries, indent=1) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps({"lr_seed_means": means, "selected_lr": lr,
                      "selected": {j: (v["selected_epoch"], round(v["validation_macro_f1"], 4)) for j, v in selected.items()}}, indent=1))


if __name__ == "__main__":
    main()
