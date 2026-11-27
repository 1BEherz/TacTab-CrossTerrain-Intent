"""X10 table (supplement_v1_addendum12), after x10predict.

    python -m intentcot.round3.teststage.x10metrics
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import subprocess

from intentcot.round3 import closed
from intentcot.round3.teststage import metrics as MT
from intentcot.round3.teststage import x5metrics as X5M
from intentcot.round3.teststage import x6metrics as X6M
from intentcot.round3.teststage import x10predict as X10P
from intentcot.round3.teststage import y1 as Y

ROOT = closed.ROOT
SELECTION = ROOT / "runs/round3/selection/selection_x10.json"
PRED = ROOT / "runs/round3/X10/predictions"
PRED_MANIFEST = ROOT / "runs/round3/X10/predictions_manifest.json"
OUT = ROOT / "runs/round3/X10/x10_results.json"
MODELS = ("X10-MM", "X10-MN")
SETTINGS = X6M.SETTINGS
WHERE = X6M.WHERE
CONDITION = X6M.CONDITION
reading_vs = X6M.reading_vs


def _git_head():
    r = subprocess.run(["git", "-c", "safe.directory=%s" % ROOT.as_posix(), "rev-parse", "HEAD"],
                       cwd=ROOT, capture_output=True, text=True)
    return r.stdout.strip() if r.returncode == 0 else "unknown"


def differences(index, arms, B=MT.B):
    ar, ep = MT.units(index, "arena"), MT.units(index, "episode")
    W_ar, W_ep = MT.boot_weights(ar, B), MT.boot_weights(ep, B)
    out = {}
    for m in MODELS:
        for against in ("A1", "A4") + (("O1",) if "O1" in arms else ()):
            d_ar = MT.difference(index, arms[m], arms[against], ar, W_ar)
            d_ep = MT.difference(index, arms[m], arms[against], ep, W_ep)
            row = {"estimate": d_ar["estimate"], "arena_ci": d_ar["ci"], "episode_ci": d_ep["ci"], "B": d_ar["B"]}
            if against == "A1":
                row.update(arena_reading=X5M.a1_reading(*d_ar["ci"]), episode_reading=X5M.a1_reading(*d_ep["ci"]))
            else:
                ra, re = reading_vs(against, *d_ar["ci"]), reading_vs(against, *d_ep["ci"])
                row.update(arena_reading=ra["reading"], arena_also_below_zero=ra["also_below_zero"],
                           episode_reading=re["reading"], episode_also_below_zero=re["also_below_zero"])
            out["%s_minus_%s" % (m, against)] = row
    return out


def load_arms(sel):
    y = Y.load_arms()
    A, _ = MT.arms_test()
    index = MT.load_index(MT.FEAT / "test_index.jsonl")
    base = {"T16": y["T16"], "S4": (index, {"A1": A["S4"]["A1"], "A4": A["S4"]["A4"]})}
    base.update({sh: y[sh] for sh in MT.SHIFTS})
    out = {}
    for s in SETTINGS:
        idx, arms = base[s]
        arms = {k: v for k, v in arms.items() if k in ("A1", "A4", "O1")}
        for m in MODELS:
            jobs = sorted((j for j, v in sel["selected"].items() if v["model"] == m and v["condition"] == CONDITION[s]),
                          key=lambda j: sel["selected"][j]["seed"])
            arms[m] = [MT._preds(PRED / WHERE[s] / (j + ".jsonl")) for j in jobs]
        out[s] = (idx, arms)
    return out


def main(argv=None):
    argparse.ArgumentParser(description=__doc__).parse_args(argv)
    from intentcot.round3.teststage import gate as G
    closed.enforce(G.TEST_GUARD)
    sel_sha = X10P.check_selection_frozen()
    if OUT.exists():
        raise SystemExit("%s exists" % OUT)
    sel = json.loads(SELECTION.read_text(encoding="utf-8"))
    man = json.loads(PRED_MANIFEST.read_text(encoding="utf-8"))
    if man["selection_x10_sha256"] != sel_sha:
        raise SystemExit("STOP: predictions were not made from the frozen selection_x10.json")
    for rel, digest in man["files_sha256"].items():
        if MT._sha(PRED / rel) != digest:
            raise SystemExit("STOP: X10 prediction %s changed" % rel)
    problems = Y.check_registered_inputs()
    if problems:
        raise SystemExit("STOP: " + "; ".join(problems))
    data = load_arms(sel)
    for s, (index, arms) in data.items():
        Y.check_coverage(index, arms)
        for j, v in sel["selected"].items():
            if v["condition"] == CONDITION[s]:
                MT.check_labels(index, PRED / WHERE[s] / (j + ".jsonl"))
    out = {"time": datetime.now(timezone.utc).isoformat(), "exploratory": True,
           "post_hoc": "designed after all Round 3 results",
           "registration": "supplement_v1_addendum12.md", "implementation_note": "runs/round3/X10/implementation_note.md",
           "bootstrap": {"B": MT.B, "seed": MT.BOOT_SEED, "rng": "fresh per setting and unit kind; shared by all pairs"},
           "validation": {"seed_mean_validation_macro_f1": sel["seed_mean_validation_macro_f1"],
                          "selected": {j: {"model": v["model"], "condition": v["condition"], "seed": v["seed"],
                                           "validation_macro_f1": v["validation_macro_f1"], "selected": v["selected"]}
                                       for j, v in sel["selected"].items()}},
           "notes": {"shift": "O1 = O1orig (original parameters); primary-condition models",
                     "S4": "natural visibility; no O1 (it exists only under full observation)",
                     "deviations": "D0, D1, D11-D13 of supplement_v1_addendum12.md"},
           "settings": {}}
    for s in SETTINGS:
        index, arms = data[s]
        out["settings"][s] = {"n": len(index), "arms": MT.arm_table(index, arms), "differences": differences(index, arms)}
    d = out["settings"]["T16"]["differences"]
    out["headline"] = {m: {"T16_minus_A1": d["%s_minus_A1" % m], "T16_minus_A4": d["%s_minus_A4" % m],
                           "T16_minus_O1": d["%s_minus_O1" % m]} for m in MODELS}
    out["inputs_sha256"] = {"selection_x10": sel_sha,
                            "x10_predictions_manifest": MT._sha(PRED_MANIFEST),
                            "test_results": MT._sha(MT.R5 / "test_results.json"),
                            "predictions_manifest": MT._sha(MT.R5 / "predictions_manifest.json"),
                            "dell_files": MT._sha(MT.R5 / "test_01" / "FILES.sha256"),
                            "test_index": MT._sha(MT.FEAT / "test_index.jsonl")}
    out["code_commit"] = _git_head()
    OUT.write_text(json.dumps(out, indent=1, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps({s: {"pooled": {a: round(v["pooled"]["mean"], 4) for a, v in r["arms"].items()},
                          "differences": {k: (round(v["estimate"], 4), [round(x, 4) for x in v["arena_ci"]], v["arena_reading"])
                                          for k, v in r["differences"].items()}}
                      for s, r in out["settings"].items()}, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
