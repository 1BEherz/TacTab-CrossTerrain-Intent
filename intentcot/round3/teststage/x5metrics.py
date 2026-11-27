"""X5 table (supplement_v1_addendum7 section 3.3; implementation_note.md section 2.7), after x5predict.

    python -m intentcot.round3.teststage.x5metrics

Per setting (primary T = 16 test maps, SH1-SH3): pooled / per-map / per-seed / per-class macro-F1 of X5-TF, X5-MR,
A1, A4, O1 (O1orig on the shift sets); X5 minus A1 / A4 / O1 with the paired arena- and episode-cluster bootstrap
(B = 10,000, fresh default_rng(20261031) per setting and unit kind, shared by all pairs of that setting).
Readings: minus A1 by section 3.3 (arena interval), minus O1 by the P2 order (section 2), minus A4 none.
Writes runs/round3/X5/x5_results.json.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import subprocess

from intentcot.round3 import closed
from intentcot.round3.teststage import metrics as MT
from intentcot.round3.teststage import x3metrics as X3M
from intentcot.round3.teststage import y1 as Y

ROOT = closed.ROOT
SELECTION = ROOT / "runs/round3/selection/selection_x5.json"
PRED = ROOT / "runs/round3/X5/predictions"
PRED_MANIFEST = ROOT / "runs/round3/X5/predictions_manifest.json"
OUT = ROOT / "runs/round3/X5/x5_results.json"
MODELS = ("X5-TF", "X5-MR")
SEEDS = (0, 1, 2)
SETTINGS = ("T16", "SH1", "SH2", "SH3")


def a1_reading(lo, hi):
    """Section 3.3: upper < 0 -> below the LLM; lower > 0 -> above; otherwise (the interval contains 0) comparable."""
    if hi < 0:
        return "below_A1"
    if lo > 0:
        return "above_A1"
    return "comparable_to_A1"


def differences(index, arms, B=MT.B):
    ar, ep = MT.units(index, "arena"), MT.units(index, "episode")
    W_ar, W_ep = MT.boot_weights(ar, B), MT.boot_weights(ep, B)
    out = {}
    for m in MODELS:
        for against in ("A1", "A4", "O1"):
            d_ar = MT.difference(index, arms[m], arms[against], ar, W_ar)
            d_ep = MT.difference(index, arms[m], arms[against], ep, W_ep)
            row = {"estimate": d_ar["estimate"], "arena_ci": d_ar["ci"], "episode_ci": d_ep["ci"], "B": d_ar["B"]}
            if against == "A1":
                row.update(arena_reading=a1_reading(*d_ar["ci"]), episode_reading=a1_reading(*d_ep["ci"]))
            elif against == "O1":
                ra, re = Y.reading(*d_ar["ci"]), Y.reading(*d_ep["ci"])
                row.update(arena_reading=ra["reading"], arena_also_below_zero=ra["also_below_zero"],
                           episode_reading=re["reading"], episode_also_below_zero=re["also_below_zero"])
            else:
                row["reading"] = None
            out["%s_minus_%s" % (m, against)] = row
    return out


def load_arms(sel):
    data = Y.load_arms()
    out = {}
    for s in SETTINGS:
        index, arms = data[s]
        arms = {k: v for k, v in arms.items() if k in ("A1", "A4", "O1")}
        where = "test" if s == "T16" else "shift/%s" % s
        for m in MODELS:
            jobs = sorted((j for j, v in sel["selected"].items() if v["model"] == m), key=lambda j: sel["selected"][j]["seed"])
            arms[m] = [MT._preds(PRED / where / (j + ".jsonl")) for j in jobs]
        out[s] = (index, arms)
    return out


def main(argv=None):
    argparse.ArgumentParser(description=__doc__).parse_args(argv)
    from intentcot.round3.teststage import gate as G
    closed.enforce(G.TEST_GUARD)
    if not X3M._committed(SELECTION):
        raise SystemExit("selection_x5.json must be committed first")
    if OUT.exists():
        raise SystemExit("%s exists" % OUT)
    sel = json.loads(SELECTION.read_text(encoding="utf-8"))
    man = json.loads(PRED_MANIFEST.read_text(encoding="utf-8"))
    if man["selection_x5_sha256"] != MT._sha(SELECTION):
        raise SystemExit("STOP: predictions were not made from the committed selection file")
    for rel, digest in man["files_sha256"].items():
        if MT._sha(PRED / rel) != digest:
            raise SystemExit("STOP: X5 prediction %s changed" % rel)
    problems = Y.check_registered_inputs()
    if problems:
        raise SystemExit("STOP: " + "; ".join(problems))
    data = load_arms(sel)
    for s, (index, arms) in data.items():
        Y.check_coverage(index, arms)
        where = "test" if s == "T16" else "shift/%s" % s
        for j in sel["selected"]:
            MT.check_labels(index, PRED / where / (j + ".jsonl"))
    better = sel["better_model"]
    out = {"time": datetime.now(timezone.utc).isoformat(), "exploratory": True, "post_hoc": "designed after all Round 3 results",
           "registration": "supplement_v1_addendum7.md", "implementation_note": "runs/round3/X5/implementation_note.md",
           "bootstrap": {"B": MT.B, "seed": MT.BOOT_SEED, "rng": "fresh per setting and unit kind; shared by all pairs"},
           "better_model": better, "better_model_rule": sel["better_model_rule"],
           "validation": {"seed_mean_validation_macro_f1": sel["seed_mean_validation_macro_f1"],
                          "selected": {j: {"model": v["model"], "seed": v["seed"], "validation_macro_f1": v["validation_macro_f1"],
                                           "selected": v["selected"]} for j, v in sel["selected"].items()}},
           "notes": {"shift": "O1 = O1orig (original parameters)", "minus_A4": "no reading registered"},
           "settings": {}}
    for s in SETTINGS:
        index, arms = data[s]
        out["settings"][s] = {"n": len(index), "arms": MT.arm_table(index, arms), "differences": differences(index, arms)}
    d = out["settings"]["T16"]["differences"]
    out["headline"] = {"model": better, "minus_A1": d["%s_minus_A1" % better], "minus_O1": d["%s_minus_O1" % better]}
    out["inputs_sha256"] = {"selection_x5": MT._sha(SELECTION), "x5_predictions_manifest": MT._sha(PRED_MANIFEST),
                            "test_results": MT._sha(MT.R5 / "test_results.json"),
                            "predictions_manifest": MT._sha(MT.R5 / "predictions_manifest.json"),
                            "dell_files": MT._sha(MT.R5 / "test_01" / "FILES.sha256"), "test_index": MT._sha(MT.FEAT / "test_index.jsonl")}
    out["code_commit"] = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    OUT.write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps({s: {"pooled": {a: round(v["pooled"]["mean"], 4) for a, v in r["arms"].items()},
                          "differences": {k: (round(v["estimate"], 4), [round(x, 4) for x in v["arena_ci"]],
                                              v.get("arena_reading", v.get("reading"))) for k, v in r["differences"].items()}}
                      for s, r in out["settings"].items()}, indent=1))


if __name__ == "__main__":
    main()
