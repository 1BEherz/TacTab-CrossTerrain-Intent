"""X8 table (supplement_v1_addendum10 section 6; X8 implementation note section 9), after x8predict.

    python -m intentcot.round3.teststage.x8metrics

Settings: T16 (primary test maps), S4 (natural visibility, test maps), SH1-SH3 (primary models, original-parameter O1).
Per setting: pooled / per-map / per-seed / per-class macro-F1 of the two X8 arms, A1, A4 (and O1 except S4); each X8 arm
minus A1, A4 (and O1) with the paired arena- and episode-cluster bootstrap (B = 10,000, fresh default_rng(20261031) per
setting and unit kind, shared by all pairs of that setting), as x7metrics. Wording: the X8 sentence, and the sentence for
all eight X7 + X8 methods when runs/round3/X7/x7_results.json is committed. Writes runs/round3/X8/x8_results.json.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import subprocess

from intentcot.round3 import closed
from intentcot.round3.teststage import metrics as MT
from intentcot.round3.teststage import x3metrics as X3M
from intentcot.round3.teststage import x5metrics as X5M
from intentcot.round3.teststage import x6metrics as X6M
from intentcot.round3.teststage import y1 as Y

ROOT = closed.ROOT
SELECTION = ROOT / "runs/round3/selection/selection_x8.json"
PRED = ROOT / "runs/round3/X8/predictions"
# gpu from x8predict on the desktop, gpu_mu72 from the mu72 test stage (X8 implementation note supplement 2)
PRED_MANIFESTS = {q: ROOT / ("runs/round3/X8/predictions_manifest_%s.json" % q) for q in ("gpu", "gpu_mu72")}
X7_RESULTS = ROOT / "runs/round3/X7/x7_results.json"
OUT = ROOT / "runs/round3/X8/x8_results.json"
MODELS = ("X8-MS", "X8-TS")
SETTINGS = X6M.SETTINGS
WHERE = X6M.WHERE
CONDITION = X6M.CONDITION
reading_vs = X6M.reading_vs
SENTENCE_X8 = "在完全观测、16 帧条件下，两种 2026 年的顶会方法的 macro-F1 均低于 TacTab"
SENTENCE_ALL = "在完全观测、16 帧条件下，八种顶会、顶刊方法的 macro-F1 均低于 TacTab"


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


def headline_wording(t16, x7_wording=None):
    """The registered wording rule (addendum 10 section 6) on the T16 arena readings against A1; x7_wording is the
    "wording" block of a committed x7_results.json, or None when X7 has no results yet."""
    readings = {m: t16["%s_minus_A1" % m]["arena_reading"] for m in MODELS}
    x8_below = all(r == "below_A1" for r in readings.values())
    out = {"readings_minus_A1": readings, "all_below_A1": x8_below, "registered_sentence": SENTENCE_X8 if x8_below else None,
           "not_below": sorted(m for m, r in readings.items() if r != "below_A1"), "with_x7": None}
    if x7_wording is not None:
        all8 = dict(x7_wording["readings_minus_A1"], **readings)
        if len(all8) != 8:
            raise ValueError("expected six X7 and two X8 readings, got %s" % sorted(all8))
        below8 = all(r == "below_A1" for r in all8.values())
        out["with_x7"] = {"readings_minus_A1": all8, "all_below_A1": below8,
                          "registered_sentence": SENTENCE_ALL if below8 else None,
                          "not_below": sorted(m for m, r in all8.items() if r != "below_A1")}
    return out


def main(argv=None):
    argparse.ArgumentParser(description=__doc__).parse_args(argv)
    from intentcot.round3.teststage import gate as G
    closed.enforce(G.TEST_GUARD)
    if not X3M._committed(SELECTION):
        raise SystemExit("selection_x8.json must be committed first")
    if OUT.exists():
        raise SystemExit("%s exists" % OUT)
    sel = json.loads(SELECTION.read_text(encoding="utf-8"))
    for q, path in PRED_MANIFESTS.items():
        man = json.loads(path.read_text(encoding="utf-8"))
        if man["selection_x8_sha256"] != MT._sha(SELECTION):
            raise SystemExit("STOP: %s predictions were not made from the committed selection file" % q)
        for rel, digest in man["files_sha256"].items():
            if MT._sha(PRED / rel) != digest:
                raise SystemExit("STOP: X8 prediction %s changed" % rel)
    problems = Y.check_registered_inputs()
    if problems:
        raise SystemExit("STOP: " + "; ".join(problems))
    data = load_arms(sel)
    for s, (index, arms) in data.items():
        Y.check_coverage(index, arms)
        for j, v in sel["selected"].items():
            if v["condition"] == CONDITION[s]:
                MT.check_labels(index, PRED / WHERE[s] / (j + ".jsonl"))
    out = {"time": datetime.now(timezone.utc).isoformat(), "exploratory": True, "post_hoc": "designed after all Round 3 results",
           "registration": "supplement_v1_addendum10.md", "implementation_note": "runs/round3/X8/implementation_note.md",
           "bootstrap": {"B": MT.B, "seed": MT.BOOT_SEED, "rng": "fresh per setting and unit kind; shared by all pairs"},
           "validation": {"seed_mean_validation_macro_f1": sel["seed_mean_validation_macro_f1"],
                          "selected": {j: {"model": v["model"], "condition": v["condition"], "seed": v["seed"],
                                           "validation_macro_f1": v["validation_macro_f1"], "selected": v["selected"]}
                                       for j, v in sel["selected"].items()}},
           "notes": {"shift": "O1 = O1orig (original parameters); primary-condition models",
                     "S4": "natural visibility; no O1 (it exists only under full observation)",
                     "deviations": "D0, D1, D7-D9 of the registration; implementation note and its supplements"},
           "settings": {}}
    for s in SETTINGS:
        index, arms = data[s]
        out["settings"][s] = {"n": len(index), "arms": MT.arm_table(index, arms), "differences": differences(index, arms)}
    d = out["settings"]["T16"]["differences"]
    out["headline"] = {m: {"T16_minus_A1": d["%s_minus_A1" % m], "T16_minus_A4": d["%s_minus_A4" % m],
                           "T16_minus_O1": d["%s_minus_O1" % m]} for m in MODELS}
    x7 = json.loads(X7_RESULTS.read_text(encoding="utf-8"))["wording"] if X3M._committed(X7_RESULTS) else None
    out["wording"] = headline_wording(d, x7)
    out["inputs_sha256"] = {"selection_x8": MT._sha(SELECTION),
                            **{"x8_predictions_manifest_%s" % q: MT._sha(p) for q, p in PRED_MANIFESTS.items()},
                            "x7_results": MT._sha(X7_RESULTS) if x7 is not None else None,
                            "test_results": MT._sha(MT.R5 / "test_results.json"),
                            "predictions_manifest": MT._sha(MT.R5 / "predictions_manifest.json"),
                            "dell_files": MT._sha(MT.R5 / "test_01" / "FILES.sha256"), "test_index": MT._sha(MT.FEAT / "test_index.jsonl")}
    out["code_commit"] = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    OUT.write_text(json.dumps(out, indent=1, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps({s: {"pooled": {a: round(v["pooled"]["mean"], 4) for a, v in r["arms"].items()},
                          "differences": {k: (round(v["estimate"], 4), [round(x, 4) for x in v["arena_ci"]], v["arena_reading"])
                                          for k, v in r["differences"].items()}}
                      for s, r in out["settings"].items()}, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
