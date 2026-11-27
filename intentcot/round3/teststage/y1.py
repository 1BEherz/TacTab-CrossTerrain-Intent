"""Exploratory Y1 (supplement_v1_addendum7 section 2; runs/round3/X5/implementation_note.md section 1).

    python -m intentcot.round3.teststage.y1

A1 - O1 and A4 - O1 pooled macro-F1 (seed means; O1 deterministic) at T = 16 (primary), 8 (S5), 4, 2 and on the
planner-shift sets SH1-SH3 (O1 with the original parameters; O1 with the shifted parameters descriptive only), from
committed predictions only. Paired percentile bootstrap, B = 10,000, a fresh default_rng(20261031) per setting and
unit kind; arena clusters (main) and episode clusters, resampled within each map. Reading in the preregistered P2
order. Writes runs/round3/Y1/y1_results.json.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import subprocess

import numpy as np

from intentcot.round3 import closed
from intentcot.round3.teststage import metrics as MT

ROOT = closed.ROOT
OUT = ROOT / "runs/round3/Y1/y1_results.json"
X_RESULTS = ROOT / "runs/round3/X1/x_results.json"
X2_RUN = ROOT / "runs/round3/X2/x2_test_02"
REGISTRY = ROOT / "runs/round3/supplement/SHA256_addendum7.json"
SEEDS = (0, 1, 2)
SETTINGS = ("T16", "T8", "T4", "T2", "SH1", "SH2", "SH3")
READING_WORDS = {"llm_better": "above_O1", "equivalent": "equivalent_to_O1", "small_better": "below_O1",
                 "inconclusive": "inconclusive"}
SELF_CHECK_TOL = 1e-12


def reading(lo, hi):
    """P2 order (implementation note 1.3); also_below_zero marks the -0.03 <= lo <= hi < 0 overlap case."""
    return {"reading": READING_WORDS[MT.p2_reading(lo, hi)], "also_below_zero": bool(hi < 0 and MT.p2_reading(lo, hi) == "equivalent")}


def compare(index, arms, versus, against="O1", B=MT.B, read=True):
    """{arm}_minus_{against} for arm in versus: estimate, arena / episode CI (paired weights, fresh rng each)."""
    ar, ep = MT.units(index, "arena"), MT.units(index, "episode")
    W_ar, W_ep = MT.boot_weights(ar, B), MT.boot_weights(ep, B)
    out = {}
    for a in versus:
        d_ar = MT.difference(index, arms[a], arms[against], ar, W_ar)
        d_ep = MT.difference(index, arms[a], arms[against], ep, W_ep)
        row = {"estimate": d_ar["estimate"], "arena_ci": d_ar["ci"], "episode_ci": d_ep["ci"], "B": d_ar["B"]}
        if read:
            ra, re = reading(*d_ar["ci"]), reading(*d_ep["ci"])
            row.update(arena_reading=ra["reading"], arena_also_below_zero=ra["also_below_zero"],
                       episode_reading=re["reading"], episode_also_below_zero=re["also_below_zero"],
                       arena_and_episode_agree=ra["reading"] == re["reading"])
        else:
            row["reading"] = None
        out["%s_minus_%s" % (a, against)] = row
    return out


def rows(index, arms, maps):
    out = {}
    for name, pl in arms.items():
        per_map = {m: float(np.mean([MT.point(index, p, [r["map"] == m for r in index])["macro_f1"] for p in pl])) for m in maps}
        pooled = [MT.point(index, p)["macro_f1"] for p in pl]
        out[name] = dict(per_map, pooled=float(np.mean(pooled)), per_seed_pooled=pooled)
    return out


def setting_result(index, arms, B=MT.B, descriptive_against=None):
    res = {"n": len(index), "n_arenas": MT.units(index, "arena").n, "n_episodes": MT.units(index, "episode").n,
           "rows": rows(index, arms, MT.TEST_MAPS), "differences": compare(index, arms, ("A1", "A4"), "O1", B)}
    if descriptive_against:
        res["descriptive"] = compare(index, arms, ("A1", "A4"), descriptive_against, B, read=False)
    return res


# ---------------------------------------------------------------- loading (committed predictions only)

def load_arms():
    """{setting: (index, {"A1": [...], "A4": [...], "O1": [...] (+ "O1shift")})}."""
    A, _ = MT.arms_test()
    index = MT.load_index(MT.FEAT / "test_index.jsonl")
    x2 = {T: [MT._preds(X2_RUN / "jobs" / ("X2_T%d_s%d" % (T, s)) / "scores" / "test.jsonl") for s in SEEDS] for T in (2, 4)}
    out = {"T16": (index, {"A1": A["primary"]["A1"], "A4": A["primary"]["A4"], "O1": A["primary"]["O1"]}),
           "T8": (index, {"A1": A["S5"]["A1"], "A4": A["S5"]["A4"], "O1": A["S5"]["O1"]})}
    for T in (4, 2):
        out["T%d" % T] = (index, {"A1": x2[T], "A4": A["T%d" % T]["A4"], "O1": A["T%d" % T]["O1"]})
    for sh in MT.SHIFTS:
        sidx = MT.load_index(MT.SHIFT_FEAT / ("shift_%s_full_T16_index.jsonl" % sh))
        d = MT.DESK / "shift" / sh
        out[sh] = (sidx, {"A1": [MT._preds(MT.DELL / ("A1_primary_s%d" % s) / ("scores/shift_%s.jsonl" % sh)) for s in SEEDS],
                          "A4": [MT._preds(d / ("A4_primary_s%d.jsonl" % s)) for s in SEEDS],
                          "O1": [MT._oracle(d, MT.TEST_MAPS, "O1orig", 16)],
                          "O1shift": [MT._oracle(d, MT.TEST_MAPS, "O1shift", 16)]})
    return out


def check_coverage(index, arms):
    lab = {r["sample_id"]: r["label"] for r in index}
    for name, pl in arms.items():
        for p in pl:
            if set(p) != set(lab):
                raise SystemExit("STOP: %s predictions do not cover the index exactly" % name)


def committed_values(res, xres):
    """The pooled seed means already in test_results.json / x_results.json for the self-check."""
    arms = res["arms"]
    get = lambda cond, arm: arms[cond]["all"][arm]["pooled"]["mean"]  # noqa: E731
    v = {"T16": {"A1": get("primary", "A1"), "A4": get("primary", "A4"), "O1": get("primary", "O1")},
         "T8": {"A1": get("S5", "A1"), "A4": get("S5", "A4"), "O1": get("S5", "O1")}}
    for T in (4, 2):
        v["T%d" % T] = {"A1": xres["X2_early"]["T%d" % T]["A1"]["pooled"], "A4": get("T%d" % T, "A4"), "O1": get("T%d" % T, "O1")}
    for sh in MT.SHIFTS:
        sa = res["planner_shift"][sh]["arms"]
        v[sh] = {"A1": sa["A1"]["pooled"]["mean"], "A4": sa["A4"]["pooled"]["mean"], "O1": sa["O1orig"]["pooled"]["mean"],
                 "O1shift": sa["O1shift"]["pooled"]["mean"]}
    return v


def self_check(recomputed, committed, tol=SELF_CHECK_TOL):
    bad = []
    for s, arms in committed.items():
        for a, val in arms.items():
            if abs(recomputed[s][a] - val) > tol:
                bad.append("%s %s recomputed %.15f committed %.15f" % (s, a, recomputed[s][a], val))
    return bad


def check_registered_inputs():
    reg = json.loads(REGISTRY.read_text(encoding="utf-8"))["files"]
    problems = []
    for rel in ("runs/round3/R3-05/test_results.json", "runs/round3/X1/x_results.json"):
        if MT._sha(ROOT / rel) != reg[rel]:
            problems.append("%s SHA differs from SHA256_addendum7.json" % rel)
    manifest = json.loads((MT.R5 / "predictions_manifest.json").read_text(encoding="utf-8"))["files_sha256"]
    for rel, digest in manifest.items():
        if MT._sha(MT.DESK / rel) != digest:
            problems.append("desktop prediction %s SHA differs from predictions_manifest.json" % rel)
    for listing in (MT.R5 / "test_01" / "FILES.sha256", X2_RUN / "FILES.sha256"):
        base = listing.parent
        for line in listing.read_text(encoding="utf-8").splitlines():
            if line.strip():
                digest, rel = line.split("  ", 1)
                if "/scores/" in rel and MT._sha(base / rel) != digest:
                    problems.append("%s SHA differs from %s" % (rel, listing))
    return problems


def main(argv=None):
    argparse.ArgumentParser(description=__doc__).parse_args(argv)
    from intentcot.round3.teststage import gate as G
    closed.enforce(G.TEST_GUARD)
    if OUT.exists():
        raise SystemExit("%s exists" % OUT)
    problems = check_registered_inputs()
    if problems:
        raise SystemExit("STOP: " + "; ".join(problems))
    data = load_arms()
    for s, (index, arms) in data.items():
        check_coverage(index, arms)
    recomputed = {s: {a: float(np.mean([MT.point(index, p)["macro_f1"] for p in pl])) for a, pl in arms.items()}
                  for s, (index, arms) in data.items()}
    res = json.loads((MT.R5 / "test_results.json").read_text(encoding="utf-8"))
    xres = json.loads(X_RESULTS.read_text(encoding="utf-8"))
    bad = self_check(recomputed, committed_values(res, xres))
    if bad:
        raise SystemExit("STOP: self-check against committed values failed: " + "; ".join(bad))
    out = {"time": datetime.now(timezone.utc).isoformat(), "exploratory": True, "post_hoc": "designed after all Round 3 results",
           "registration": "supplement_v1_addendum7.md", "implementation_note": "runs/round3/X5/implementation_note.md",
           "bootstrap": {"B": MT.B, "seed": MT.BOOT_SEED, "rng": "fresh per setting and unit kind; A1 and A4 share the weights"},
           "equivalence_margin": MT.EQ, "main_interval": "arena",
           "notes": {"T4": "A1 from X2 (exploratory, addendum 4)", "T2": "A1 from X2 (exploratory, addendum 4)",
                     "shift": "O1 = O1orig (original parameters); O1shift descriptive only, no reading"},
           "self_check": {"tolerance": SELF_CHECK_TOL, "passed": True, "values": recomputed},
           "settings": {}}
    for s in SETTINGS:
        index, arms = data[s]
        out["settings"][s] = setting_result(index, arms, descriptive_against="O1shift" if s.startswith("SH") else None)
    out["inputs_sha256"] = {"test_results": MT._sha(MT.R5 / "test_results.json"), "x_results": MT._sha(X_RESULTS),
                            "predictions_manifest": MT._sha(MT.R5 / "predictions_manifest.json"),
                            "dell_files": MT._sha(MT.R5 / "test_01" / "FILES.sha256"), "x2_files": MT._sha(X2_RUN / "FILES.sha256"),
                            "test_index": MT._sha(MT.FEAT / "test_index.jsonl"),
                            **{"shift_index_%s" % sh: MT._sha(MT.SHIFT_FEAT / ("shift_%s_full_T16_index.jsonl" % sh)) for sh in MT.SHIFTS}}
    out["code_commit"] = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps({s: {k: (round(v["estimate"], 4), [round(x, 4) for x in v["arena_ci"]], [round(x, 4) for x in v["episode_ci"]],
                              v["arena_reading"], v["episode_reading"])
                          for k, v in r["differences"].items()} for s, r in out["settings"].items()}, indent=1))


if __name__ == "__main__":
    main()
