"""R3-05 test metrics (round3_prereg.yaml primary / secondary; supplement_v1 sections 1-5, 9; addendum 3).

    python -m intentcot.round3.teststage.metrics

Reads the test index, the desktop predictions (runs/round3/R3-05/desktop) and the dell package-2 scores
(runs/round3/R3-05/test_01); writes runs/round3/R3-05/test_results.json and summary.md.
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import subprocess

import numpy as np

from intentcot.round3 import closed
from intentcot.round3.features import LABELS
from intentcot.round3.llm import calibration as CAL

ROOT = closed.ROOT
R5 = ROOT / "runs/round3/R3-05"
DESK = R5 / "desktop"
DELL = R5 / "test_01" / "jobs"
FEAT = ROOT / "data/intent/round3_features_v1"
SHIFT_FEAT = ROOT / "data/intent/round3_shift_features_v1"
SELECTION = ROOT / "runs/round3/selection/selection_v1.json"
R3_03 = ROOT / "runs/round3/R3-03/formal_01/jobs"
R3_04 = ROOT / "runs/round3/R3-04/results.json"
TEST_MAPS = ("FractureLE", "OdysseyLE", "RedshiftLE")
SHIFTS = ("SH1", "SH2", "SH3")
SEEDS = (0, 1, 2)
B = 10000
BOOT_SEED = 20261031
P1_THRESHOLD = 0.60
EQ = 0.03
LIDX = {l: i for i, l in enumerate(LABELS)}


# ---------------------------------------------------------------- core

def macro_f1_counts(C):
    C = np.asarray(C, float)
    tp = np.diagonal(C, axis1=-2, axis2=-1)
    denom = C.sum(axis=-1) + C.sum(axis=-2)
    f1 = np.divide(2 * tp, denom, out=np.zeros_like(tp), where=denom > 0)
    return f1.mean(axis=-1)


def per_class_counts(C):
    C = np.asarray(C, float)
    tp = np.diag(C)
    denom = C.sum(axis=1) + C.sum(axis=0)
    return np.divide(2 * tp, denom, out=np.zeros(6), where=denom > 0)


@dataclass
class Units:
    n: int
    of_sample: np.ndarray
    map_of_unit: np.ndarray
    maps: tuple
    names: list


def units(index, kind):
    maps = tuple(dict.fromkeys(r["map"] for r in index))
    key = (lambda r: (r["map"], r["seed"])) if kind == "episode" else (lambda r: (r["map"], r["arena_id"]))
    names = list(dict.fromkeys(key(r) for r in index))
    pos = {k: i for i, k in enumerate(names)}
    return Units(len(names), np.array([pos[key(r)] for r in index]), np.array([maps.index(k[0]) for k in names]),
                 maps, names)


def boot_weights(u, B=B, seed=BOOT_SEED, rng=None):
    """B x n_units counts: each resample draws, map by map in order, as many units as the map has, with replacement."""
    rng = rng if rng is not None else np.random.default_rng(seed)
    per_map = [np.nonzero(u.map_of_unit == m)[0] for m in range(len(u.maps))]
    W = np.zeros((B, u.n), np.int32)
    for b in range(B):
        for ids in per_map:
            np.add.at(W[b], ids[rng.integers(0, len(ids), len(ids))], 1)
    return W


def unit_confusions(index, preds, u, keep=None):
    U = np.zeros((u.n, 6, 6), np.int64)
    for i, r in enumerate(index):
        if keep is not None and not keep[i]:
            continue
        U[u.of_sample[i], LIDX[r["label"]], LIDX[preds[r["sample_id"]]]] += 1
    return U


def resampled(U, W):
    return np.tensordot(W.astype(float), U.astype(float), axes=(1, 0))


def point(index, preds, keep=None):
    C = np.zeros((6, 6))
    for i, r in enumerate(index):
        if keep is None or keep[i]:
            C[LIDX[r["label"]], LIDX[preds[r["sample_id"]]]] += 1
    return {"macro_f1": float(macro_f1_counts(C[None])[0]), "per_class_f1": dict(zip(LABELS, map(float, per_class_counts(C)))),
            "n": int(C.sum()), "confusion": C.astype(int).tolist()}


def difference(index, preds_a, preds_b, u, W, keep=None):
    """mean over seeds of macro-F1(a) minus mean over seeds of macro-F1(b), with paired percentile CI."""
    def seed_mean(pred_list):
        boots, pts = [], []
        for p in pred_list:
            U = unit_confusions(index, p, u, keep)
            pts.append(macro_f1_counts(U.sum(axis=0)[None])[0])
            boots.append(macro_f1_counts(resampled(U, W)))
        return float(np.mean(pts)), np.mean(boots, axis=0)
    pa, ba = seed_mean(preds_a)
    pb, bb = seed_mean(preds_b)
    d = ba - bb
    return {"estimate": pa - pb, "ci": [float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))], "B": int(W.shape[0])}


def ci_single(index, preds, u, W, keep=None):
    U = unit_confusions(index, preds, u, keep)
    f = macro_f1_counts(resampled(U, W))
    return [float(np.percentile(f, 2.5)), float(np.percentile(f, 97.5))]


def p2_reading(lo, hi):
    if lo > 0:
        return "llm_better"
    if lo >= -EQ and hi <= EQ:
        return "equivalent"
    if hi < 0:
        return "small_better"
    return "inconclusive"


def p1_pass(per_map_seed):
    return all(v >= P1_THRESHOLD for vals in per_map_seed.values() for v in vals)


# ---------------------------------------------------------------- loading

def _rows(path):
    with Path(path).open(encoding="utf-8") as fh:
        return [json.loads(l) for l in fh if l.strip()]


def _preds(path, kind=None, T=None):
    return {r["sample_id"]: r["pred"] for r in _rows(path)
            if (kind is None or r.get("kind") == kind) and (T is None or r.get("T") == T)}


def _sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_index(path):
    return _rows(path)


def check_labels(index, rows_path):
    lab = {r["sample_id"]: r["label"] for r in index}
    rows = _rows(rows_path)
    if {r["sample_id"] for r in rows} != set(lab):
        raise ValueError("%s does not cover the index exactly" % rows_path)
    bad = [r for r in rows if r["label"] != lab[r["sample_id"]]]
    if bad:
        raise ValueError("%s: %d labels differ" % (rows_path, len(bad)))


def _oracle(split_dir, maps, kind, T):
    out = {}
    for m in maps:
        out.update(_preds(split_dir / ("oracle_%s.jsonl" % m), kind, T))
    return out


def arms_test():
    """{condition: {arm: [pred dict per seed]}} for the main test maps."""
    t = DESK / "test"
    A = {}
    A["primary"] = {
        "A1": [_preds(DELL / ("A1_primary_s%d" % s) / "scores/test.jsonl") for s in SEEDS],
        "A2": [_preds(t / "A2_primary.jsonl")],
        "A3": [_preds(t / ("A3_primary_s%d.jsonl" % s)) for s in SEEDS],
        "A4": [_preds(t / ("A4_primary_s%d.jsonl" % s)) for s in SEEDS],
        "A6": [_preds(t / "A6_primary.jsonl")],
        "A7": [_preds(DELL / "A7_primary/scores/test.jsonl")],
        "A8LR": [_preds(t / "A8LR.jsonl")],
        "A8MLP": [_preds(t / ("A8MLP_s%d.jsonl" % s)) for s in SEEDS],
        "O1": [_oracle(t, TEST_MAPS, "O1", 16)], "O2": [_oracle(t, TEST_MAPS, "O2", 16)]}
    q = CAL.prior([r["scores"] for r in _rows(DELL / "A7_primary/scores/cf.jsonl")])
    A["primary"]["A7cal"] = [{r["sample_id"]: r["pred"] for r in CAL.calibrate(_rows(DELL / "A7_primary/scores/test.jsonl"), q)}]
    for cond, T in (("S4", 16), ("S5", 8)):
        A[cond] = {"A1": [_preds(DELL / ("A1_%s_s%d" % (cond, s)) / "scores/test.jsonl") for s in SEEDS],
                   "A2": [_preds(t / ("A2_%s.jsonl" % cond))],
                   "A3": [_preds(t / ("A3_%s_s%d.jsonl" % (cond, s))) for s in SEEDS],
                   "A4": [_preds(t / ("A4_%s_s%d.jsonl" % (cond, s))) for s in SEEDS],
                   "A6": [_preds(t / ("A6_%s.jsonl" % cond))]}
    A["S4"]["A5"] = [_preds(t / "A5_S4.jsonl")]
    A["S5"]["O1"] = [_oracle(t, TEST_MAPS, "O1", 8)]
    A["S5"]["O2"] = [_oracle(t, TEST_MAPS, "O2", 8)]
    for T in (2, 4):
        A["T%d" % T] = {"A2": [_preds(t / ("A2_T%d.jsonl" % T))],
                        "A3": [_preds(t / ("A3_T%d_s%d.jsonl" % (T, s))) for s in SEEDS],
                        "A4": [_preds(t / ("A4_T%d_s%d.jsonl" % (T, s))) for s in SEEDS],
                        "A6": [_preds(t / ("A6_T%d.jsonl" % T))],
                        "O1": [_oracle(t, TEST_MAPS, "O1", T)], "O2": [_oracle(t, TEST_MAPS, "O2", T)]}
    return A, q


def arms_shift(sh, q):
    d = DESK / "shift" / sh
    A = {"A1": [_preds(DELL / ("A1_primary_s%d" % s) / ("scores/shift_%s.jsonl" % sh)) for s in SEEDS],
         "A2": [_preds(d / "A2_primary.jsonl")],
         "A3": [_preds(d / ("A3_primary_s%d.jsonl" % s)) for s in SEEDS],
         "A4": [_preds(d / ("A4_primary_s%d.jsonl" % s)) for s in SEEDS],
         "A6": [_preds(d / "A6_primary.jsonl")],
         "A7": [_preds(DELL / "A7_primary" / ("scores/shift_%s.jsonl" % sh))],
         "A8LR": [_preds(d / "A8LR.jsonl")],
         "A8MLP": [_preds(d / ("A8MLP_s%d.jsonl" % s)) for s in SEEDS],
         "O1orig": [_oracle(d, TEST_MAPS, "O1orig", 16)], "O1shift": [_oracle(d, TEST_MAPS, "O1shift", 16)],
         "O2": [_oracle(d, TEST_MAPS, "O2", 16)]}
    A["A7cal"] = [{r["sample_id"]: r["pred"] for r in CAL.calibrate(_rows(DELL / "A7_primary" / ("scores/shift_%s.jsonl" % sh)), q)}]
    return A


# ---------------------------------------------------------------- report

def _per_map(index, pred_list, keep=None):
    out = {}
    for m in TEST_MAPS:
        mask = [r["map"] == m and (keep is None or keep[i]) for i, r in enumerate(index)]
        out[m] = [point(index, p, mask)["macro_f1"] for p in pred_list]
    out["pooled"] = [point(index, p, keep)["macro_f1"] for p in pred_list]
    return out


def arm_table(index, arms, keep=None):
    table = {}
    for arm, pl in arms.items():
        pm = _per_map(index, pl, keep)
        table[arm] = {k: {"per_seed": v, "mean": float(np.mean(v))} for k, v in pm.items()}
        pc = [point(index, p, keep)["per_class_f1"] for p in pl]
        table[arm]["per_class_pooled_mean"] = {l: float(np.mean([c[l] for c in pc])) for l in LABELS}
    return table


def main(argv=None):
    argparse.ArgumentParser().parse_args(argv)
    from intentcot.round3.teststage import gate as G
    closed.enforce(G.TEST_GUARD)
    status = json.loads((R5 / "test_01" / "run_status.json").read_text(encoding="utf-8"))
    if status["state"] != "COMPLETED" or status["failed"]:
        raise SystemExit("dell run not completed: %s" % status["state"])
    index = load_index(FEAT / "test_index.jsonl")
    for p in sorted((DESK / "test").glob("A*.jsonl")) + sorted(DELL.glob("*/scores/test.jsonl")):
        check_labels(index, p)
    sel = json.loads(SELECTION.read_text(encoding="utf-8"))
    best_arm, best_small = sel["best_arm"]["arm"], sel["best_small_model"]["arm"]
    A, q = arms_test()
    unamb = [not r["ambiguous"] for r in index]
    ep, ar = units(index, "episode"), units(index, "arena")
    W_ep, W_ar = boot_weights(ep), boot_weights(ar)
    out = {"time": datetime.now(timezone.utc).isoformat(), "best_arm": best_arm, "best_small_model": best_small,
           "n_test": len(index), "n_episodes": ep.n, "n_arenas": ar.n, "bootstrap": {"B": B, "seed": BOOT_SEED}}

    # P1
    p1 = {}
    for name, keep in (("all", None), ("unambiguous", unamb)):
        pm = _per_map(index, A["primary"][best_arm], keep)
        per = {m: pm[m] for m in TEST_MAPS}
        cis = {}
        for m in TEST_MAPS:
            sub = [r for r in index if r["map"] == m]
            k_sub = None if keep is None else [keep[i] for i, r in enumerate(index) if r["map"] == m]
            ue, ua = units(sub, "episode"), units(sub, "arena")
            we, wa = boot_weights(ue), boot_weights(ua)
            cis[m] = {"episode": [ci_single(sub, p, ue, we, k_sub) for p in A["primary"][best_arm]],
                      "arena": [ci_single(sub, p, ua, wa, k_sub) for p in A["primary"][best_arm]]}
        p1[name] = {"per_map_seed": per, "pass": p1_pass(per), "threshold": P1_THRESHOLD, "ci": cis}
    out["P1"] = p1

    # P2
    p2 = {}
    for name, keep in (("all", None), ("unambiguous", unamb)):
        p2[name] = {}
        for unit_name, u, W in (("episode", ep, W_ep), ("arena", ar, W_ar)):
            d = difference(index, A["primary"]["A1"], A["primary"][best_small], u, W, keep)
            d["reading"] = p2_reading(*d["ci"])
            p2[name][unit_name] = d
        p2[name]["robust_to_arena_clustering"] = p2[name]["episode"]["reading"] == p2[name]["arena"]["reading"]
    out["P2"] = p2

    # all arms, every condition
    out["arms"] = {cond: {"all": arm_table(index, arms), "unambiguous": arm_table(index, arms, unamb)}
                   for cond, arms in A.items()}
    val = sel["arm_means"]
    out["validation_to_test_drop"] = {cond: {arm: out["arms"][cond]["all"][arm]["pooled"]["mean"] - val[cond][arm]
                                             for arm in val[cond]} for cond in val}
    out["S4_minus_A5"] = {arm: difference(index, A["S4"][arm], A["S4"]["A5"], ep, W_ep) for arm in ("A1", "A2", "A3", "A4")}
    vis = {}
    for n in (1, 4, 8):
        keep = [r["seen_frames_T16"] >= n for r in index]
        layer = {"n": int(sum(keep)), "class_counts": {l: sum(k and r["label"] == l for k, r in zip(keep, index)) for l in LABELS}}
        for arm in ("A1", "A2", "A3", "A4", "A5"):
            v = [point(index, p, keep)["macro_f1"] for p in A["S4"][arm]]
            layer[arm] = {"per_seed": v, "mean": float(np.mean(v))}
        for arm in ("A1", "A2", "A3", "A4"):
            layer[arm]["minus_A5"] = layer[arm]["mean"] - layer["A5"]["mean"]
        vis["seen>=%d" % n] = layer
    out["visibility_strata_test"] = vis
    out["reached_within_1_5_cells_test"] = {T: {l: float(np.mean([r["reached"][T] for r in index if r["label"] == l])) for l in LABELS}
                                            for T in ("2", "4", "8", "16")}
    a7val = _rows(R3_03 / "A7_primary/scores/zero_shot.jsonl")
    cal_val = CAL.calibrate(a7val, q)
    vidx = [{"sample_id": r["sample_id"], "label": r["label"]} for r in a7val]
    out["A7cal"] = {"prior_q": dict(zip(LABELS, map(float, q))),
                    "validation": point(vidx, {r["sample_id"]: r["pred"] for r in cal_val}),
                    "validation_A7": point(vidx, {r["sample_id"]: r["pred"] for r in a7val}),
                    "test": out["arms"]["primary"]["all"]["A7cal"], "test_A7": out["arms"]["primary"]["all"]["A7"]}

    # planner shift
    shift = {}
    for sh in SHIFTS:
        sidx = load_index(SHIFT_FEAT / ("shift_%s_full_T16_index.jsonl" % sh))
        SA = arms_shift(sh, q)
        res = {"n": len(sidx), "arms": arm_table(sidx, SA), "minus_main_test": {}}
        for m in TEST_MAPS:
            s_sub = [r for r in sidx if r["map"] == m]
            t_sub = [r for r in index if r["map"] == m]
            us, ut = units(s_sub, "arena"), units(t_sub, "arena")
            rng = np.random.default_rng(BOOT_SEED)  # one generator: shift arenas first, then main-test arenas
            ws, wt = boot_weights(us, rng=rng), boot_weights(ut, rng=rng)
            res["minus_main_test"][m] = {}
            for arm in ("A1", "A2", "A3", "A4", "A6", "A7", "A7cal", "A8LR", "A8MLP", "O2"):
                main_arm = A["primary"][arm]
                fs = np.mean([macro_f1_counts(resampled(unit_confusions(s_sub, p, us), ws)) for p in SA[arm]], axis=0)
                ft = np.mean([macro_f1_counts(resampled(unit_confusions(t_sub, p, ut), wt)) for p in main_arm], axis=0)
                est = float(np.mean([point(s_sub, p)["macro_f1"] for p in SA[arm]]) - np.mean([point(t_sub, p)["macro_f1"] for p in main_arm]))
                res["minus_main_test"][m][arm] = {"estimate": est, "ci": [float(np.percentile(fs - ft, 2.5)), float(np.percentile(fs - ft, 97.5))]}
        shift[sh] = res
    out["planner_shift"] = shift
    out["inputs_sha256"] = {"test_index": _sha(FEAT / "test_index.jsonl"), "selection_v1": _sha(SELECTION),
                            "predictions_manifest": _sha(R5 / "predictions_manifest.json"),
                            "dell_files": _sha(R5 / "test_01" / "FILES.sha256")}
    out["code_commit"] = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    (R5 / "test_results.json").write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps({"P1": {k: v["pass"] for k, v in out["P1"].items()},
                      "P2": {k: {u: (round(v[u]["estimate"], 4), [round(x, 4) for x in v[u]["ci"]], v[u]["reading"]) for u in ("episode", "arena")}
                             for k, v in out["P2"].items()}}, indent=1))


if __name__ == "__main__":
    main()
