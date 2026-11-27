"""S1 descriptive diagnostic - exploratory, post hoc (user request after the S1 results, 595bf93). No training; only the
predictions already committed in 595bf93 (A1: runs/round3/reruns/s1/s1_a1_formal_01, A4: runs/round3/reruns/s1/small).

    python -m intentcot.round3.teststage.s1diag      # runs/round3/reruns/s1_diagnostics.json

1. Per-class F1 of A1 and A4 at k = 0 and k = 32: evaluation-pool tanks of the three maps together; for k = 32 per
   subset j, then the mean over j = 0, 1, 2.
2. A1 predicted-label distribution at k = 8, 32, 128 (three maps together, mean over subsets) minus the k = 0
   distribution.
3. Per subset (map, k, j): Pearson correlation over the six classes between A1's predicted-label distribution on that
   map's evaluation pool after adapting on the subset and the true class distribution of the subset's k-shot tanks;
   mean over subsets. Reference: the same correlation with A1's k = 0 predictions on that map.
Descriptive only: no intervals, no conclusion.
"""
from __future__ import annotations

from datetime import datetime, timezone
import json

import numpy as np

from intentcot.round3 import closed
from intentcot.round3.teststage import metrics as MT
from intentcot.round3.teststage import s1 as S1

LABELS = tuple(S1.LABELS)
ROOT = closed.ROOT
A1_RUN = S1.OUT / "s1_a1_formal_01"
SMALL = S1.OUT / "small"
OUT = ROOT / "runs/round3/reruns/s1_diagnostics.json"
KS = (8, 32, 128)


def per_class_f1(labels, preds):
    out = {}
    for c in LABELS:
        tp = sum(l == c and p == c for l, p in zip(labels, preds))
        fp = sum(l != c and p == c for l, p in zip(labels, preds))
        fn = sum(l == c and p != c for l, p in zip(labels, preds))
        out[c] = 2 * tp / (2 * tp + fp + fn) if tp + fp + fn else 0.0
    return out


def distribution(labels):
    n = len(labels)
    return {c: sum(x == c for x in labels) / n for c in LABELS}


def pearson(a, b):
    x = np.array([a[c] for c in LABELS], float)
    y = np.array([b[c] for c in LABELS], float)
    if np.ptp(x) == 0 or np.ptp(y) == 0:
        return None
    return float(np.corrcoef(x, y)[0, 1])


def mean_defined(values):
    v = [x for x in values if x is not None]
    return {"mean": float(np.mean(v)) if v else None, "n_defined": len(v), "n": len(values)}


def _rows(path):
    return {r["sample_id"]: r for r in S1._rows(path)}


def _a1(m, k, j=0):
    job = "S1_A1_%s_k0" % m if k == 0 else "S1_A1_%s_k%d_j%d" % (m, k, j)
    return _rows(A1_RUN / "jobs" / job / "scores" / "eval.jsonl")


def small_file(name):
    return SMALL / name


def _a4(m, k, j=0):
    return _rows(small_file("A4_%s_k0.jsonl" % m if k == 0 else "A4_%s_k%d_j%d.jsonl" % (m, k, j)))


def delta_r(pred_k, pred_0, shot):
    """implementation_note_supplement3.md section 2: Pearson r over the six classes between the predicted-distribution
    shift (k minus k = 0) and the k-shot excess over uniform (shot minus 1/6)."""
    return pearson({c: pred_k[c] - pred_0[c] for c in LABELS}, {c: shot[c] - 1 / 6 for c in LABELS})


def summary(values):
    v = [x for x in values if x is not None]
    if not v:
        return {"mean": None, "median": None, "min": None, "max": None, "n_defined": 0, "n": len(values)}
    return {"mean": float(np.mean(v)), "median": float(np.median(v)), "min": float(min(v)), "max": float(max(v)),
            "n_defined": len(v), "n": len(values)}


DEFINITIONS = {
    "per_class_f1": "evaluation-pool tanks of the three maps together; k = 32: per subset, then mean over j",
    "distribution": "share of each predicted label over the evaluation-pool tanks of the three maps; k > 0: mean over "
                    "the 3 subsets; change = k minus k = 0",
    "correlation": "per (map, k, j): Pearson r over the six classes between A1's predicted-label distribution on that "
                   "map's evaluation pool and the true class distribution of the subset's k-shot tanks; mean over "
                   "subsets (an undefined r is left out and counted); reference uses A1's k = 0 predictions on that "
                   "map. A1's k = 0 predicted distribution is almost uniform, so this r should not be interpreted.",
    "delta_correlation": "supplement 3: per (map, k, j): Pearson r over the six classes between Delta = A1's predicted "
                         "distribution on that map's evaluation pool after adapting on the subset minus A1's k = 0 "
                         "predicted distribution on that map, and d = the subset's k-shot true class distribution minus "
                         "1/6; mean / median / min / max over the 9 subsets of each k and over all 27 (undefined r "
                         "left out and counted)",
    "true_evaluation_pool_by_map": "true class distribution of each map's evaluation pool"}
KEPT = ("per_class_f1", "A1_pred_distribution", "A1_pred_distribution_change_vs_k0", "correlation_pred_vs_kshot")


def _mean_dicts(ds):
    return {c: float(np.mean([d[c] for d in ds])) for c in LABELS}


def main():
    from intentcot.round3 import select as SEL
    from intentcot.round3.teststage import gate as G
    closed.enforce(G.TEST_GUARD)
    SEL.verify_files(A1_RUN)
    man = json.loads((S1.OUT / "small_manifest.json").read_text(encoding="utf-8"))["files_sha256"]
    for name, digest in man.items():
        if S1.sha256(small_file(name)) != digest:
            raise SystemExit("STOP: %s changed" % name)
    index, split, pool_info, subs = S1.load_subsets()
    label_of = {r["sample_id"]: r["label"] for r in index}
    maps = list(pool_info)
    load = {"A1": _a1, "A4": _a4}

    def pooled(arm, k, j):
        rows = {}
        for m in maps:
            rows.update(load[arm](m, k, j))
        ids = [i for m in maps for i in pool_info[m]["evaluation_ids"]]
        if set(rows) != set(ids):
            raise SystemExit("STOP: %s k=%d j=%d does not cover the evaluation pool" % (arm, k, j))
        return [rows[i]["label"] for i in ids], [rows[i]["pred"] for i in ids]

    f1 = {}
    for arm in ("A1", "A4"):
        f1[arm] = {"0": per_class_f1(*pooled(arm, 0, 0)),
                   "32": _mean_dicts([per_class_f1(*pooled(arm, 32, j)) for j in S1.SUBSETS])}
    labels0, preds0 = pooled("A1", 0, 0)
    dist0 = distribution(preds0)
    dist = {"true_evaluation_pool": distribution(labels0), "A1_k0": dist0}
    change = {}
    for k in KS:
        dk = _mean_dicts([distribution(pooled("A1", k, j)[1]) for j in S1.SUBSETS])
        dist["A1_k%d" % k] = dk
        change[str(k)] = {c: dk[c] - dist0[c] for c in LABELS}
    corr, rows = {}, []
    for k in KS:
        rs, r0s = [], []
        for m in maps:
            a1_0 = distribution([r["pred"] for r in _a1(m, 0).values()])
            for j in S1.SUBSETS:
                shot = distribution([label_of[i] for i in S1.kshot_ids(m, subs[m][k][j])])
                pred = distribution([r["pred"] for r in _a1(m, k, j).values()])
                r, r0 = pearson(pred, shot), pearson(a1_0, shot)
                rs.append(r)
                r0s.append(r0)
                rows.append({"map": m, "k": k, "j": j, "kshot_distribution": shot, "A1_pred_distribution": pred,
                             "r_after_adaptation": r, "r_reference_k0": r0})
        corr[str(k)] = {"after_adaptation": mean_defined(rs), "reference_k0": mean_defined(r0s)}
    corr["all"] = {"after_adaptation": mean_defined([x["r_after_adaptation"] for x in rows]),
                   "reference_k0": mean_defined([x["r_reference_k0"] for x in rows])}
    # supplement 3: r(Delta, d) per subset, and the true class distribution of each map's evaluation pool
    by_map_true, delta = {}, {}
    for m in maps:
        a1_0 = distribution([r["pred"] for r in _a1(m, 0).values()])
        by_map_true[m] = distribution([r["label"] for r in _a1(m, 0).values()])
        for x in rows:
            if x["map"] == m:
                x["r_delta_vs_kshot_excess"] = delta_r(x["A1_pred_distribution"], a1_0, x["kshot_distribution"])
    for k in KS:
        delta[str(k)] = summary([x["r_delta_vs_kshot_excess"] for x in rows if x["k"] == k])
    delta["all"] = summary([x["r_delta_vs_kshot_excess"] for x in rows])
    out = {"time": datetime.now(timezone.utc).isoformat(), "task": "S1 descriptive diagnostic",
           "label": "exploratory, post hoc; descriptive only (no intervals, no conclusion); no new training",
           "requested": "user, after the S1 results (595bf93); supplement 3 metric added (implementation_note_supplement3.md)",
           "source_commit": "595bf93", "definitions": DEFINITIONS,
           "per_class_f1": f1, "A1_pred_distribution": dist, "A1_pred_distribution_change_vs_k0": change,
           "correlation_pred_vs_kshot": corr, "delta_correlation": delta, "true_evaluation_pool_by_map": by_map_true,
           "per_subset": rows,
           "inputs_sha256": {"a1_files": S1.sha256(A1_RUN / "FILES.sha256"),
                             "small_manifest": S1.sha256(S1.OUT / "small_manifest.json"),
                             "subsets": S1.sha256(S1.OUT / "subsets.json"),
                             "test_index": S1.sha256(S1.FEAT / "test_index.jsonl")},
           "code_commit": S1._git_head()}
    if OUT.exists():  # supplement 3: the original fields must reproduce exactly
        old = json.loads(OUT.read_text(encoding="utf-8"))
        new = json.loads(json.dumps(out))
        bad = [k for k in KEPT if old[k] != new[k]]
        old_rows = [{k: v for k, v in x.items() if k != "r_delta_vs_kshot_excess"} for x in new["per_subset"]]
        if bad or old["per_subset"] != old_rows:
            raise SystemExit("STOP: regenerated fields differ from the committed s1_diagnostics.json: %s" % (bad or ["per_subset"]))
        out["regenerated"] = {"previous_commit": "974245f", "original_fields_identical": list(KEPT) + ["per_subset (without the new r)"]}
    OUT.write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8", newline="\n")
    reg = json.loads(S1.REGISTRY.read_text(encoding="utf-8"))
    reg[OUT.relative_to(S1.REGISTRY.parent).as_posix()] = S1.sha256(OUT)
    S1.REGISTRY.write_text(json.dumps(reg, indent=1) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps({k: out[k] for k in ("delta_correlation", "true_evaluation_pool_by_map", "regenerated") if k in out},
                     indent=1))


if __name__ == "__main__":
    main()
