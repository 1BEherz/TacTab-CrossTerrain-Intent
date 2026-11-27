"""Uniform-random expectation on the test maps (round3_prereg.yaml A6: "also report the uniform-random expectation";
authorization runs/round3/authorizations/round3_uniform_random_and_summary.yaml).

    python -m intentcot.round3.teststage.uniform

Each test tank gets a label drawn uniformly from the six labels, independently. Macro-F1 (the metrics.py
definition) against the true labels, R = 10,000 repetitions with numpy default_rng(20261031); mean, SD and the
2.5 / 97.5 percentiles, pooled and per map, for all tanks and for unambiguous tanks (the same draws, masked).
Writes runs/round3/R3-05/uniform_random.json and its SHA registry SHA256_uniform_random.json;
test_results.json is not touched.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import subprocess

import numpy as np

from intentcot.round3 import closed
from intentcot.round3.teststage import metrics as MT

ROOT = closed.ROOT
OUT = MT.R5 / "uniform_random.json"
REGISTRY = MT.R5 / "SHA256_uniform_random.json"
R = 10000
SEED = 20261031
N_TEST = 3537


def macro_f1_draws(y, draws):
    """y: (n,) true label ids; draws: (r, n) predicted ids -> (r,) macro-F1."""
    r = draws.shape[0]
    flat = (np.arange(r)[:, None] * 36 + y[None, :] * 6 + draws).ravel()
    C = np.bincount(flat, minlength=r * 36).reshape(r, 6, 6)
    return MT.macro_f1_counts(C)


def _draws(rng, n, rows):
    # one generator call per repetition, so the stream does not depend on the chunk size
    return np.stack([rng.integers(0, 6, n) for _ in range(rows)])


def _summary(values, n):
    return {"mean": float(values.mean()), "sd": float(values.std(ddof=1)),
            "ci95": [float(np.percentile(values, 2.5)), float(np.percentile(values, 97.5))], "n": int(n)}


def simulate(index, R=R, seed=SEED, chunk=500):
    y = np.array([MT.LIDX[r["label"]] for r in index])
    maps = np.array([r["map"] for r in index])
    unamb = np.array([not r["ambiguous"] for r in index])
    subsets = {"all": np.ones(len(index), bool), "unambiguous": unamb}
    groups = {name: {"pooled": keep, **{m: keep & (maps == m) for m in MT.TEST_MAPS}} for name, keep in subsets.items()}
    vals = {name: {g: [] for g in gs} for name, gs in groups.items()}
    rng = np.random.default_rng(seed)
    done = 0
    while done < R:
        rows = min(chunk, R - done)
        D = _draws(rng, len(index), rows)
        for name, gs in groups.items():
            for g, keep in gs.items():
                vals[name][g].append(macro_f1_draws(y[keep], D[:, keep]))
        done += rows
    return {name: {g: _summary(np.concatenate(v), groups[name][g].sum()) for g, v in gs.items()}
            for name, gs in vals.items()}


def analytic_approximation(labels):
    """Plug-in approximation: per class F1 ~ 2 p q / (p + q) with q = 1/6 (expected TP over expected counts)."""
    p = np.array([sum(l == c for l in labels) for c in MT.LABELS], float) / len(labels)
    q = 1 / 6
    return float(np.mean(2 * p * q / (p + q)))


def main(argv=None):
    argparse.ArgumentParser(description=__doc__).parse_args(argv)
    from intentcot.round3.teststage import gate as G
    closed.enforce(G.TEST_GUARD)
    if OUT.exists():
        raise SystemExit("%s exists; written once" % OUT)
    dirty = subprocess.run(["git", "status", "--porcelain", "--", "intentcot/round3"], cwd=ROOT,
                           capture_output=True, text=True).stdout.strip()
    if dirty:
        raise SystemExit("intentcot/round3 has uncommitted changes")
    index = MT.load_index(MT.FEAT / "test_index.jsonl")
    if len(index) != N_TEST:
        raise SystemExit("test index has %d rows, expected %d" % (len(index), N_TEST))
    res = simulate(index)
    counts = {name: {l: int(sum(r["label"] == l and (name == "all" or not r["ambiguous"]) for r in index)) for l in MT.LABELS}
              for name in ("all", "unambiguous")}
    out = {"time": datetime.now(timezone.utc).isoformat(),
           "authorization": "runs/round3/authorizations/round3_uniform_random_and_summary.yaml",
           "definition": "each test tank labelled uniformly at random among the six labels, independently; macro-F1 as in metrics.py",
           "R": R, "seed": SEED, "rng": "numpy default_rng, one integers(0, 6, n_test) call per repetition",
           "class_counts": counts,
           "analytic_approximation": {name: analytic_approximation([r["label"] for r in index if name == "all" or not r["ambiguous"]])
                                      for name in ("all", "unambiguous")},
           "results": res,
           "inputs_sha256": {"test_index": MT._sha(MT.FEAT / "test_index.jsonl")},
           "code_commit": subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip()}
    OUT.write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8", newline="\n")
    REGISTRY.write_text(json.dumps({"files": {"runs/round3/R3-05/uniform_random.json": MT._sha(OUT)},
                                    "test_results_json_unchanged": MT._sha(MT.R5 / "test_results.json")}, indent=1) + "\n",
                        encoding="utf-8", newline="\n")
    print(json.dumps({k: {g: (round(v["mean"], 4), [round(x, 4) for x in v["ci95"]]) for g, v in d.items()}
                      for k, d in res.items()}, indent=1))


if __name__ == "__main__":
    main()
