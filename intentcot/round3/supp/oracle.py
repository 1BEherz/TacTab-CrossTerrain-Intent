"""Rule oracles O1 (planner-informed upper reference) and O2 (observables only); supplement_v1 section 1,
details in supplement_v1_addendum2 section 4.

Both recompute the planner's candidate goals (tools/terrain_function_v2.goal_candidates + separate) and pick the
function whose candidates make the observed path s -> p the smallest detour, D(s,p) + D(p,c) - D(s,c), with D the
4-neighbour BFS distance on the planner's inner grid (cap 200).
"""
from __future__ import annotations

import math
import sys

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra

from intentcot.round3 import closed

for _p in ("tools", "experiments"):
    if str(closed.ROOT / _p) not in sys.path:
        sys.path.insert(0, str(closed.ROOT / _p))
import terrain_function_v2 as V  # noqa: E402

FUNCTIONS = V.FUNCTIONS
CAP = 200
TIE = 0.25


def cell(x, y):
    return (math.floor(x), math.floor(y))


class Distances:
    """BFS distances from a cell on `inner` (cap like run_sc2_terrain_function_v1.bfs), cached per source."""

    def __init__(self, inner, cap=CAP):
        self.inner = np.asarray(inner, bool)
        self.cap = cap
        H, W = self.inner.shape
        self.shape = (H, W)
        idx = -np.ones((H, W), np.int64)
        ys, xs = np.nonzero(self.inner)
        idx[ys, xs] = np.arange(len(ys))
        self.idx, self.ys, self.xs = idx, ys, xs
        rows, cols = [], []
        for dy, dx in ((0, 1), (1, 0)):
            a = self.inner[:H - dy, :W - dx] & self.inner[dy:, dx:]
            yy, xx = np.nonzero(a)
            rows.append(idx[yy, xx])
            cols.append(idx[yy + dy, xx + dx])
        r, c = np.concatenate(rows), np.concatenate(cols)
        n = len(ys)
        self.graph = csr_matrix((np.ones(2 * len(r)), (np.concatenate([r, c]), np.concatenate([c, r]))), shape=(n, n))
        self.cache = {}

    def from_cell(self, c):
        c = (int(c[0]), int(c[1]))
        if c in self.cache:
            return self.cache[c]
        H, W = self.shape
        out = np.full((H, W), np.inf)
        x, y = c
        if 0 <= x < W and 0 <= y < H and self.inner[y, x]:
            d = dijkstra(self.graph, directed=False, indices=int(self.idx[y, x]), unweighted=True, limit=self.cap)
            out[self.ys, self.xs] = d
        self.cache[c] = out
        return out


def _at(grid, c):
    H, W = grid.shape
    x, y = c
    return grid[y, x] if 0 <= x < W and 0 <= y < H else np.inf


def _near(p, cells):
    return min(math.dist(p, cell(q["x"], q["y"])) for q in cells)


def _nearest_function(avail, cands, p):
    usable = [f for f in avail if cands.get(f)]
    if not usable:
        return None
    return min(usable, key=lambda f: (_near(p, cands[f]), FUNCTIONS.index(f)))


def decide(avail, cands, s, p, dist):
    """(label, mode); mode is score, fallback_unreachable, fallback_noscore or fallback_empty."""
    if not avail:
        return FUNCTIONS[0], "fallback_empty"
    ds = dist.from_cell(s)
    dsp = _at(ds, p)
    if not np.isfinite(dsp):
        f = _nearest_function(avail, cands, p)
        return (f or FUNCTIONS[0]), "fallback_unreachable"
    dp = dist.from_cell(p)
    cost = {}
    for f in avail:
        vals = []
        for q in cands.get(f) or []:
            c = cell(q["x"], q["y"])
            a, b = _at(ds, c), _at(dp, c)
            if np.isfinite(a) and np.isfinite(b):
                vals.append(dsp + b - a)
        if vals:
            cost[f] = min(vals)
    if not cost:
        f = _nearest_function(avail, cands, p)
        return (f or FUNCTIONS[0]), "fallback_noscore"
    low = min(cost.values())
    near = [f for f in FUNCTIONS if f in cost and cost[f] <= low + TIE]
    return min(near, key=lambda f: (_near(p, cands[f]), FUNCTIONS.index(f))), "score"


def o1_inputs(rec, k):
    s = cell(*rec["tanks"][k]["spawn"])
    blues = [cell(*b) for b in rec["blue"]]
    return s, blues[k], blues, list(rec["forward"])


def o2_inputs(rec, k):
    r0 = rec["red_true"][0][k]
    s = cell(r0["x"], r0["y"])
    blues = [cell(b["x"], b["y"]) for b in rec["frames"][0]["blue"]]
    paired = min(range(len(blues)), key=lambda i: (math.dist(s, blues[i]), i))
    centre = np.mean(np.array(blues, float), axis=0) - np.array(s, float)
    norm = float(np.hypot(*centre))
    fwd = [float(v) for v in centre / norm] if norm >= 1e-6 else [1.0, 0.0]
    return s, blues[paired], blues, fwd


def end_cell(rec, k, T):
    o = rec["red_true"][T - 1][k]
    return cell(o["x"], o["y"])


def check_o1(cands, avail, tank):
    if list(avail) != list(tank["available"]) or cands.get(tank["label"]) != tank["candidates"]:
        raise ValueError("O1 recomputation differs from the recorded plan (available %s vs %s)"
                         % (list(avail), tank["available"]))


def tank_candidates(m, rec, k, kind, cfg=None, check=True):
    """cfg: a tools/terrain_function_v2_shift configuration (None = the v2 planner); check: O1 must reproduce the
    recorded plan (off only for original-parameter O1 on planner-shift records)."""
    s, blue, blues, fwd = (o1_inputs if kind == "O1" else o2_inputs)(rec, k)
    if cfg is None:
        cands = V.goal_candidates(m, s, blue, blues, fwd)
        avail, _ = V.separate(cands)
    else:
        import terrain_function_v2_shift as SH
        cands = SH.goal_candidates(m, s, blue, blues, fwd, cfg)
        avail, _ = V.separate(cands, top=cfg["top"])
    if kind == "O1" and check:
        check_o1(cands, avail, rec["tanks"][k])
    elif not avail:
        avail = [f for f in FUNCTIONS if cands.get(f)]
    return s, cands, list(avail)


def predict_records(m, records, windows, kinds=("O1", "O2"), cfg=None, check=True, tag=None):
    """Rows {sample_id, label, ambiguous, kind, T, pred, mode} for every tank, kind and window."""
    dist = Distances(m["inner"])
    rows = []
    for rec in records:
        for k, tank in enumerate(rec["tanks"]):
            sid = "%s/%d/%d" % (rec["map"], rec["seed"], k)
            for kind in kinds:
                s, cands, avail = tank_candidates(m, rec, k, kind, cfg=cfg, check=check)
                for T in windows:
                    pred, mode = decide(avail, cands, s, end_cell(rec, k, T), dist)
                    rows.append({"sample_id": sid, "label": tank["label"],
                                 "ambiguous": bool(tank["ambiguity"]["ambiguous"]), "kind": tag or kind, "T": T,
                                 "pred": pred, "mode": mode})
    return rows
