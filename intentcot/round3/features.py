"""Round 3 feature extraction, exactly as frozen in runs/round3/prereg/feature_spec_v1.md.

One sample is one red tank of one collection-v2 episode. Every arm receives the same information: per-frame
channels in a tank-centred frame (origin = first observed position, forward = toward the blue centroid, mirror
canonicalised), plus a 9 x 9 static terrain patch. Plan fields are never read.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

LABELS = ("gain_height", "occupy_high", "exposed_approach", "open_flank", "hold_choke", "break_contact")
CHANNELS = ("fwd", "lat", "dh", "dh_blue", "dist_blue", "d_dist_blue", "speed", "ramp", "pathable_frac", "interior")
CHANNELS_NATURAL = CHANNELS + ("seen",)
CONDITIONS = ("full", "natural")
LEVEL = 16.0
PATCH_HALF, PATCH_STEP = 4, 2
PATCH_SIDE = 2 * PATCH_HALF + 1
INTEGER_CHANNELS = ("ramp", "interior", "seen")
SPEED = CHANNELS.index("speed")

DEFINITIONS = {
    "gain_height": "drive to the nearest reachable cell clearly higher than the start (at least half a cliff level).",
    "occupy_high": "drive into the interior of the highest plateau nearby, at least 4 cells away; if already on "
                   "the top level, move to the part of it nearest the enemy.",
    "exposed_approach": "drive by the most direct route to a point within 7 cells of an enemy tank.",
    "open_flank": "move at least 8 cells sideways, toward the more open side, while moving 4 to 16 cells forward.",
    "hold_choke": "drive to the narrowest passage between 30% and 70% of the way toward the enemy.",
    "break_contact": "drive away from the enemy, without climbing, to a point at least 6 cells farther from it "
                     "than the start.",
}


def _observation(rec, k, i, condition):
    return rec["red_true"][i][k] if condition == "full" else rec["frames"][i]["red"][k]


def _xy(o):
    return np.array([float(o["x"]), float(o["y"])])


def _blue(rec, i):
    return np.array([[float(b["x"]), float(b["y"])] for b in rec["frames"][i]["blue"]])


def tank_features(rec, k, grids, T=16, condition="full", need_ambiguity=True):
    """Spec sections 2-4 for tank k. grids: {"pathing", "height"} arrays indexed [y, x] (the map's grids_eff)."""
    if condition not in CONDITIONS:
        raise ValueError("unknown condition %r" % condition)
    channels = CHANNELS if condition == "full" else CHANNELS_NATURAL
    obs = [_observation(rec, k, i, condition) for i in range(T)]
    seen = [o is not None for o in obs]
    if condition == "full" and not all(seen):
        raise ValueError("full condition with a missing frame in %s/%s" % (rec["map"], rec["seed"]))
    out = {"sample_id": "%s/%d/%d" % (rec["map"], rec["seed"], k), "label": rec["tanks"][k]["label"],
           "condition": condition, "T": T, "channels": channels,
           "ambiguous": bool(rec["tanks"][k]["ambiguity"]["ambiguous"]) if need_ambiguity else None}
    seq = np.zeros((T, len(channels)))
    patch = np.zeros(2 * PATCH_SIDE * PATCH_SIDE)
    visible = [i for i in range(T) if seen[i]]
    if not visible:
        out.update(seq=seq, patch=patch, never_seen=1)
        return out
    i0, i1 = visible[0], visible[-1]
    p0, h0 = _xy(obs[i0]), float(obs[i0]["height"])
    toward = _blue(rec, i0).mean(axis=0) - p0
    norm = math.hypot(*toward)
    u = toward / norm if norm >= 1e-6 else np.array([1.0, 0.0])
    v = np.array([-u[1], u[0]])
    if (_xy(obs[i1]) - p0) @ v < 0:
        v = -v
    d0, last = None, None
    for i in range(i0, T):
        if seen[i]:
            p = _xy(obs[i])
            h = float(obs[i]["height"])
            blue_h = float(np.mean([float(b["height"]) for b in rec["frames"][i]["blue"]]))
            dist = float(np.min(np.hypot(*(_blue(rec, i) - p).T)))
            d0 = dist if d0 is None else d0
            speed = float(math.hypot(*(p - _xy(obs[i - 1])))) if i > i0 and seen[i - 1] else 0.0
            row = [(p - p0) @ u, (p - p0) @ v, (h - h0) / LEVEL, (h - blue_h) / LEVEL, dist, dist - d0, speed,
                   float(obs[i]["ramp"]), float(obs[i]["pathable_frac"]), float(obs[i]["interior"])]
            if condition == "natural":
                row.append(1.0)
            last = np.array(row, float)
            seq[i] = last
        else:
            seq[i] = last
            seq[i, SPEED] = 0.0
            seq[i, -1] = 0.0
    height, pathing = grids["height"], grids["pathing"]
    for r, a in enumerate(range(PATCH_HALF, -PATCH_HALF - 1, -1)):
        for c, b in enumerate(range(-PATCH_HALF, PATCH_HALF + 1)):
            q = p0 + PATCH_STEP * a * u + PATCH_STEP * b * v
            x, y = math.floor(q[0]), math.floor(q[1])
            if 0 <= y < height.shape[0] and 0 <= x < height.shape[1]:
                patch[r * PATCH_SIDE + c] = (float(height[y, x]) - h0) / LEVEL
                patch[PATCH_SIDE * PATCH_SIDE + r * PATCH_SIDE + c] = float(pathing[y, x])
    out.update(seq=seq, patch=patch, never_seen=0)
    return out


def _static(f):
    return np.concatenate([f["patch"], [f["never_seen"]]]) if f["condition"] == "natural" else f["patch"].copy()


def encode_lr(f):
    return np.concatenate([f["seq"].ravel(), _static(f)])


def encode_mlp(f):
    s = f["seq"]
    return np.concatenate([s.mean(axis=0), s.min(axis=0), s.max(axis=0), s[0], s[-1], s[-1] - s[0], _static(f)])


def encode_gru(f):
    return f["seq"].copy(), _static(f)


def encode_visibility(f):
    if f["condition"] != "natural":
        raise ValueError("the visibility-only encoding exists only under the natural condition")
    return np.concatenate([f["seq"][:, -1], [f["never_seen"]]])


def _num(name, value):
    if name in INTEGER_CHANNELS:
        return str(int(round(value)))
    return "%.1f" % (round(float(value), 1) + 0.0)


def prompt_text(f, definitions=False):
    """Spec section 5 text for A1 (definitions=False) and A7 (definitions=True)."""
    T = f["T"]
    lines = ["A red tank was observed for %d frames (about 0.71 s apart)." % T]
    if f["never_seen"]:
        lines.append("The tank was not seen in any frame.")
    else:
        lines += ["Positions are in map cells relative to where the tank was first observed: fwd points toward the "
                  "blue tanks, lat is sideways.",
                  "Heights are in cliff levels (16 height units) relative to that point.",
                  "frame " + " ".join(f["channels"])]
        lines += ["%d %s" % (i, " ".join(_num(c, f["seq"][i, j]) for j, c in enumerate(f["channels"])))
                  for i in range(T)]
        lines += ["Terrain around the first observed point (9 x 9 points, 2 cells apart; top row is farthest "
                  "forward, bottom row is behind; left to right is the lat direction).",
                  "Each entry is the height level relative to the tank, or # if impassable:"]
        n = PATCH_SIDE * PATCH_SIDE
        for r in range(PATCH_SIDE):
            cells = []
            for c in range(PATCH_SIDE):
                j = r * PATCH_SIDE + c
                cells.append("#" if f["patch"][n + j] == 0 else _num("height", f["patch"][j]))
            lines.append(" ".join(cells))
    if definitions:
        lines.append("Definitions:")
        lines += ["- %s: %s" % (lab, DEFINITIONS[lab]) for lab in LABELS]
    lines.append("Which terrain function is the tank carrying out? Answer with one of: %s." % ", ".join(LABELS))
    return "\n".join(lines)


def load_grids(work_root, name):
    z = np.load(Path(work_root) / "maps" / name / "grids_eff.npz")
    return {"pathing": z["pathing"], "height": z["height"]}


def load_split(split_name, split, data_root, allow_test=False):
    """Episode records of one split, maps in split order, episodes by seed. Test maps need allow_test=True, which
    only the test-stage code may pass after the preregistered gate."""
    if split_name == "test" and not allow_test:
        raise PermissionError("test maps are closed until the preregistered test gate")
    records = []
    for name in split[split_name]:
        paths = sorted((Path(data_root) / name / "episodes").glob("*.json"), key=lambda p: int(p.stem))
        records += [json.loads(p.read_text(encoding="utf-8")) for p in paths]
    return records


def check_counts(counts, expected):
    """Stop rule: tank counts per split must equal the preregistered numbers."""
    bad = {s: (n, expected[s]) for s, n in counts.items() if n != expected[s]}
    if bad:
        raise ValueError("tank count mismatch (got, expected): %s" % bad)
