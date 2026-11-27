"""R3-02 inputs: the R3-01 feature arrays (train / validation only) and the frozen per-arm encodings.

Encodings are the per-sample functions of intentcot/round3/features.py (feature_spec_v1 section 5)
applied to every row, so the small models see exactly what the specification defines.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from intentcot.round3 import closed
from intentcot.round3 import features as R

CONDITIONS = {"primary": ("full", 16), "S5": ("full", 8), "S4": ("natural", 16)}
SPLITS = ("train", "validation")


def npz_path(data_dir, split, condition):
    if split not in SPLITS:
        raise ValueError("only train / validation features are read here, not %r" % split)
    obs, T = CONDITIONS[condition]
    return Path(data_dir) / ("%s_%s_T%d.npz" % (split, obs, T))


def load_file(path, obs, guard=None):
    path = Path(path)
    (guard or closed.GUARD).check(path)
    if path.name.startswith("test"):
        raise ValueError("test features are not read by training or selection code: %s" % path)
    with np.load(path) as z:
        arr = {k: z[k] for k in ("sample_id", "label", "seq", "patch", "never_seen")}
    arr["obs"] = obs
    return arr


def load(data_dir, split, condition):
    return load_file(npz_path(data_dir, split, condition), CONDITIONS[condition][0])


def feature_dict(arr, i):
    return {"seq": arr["seq"][i], "patch": arr["patch"][i], "never_seen": int(arr["never_seen"][i]),
            "condition": arr["obs"]}


def encode(arr, kind):
    rows = [feature_dict(arr, i) for i in range(len(arr["label"]))]
    if kind == "lr":
        return np.stack([R.encode_lr(f) for f in rows])
    if kind == "mlp":
        return np.stack([R.encode_mlp(f) for f in rows])
    if kind == "vis":
        return np.stack([R.encode_visibility(f) for f in rows])
    if kind == "gru":
        pairs = [R.encode_gru(f) for f in rows]
        return np.stack([p[0] for p in pairs]), np.stack([p[1] for p in pairs])
    raise ValueError("unknown encoding %r" % kind)
