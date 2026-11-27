"""A8 static baseline inputs (supplement_v1 section 2, addendum 2 section 2): frame-0 values of dh_blue, dist_blue,
ramp, pathable_frac, interior plus the 162 terrain-patch values, from the full-observation feature arrays."""
from __future__ import annotations

import numpy as np

from intentcot.round3.features import CHANNELS

FRAME0 = ("dh_blue", "dist_blue", "ramp", "pathable_frac", "interior")
INDEX = [CHANNELS.index(c) for c in FRAME0]


def encode_a8(arr):
    seq, patch = np.asarray(arr["seq"]), np.asarray(arr["patch"])
    if seq.shape[2] != len(CHANNELS):
        raise ValueError("A8 uses the full-observation channels only")
    return np.concatenate([seq[:, 0, INDEX], patch], axis=1)
