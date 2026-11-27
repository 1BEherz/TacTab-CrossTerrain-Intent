"""A7-cal (supplement_v1_addendum2 section 7, exploratory): contextual calibration of the zero-shot scores.

Three content-free prompts replace the observation block of the A7 prompt (everything after the first line and
before "Definitions:") by "N/A", "" and "[MASK]". Their six label scores, as softmax probabilities over the six
labels, are averaged into a prior q; a sample's calibrated score is log softmax(scores) - log q.
"""
from __future__ import annotations

import numpy as np

from intentcot.round3 import features as R

CONTENT_FREE = (("cf_na", "N/A"), ("cf_empty", ""), ("cf_mask", "[MASK]"))


def content_free_prompts(T=16):
    head = "A red tank was observed for %d frames (about 0.71 s apart)." % T
    tail = ["Definitions:"] + ["- %s: %s" % (lab, R.DEFINITIONS[lab]) for lab in R.LABELS]
    tail.append("Which terrain function is the tank carrying out? Answer with one of: %s." % ", ".join(R.LABELS))
    return [{"sample_id": sid, "prompt_definitions": "\n".join([head, text] + tail)} for sid, text in CONTENT_FREE]


def _log_softmax(scores):
    s = np.asarray(scores, float)
    s = s - s.max(axis=-1, keepdims=True)
    return s - np.log(np.exp(s).sum(axis=-1, keepdims=True))


def prior(cf_scores):
    p = np.exp(_log_softmax(np.asarray(cf_scores, float)))
    return p.mean(axis=0)


def calibrate(rows, q):
    """rows with six scores -> rows with the calibrated prediction (label order R.LABELS)."""
    logq = np.log(np.asarray(q, float))
    out = []
    for r in rows:
        cal = _log_softmax(r["scores"]) - logq
        out.append(dict(r, cal_scores=[float(x) for x in cal], pred=R.LABELS[int(np.argmax(cal))]))
    return out
