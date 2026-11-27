"""X7-PF: TabPFN v2 (Hollmann et al., Nature 2025) by in-context learning (supplement_v1_addendum9 section 3.6;
runs/round3/X7/implementation_note.md section 9).

Rows are the A4 inputs standardised as A4, the sequence flattened time-major (t0's C channels, t1's C channels, ...)
followed by the static vector. tabpfn 10.0.0, ModelVersion.V2 defaults, the local copy of the default V2 checkpoint.
The saved "model" holds the context rows (standardised), their labels, the configuration and the checkpoint SHA; test-time
prediction refits on that context with the same seed.
"""
from __future__ import annotations

import hashlib
import os
from pathlib import Path

import numpy as np

from intentcot.round3.small import models as M
from intentcot.round3.x5 import models as X5
from intentcot.round3.x5.infer import _apply_norm as apply_norm

macro_f1 = M.macro_f1
N_CLASSES = 6
PF_CONTEXT = 10000
PF_GRID = ({"context": PF_CONTEXT, "ignore_pretraining_limits": False},
           {"context": "all", "ignore_pretraining_limits": True})
# desktop copy; on mu72 X7_TABPFN_CKPT points to the server copy (implementation note supplement 3; SHA still checked)
PF_CKPT = Path(os.environ.get("X7_TABPFN_CKPT", "C:/Users/user/models/tabpfn_v2/tabpfn-v2-classifier-finetuned-zk73skhh.ckpt"))
PF_CKPT_SHA256 = "cf8c519c01eaf1613ee91239006d57b1c806ff5f23ac1aeb1315ba1015210e49"
TABPFN_VERSION = "10.0.0"


def rows(seq, static):
    """(n, T, C), (n, S) -> (n, T * C + S), time-major."""
    return np.concatenate([seq.reshape(len(seq), -1), static], axis=1).astype(np.float32)


def context_rows(y, seed, size=PF_CONTEXT):
    """Stratified subsample: class c gets floor(size * n_c / n) rows, the remaining places go to the largest fractional
    parts (ties to the lower class); rows drawn per class in class order with one default_rng(seed). Sorted indices."""
    y = np.asarray(y)
    n = len(y)
    if size >= n:
        return np.arange(n)
    counts = np.array([np.sum(y == c) for c in range(N_CLASSES)])
    exact = size * counts / n
    take = np.floor(exact).astype(int)
    frac = exact - take
    for c in sorted(range(N_CLASSES), key=lambda c: (-frac[c], c))[:size - take.sum()]:
        take[c] += 1
    rng = np.random.default_rng(seed)
    picked = [rng.choice(np.flatnonzero(y == c), take[c], replace=False) for c in range(N_CLASSES)]
    return np.sort(np.concatenate(picked))


def check_checkpoint(path=PF_CKPT):
    p = Path(path)
    if not p.is_file() or hashlib.sha256(p.read_bytes()).hexdigest() != PF_CKPT_SHA256:
        return ["TabPFN v2 checkpoint %s missing or SHA differs" % p]
    return []


def classifier(seed, ignore_pretraining_limits, device, ckpt=PF_CKPT):
    from tabpfn import TabPFNClassifier
    from tabpfn.constants import ModelVersion
    return TabPFNClassifier.create_default_for_version(ModelVersion.V2, model_path=str(ckpt), device=device,
                                                       random_state=seed,
                                                       ignore_pretraining_limits=ignore_pretraining_limits)


def _predict(clf, X):
    proba = clf.predict_proba(X)
    return np.asarray(clf.classes_)[proba.argmax(1)], proba


def fit_pf(seq_tr, st_tr, ytr, seq_va, st_va, yva, seed, grid=PF_GRID, device="cuda", context_size=PF_CONTEXT,
           ckpt=PF_CKPT):
    (s_tr, s_va), (c_tr, c_va), norm = X5.standardise_inputs(seq_tr, st_tr, (seq_va,), (st_va,))
    X_tr, X_va = rows(s_tr, c_tr), rows(s_va, c_va)
    ytr = np.asarray(ytr)
    trace, best = [], None
    for gi, g in enumerate(grid):
        idx = np.arange(len(ytr)) if g["context"] == "all" else context_rows(ytr, seed, context_size)
        clf = classifier(seed, g["ignore_pretraining_limits"], device, ckpt)
        clf.fit(X_tr[idx], ytr[idx])
        pred, proba = _predict(clf, X_va)
        score = macro_f1(yva, pred)
        params = {k: (v if isinstance(v, (int, float, str, bool, type(None))) else repr(v)) for k, v in clf.get_params().items()}
        n_est = getattr(clf, "n_estimators_", None) or getattr(clf, "n_estimators", None)
        trace.append(dict(g, grid_index=gi, context_rows=int(len(idx)), validation_macro_f1=score,
                          n_estimators=(n_est if isinstance(n_est, (int, str)) else repr(n_est))))
        if best is None or score > best[0]:
            best = (score, gi, idx, pred, proba, params)
    score, gi, idx, pred, proba, params = best
    g = grid[gi]
    model = dict(norm, kind="X7-PF", config=dict(g), seed=int(seed), context_index=idx.tolist(),
                 context_X=X_tr[idx], context_y=ytr[idx], ckpt_sha256=PF_CKPT_SHA256, tabpfn=TABPFN_VERSION,
                 T=int(seq_tr.shape[1]), channels=int(seq_tr.shape[2]), static_dim=int(st_tr.shape[1]))
    selected = dict(g, grid_index=gi, epoch=0, validation_macro_f1=score, context_rows=int(len(idx)), params=params,
                    n_estimators=trace[gi]["n_estimators"], ckpt_sha256=PF_CKPT_SHA256, tabpfn=TABPFN_VERSION)
    return {"trace": trace, "selected": selected, "model": model, "val_pred": pred, "val_proba": proba}


def predict_pf(model, seq, static, device="cuda", ckpt=PF_CKPT):
    if model["ckpt_sha256"] != PF_CKPT_SHA256:
        raise ValueError("TabPFN checkpoint SHA differs from the saved model")
    s, c = apply_norm(model, seq, static)
    clf = classifier(model["seed"], model["config"]["ignore_pretraining_limits"], device, ckpt)
    clf.fit(model["context_X"], model["context_y"])
    return _predict(clf, rows(s, c))[0]
