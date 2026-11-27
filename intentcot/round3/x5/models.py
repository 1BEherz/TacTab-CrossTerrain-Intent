"""X5 estimators and validation-only selection (supplement_v1_addendum7 section 3; runs/round3/X5/implementation_note.md).

Training only: nothing here loads saved weights (a unit test parses this module). Inputs are the A4 GRU encoding
(small.data.encode(arr, "gru")) standardised exactly as A4 (small.models._standardise, train statistics).
Selection: strictly greater validation macro-F1 replaces the current best, so ties keep the earlier grid point
(then the earlier epoch).
"""
from __future__ import annotations

import copy

import numpy as np

from intentcot.round3.small import models as M

# X5-TF grid in tie order: d_model outer, then layers, then learning rate.
TF_D_MODEL = (32, 64)
TF_LAYERS = (1, 2)
TF_LR = (1e-3, 3e-4)
TF_GRID = tuple({"d_model": d, "layers": n, "lr": lr} for d in TF_D_MODEL for n in TF_LAYERS for lr in TF_LR)
TF_HEADS, TF_DROPOUT, TF_STATIC_OUT, TF_POS_STD = 4, 0.1, 32, 0.02
TF_BATCH, TF_MAX_EPOCHS, TF_PATIENCE = 128, 100, 10

# X5-MR
MR_ALPHAS = (1e-3, 1e-2, 1e-1, 1.0, 10.0, 100.0, 1000.0)
MR_NUM_KERNELS, MR_MAX_DILATIONS = 10000, 32
MR_VERSIONS = {"sktime": "0.38.5", "numba": "0.61.2", "llvmlite": "0.44.0", "scikit-base": "0.12.6"}

macro_f1 = M.macro_f1
standardise = M._standardise


def standardise_inputs(seq_tr, st_tr, seq_others=(), st_others=()):
    """A4 standardisation: sequence per channel over (sample, time), static per dimension, train statistics, std 0 -> 1."""
    seqs, s_mean, s_std = standardise(seq_tr, *seq_others, axes=(0, 1))
    sts, c_mean, c_std = standardise(st_tr, *st_others, axes=0)
    return seqs, sts, {"seq_mean": s_mean, "seq_std": s_std, "static_mean": c_mean, "static_std": c_std}


# ---------------------------------------------------------------- X5-TF

def tf_net(channels, static_dim, T, d_model, layers):
    import torch
    import torch.nn as nn

    class Net(nn.Module):
        def __init__(self):
            super().__init__()
            self.proj = nn.Linear(channels, d_model)
            self.pos = nn.Parameter(torch.zeros(1, T, d_model))
            nn.init.normal_(self.pos, mean=0.0, std=TF_POS_STD)
            layer = nn.TransformerEncoderLayer(d_model, nhead=TF_HEADS, dim_feedforward=2 * d_model, dropout=TF_DROPOUT,
                                               activation="relu", batch_first=True, norm_first=False)
            self.encoder = nn.TransformerEncoder(layer, num_layers=layers, enable_nested_tensor=False)
            self.static = nn.Linear(static_dim, TF_STATIC_OUT)
            self.drop = nn.Dropout(TF_DROPOUT)
            self.out = nn.Linear(d_model + TF_STATIC_OUT, 6)

        def forward(self, seq, static):
            h = self.encoder(self.proj(seq) + self.pos).mean(dim=1)
            return self.out(self.drop(torch.cat([h, torch.relu(self.static(static))], dim=1)))
    return Net()


def fit_tf(seq_tr, st_tr, ytr, seq_va, st_va, yva, seed, max_epochs=TF_MAX_EPOCHS, patience=TF_PATIENCE, grid=TF_GRID):
    import torch
    (s_tr, s_va), (c_tr, c_va), norm = standardise_inputs(seq_tr, st_tr, (seq_va,), (st_va,))
    t = lambda a: torch.tensor(a, dtype=torch.float32)  # noqa: E731
    s_tr, s_va, c_tr, c_va, y_tr = t(s_tr), t(s_va), t(c_tr), t(c_va), torch.tensor(ytr, dtype=torch.long)
    T, channels, static_dim = seq_tr.shape[1], seq_tr.shape[2], st_tr.shape[1]
    trace, best = [], None
    for gi, g in enumerate(grid):
        torch.manual_seed(seed)
        net = tf_net(channels, static_dim, T, g["d_model"], g["layers"])
        opt = torch.optim.Adam(net.parameters(), lr=g["lr"])
        gen = torch.Generator().manual_seed(seed)
        stale, local = 0, -1.0
        for epoch in range(1, max_epochs + 1):
            net.train()
            for idx in torch.randperm(len(y_tr), generator=gen).split(TF_BATCH):
                opt.zero_grad()
                torch.nn.functional.cross_entropy(net(s_tr[idx], c_tr[idx]), y_tr[idx]).backward()
                opt.step()
            net.eval()
            with torch.no_grad():
                logits = net(s_va, c_va)
            pred = logits.argmax(1).numpy()
            score = macro_f1(yva, pred)
            trace.append(dict(g, grid_index=gi, epoch=epoch, validation_macro_f1=score))
            if best is None or score > best[0]:
                best = (score, gi, epoch, copy.deepcopy(net.state_dict()), pred, torch.softmax(logits, 1).numpy())
            if score > local:
                local, stale = score, 0
            else:
                stale += 1
                if stale >= patience:
                    break
    g = grid[best[1]]
    model = dict(norm, state_dict=best[3], d_model=g["d_model"], layers=g["layers"], T=int(T), channels=int(channels),
                 static_dim=int(static_dim))
    selected = dict(g, grid_index=best[1], epoch=best[2], validation_macro_f1=best[0], max_epochs=max_epochs,
                    patience=patience, batch=TF_BATCH, optimizer="Adam (default betas, no weight decay)")
    return {"trace": trace, "selected": selected, "model": model, "val_pred": best[4], "val_proba": best[5]}


# ---------------------------------------------------------------- X5-MR

def check_mr_versions():
    import importlib.metadata as md
    found = {}
    for name in MR_VERSIONS:
        try:
            found[name] = md.version(name)
        except md.PackageNotFoundError:
            found[name] = None
    bad = {k: (found[k], v) for k, v in MR_VERSIONS.items() if found[k] != v}
    if bad:
        raise RuntimeError("MiniRocket library versions differ from the implementation note: %r" % bad)
    return found


def minirocket(seed):
    from sktime.transformations.panel.rocket import MiniRocketMultivariate
    return MiniRocketMultivariate(num_kernels=MR_NUM_KERNELS, max_dilations_per_kernel=MR_MAX_DILATIONS, n_jobs=1,
                                  random_state=seed)


def mr_panel(seq_std):
    """(n, T, C) standardised sequence -> (n, C, T) float64 for sktime."""
    return np.ascontiguousarray(np.transpose(np.asarray(seq_std, np.float64), (0, 2, 1)))


def mr_features(transform, seq_std):
    return np.asarray(transform.transform(mr_panel(seq_std)), dtype=np.float64)


def fit_mr(seq_tr, st_tr, ytr, seq_va, st_va, yva, seed, alphas=MR_ALPHAS):
    from sklearn.linear_model import RidgeClassifier
    from sklearn.preprocessing import StandardScaler
    (s_tr, s_va), (c_tr, c_va), norm = standardise_inputs(seq_tr, st_tr, (seq_va,), (st_va,))
    rocket = minirocket(seed).fit(mr_panel(s_tr))
    f_tr, f_va = mr_features(rocket, s_tr), mr_features(rocket, s_va)
    scaler = StandardScaler().fit(f_tr)
    X_tr = np.concatenate([scaler.transform(f_tr), c_tr], axis=1)
    X_va = np.concatenate([scaler.transform(f_va), c_va], axis=1)
    trace, best = [], None
    for ai, alpha in enumerate(alphas):
        est = RidgeClassifier(alpha=alpha, fit_intercept=True, solver="auto").fit(X_tr, ytr)
        pred = est.predict(X_va)
        score = macro_f1(yva, pred)
        trace.append({"alpha": alpha, "alpha_index": ai, "validation_macro_f1": score})
        if best is None or score > best[0]:
            best = (score, ai, est, pred)
    model = dict(norm, rocket=rocket, feature_scaler=scaler, ridge=best[2], n_minirocket_features=int(f_tr.shape[1]))
    selected = {"alpha": alphas[best[1]], "alpha_index": best[1], "validation_macro_f1": best[0],
                "n_minirocket_features": int(f_tr.shape[1]), "n_features": int(X_tr.shape[1]),
                "num_kernels": MR_NUM_KERNELS, "max_dilations_per_kernel": MR_MAX_DILATIONS}
    return {"trace": trace, "selected": selected, "model": model, "val_pred": best[3], "val_proba": None}
