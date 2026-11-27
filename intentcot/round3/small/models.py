"""R3-02 estimators and validation-only selection (round3_prereg.yaml arms A2-A6).

Selection: each arm, seed and condition picks its grid point / epoch by validation macro-F1 (fixed six
classes); ties go to the earlier grid point, then the earlier epoch. Standardisation is fit on train.
"""
from __future__ import annotations

import copy

import numpy as np

LR_C_GRID = (0.01, 0.1, 1.0, 10.0)
MLP_HIDDEN = ((64,), (128, 64))
MLP_MAX_EPOCHS, MLP_PATIENCE = 200, 20
GRU_HIDDEN = (32, 64, 128)
GRU_MAX_EPOCHS, GRU_PATIENCE = 100, 10
GRU_LR, GRU_BATCH, GRU_DROPOUT, GRU_STATIC_OUT = 1e-3, 128, 0.1, 32
CLASSES = np.arange(6)


def macro_f1(y, p):
    counts = np.zeros((6, 6))
    np.add.at(counts, (np.asarray(y, int), np.asarray(p, int)), 1)
    tp = np.diag(counts)
    denom = counts.sum(axis=1) + counts.sum(axis=0)
    return float(np.divide(2 * tp, denom, out=np.zeros(6), where=denom > 0).mean())


def _scaler(Xtr):
    from sklearn.preprocessing import StandardScaler
    return StandardScaler().fit(Xtr)


def fit_lr(Xtr, ytr, Xva, yva, seed):
    from sklearn.linear_model import LogisticRegression
    sc = _scaler(Xtr)
    tr, va = sc.transform(Xtr), sc.transform(Xva)
    trace, best = [], None
    for c in LR_C_GRID:
        est = LogisticRegression(C=c, solver="lbfgs", max_iter=2000, tol=1e-4, random_state=seed).fit(tr, ytr)
        pred = est.predict(va)
        score = macro_f1(yva, pred)
        trace.append({"C": c, "validation_macro_f1": score, "n_iter": int(est.n_iter_.max())})
        if best is None or score > best[0]:
            best = (score, c, est, pred)
    return {"trace": trace, "selected": {"C": best[1], "validation_macro_f1": best[0], "estimator": "LogisticRegression(lbfgs, multinomial, max_iter 2000)"},
            "model": {"scaler": sc, "estimator": best[2]}, "val_pred": best[3],
            "val_proba": best[2].predict_proba(va)}


def fit_mlp(Xtr, ytr, Xva, yva, seed, max_epochs=MLP_MAX_EPOCHS, patience=MLP_PATIENCE):
    from sklearn.neural_network import MLPClassifier
    sc = _scaler(Xtr)
    tr, va = sc.transform(Xtr), sc.transform(Xva)
    trace, best = [], None
    for hidden in MLP_HIDDEN:
        est = MLPClassifier(hidden_layer_sizes=hidden, activation="relu", solver="adam", alpha=1e-4,
                            batch_size=min(64, len(ytr)), learning_rate_init=1e-3, shuffle=True, random_state=seed)
        stale, local = 0, -1.0
        for epoch in range(1, max_epochs + 1):
            est.partial_fit(tr, ytr, classes=CLASSES)
            pred = est.predict(va)
            score = macro_f1(yva, pred)
            trace.append({"hidden": list(hidden), "epoch": epoch, "validation_macro_f1": score})
            if best is None or score > best[0]:
                best = (score, list(hidden), epoch, copy.deepcopy(est), pred)
            if score > local:
                local, stale = score, 0
            else:
                stale += 1
                if stale >= patience:
                    break
    return {"trace": trace, "selected": {"hidden": best[1], "epoch": best[2], "validation_macro_f1": best[0],
                                         "max_epochs": max_epochs, "patience": patience},
            "model": {"scaler": sc, "estimator": best[3]}, "val_pred": best[4], "val_proba": best[3].predict_proba(va)}


def _gru_net(channels, static_dim, hidden):
    import torch.nn as nn

    class Net(nn.Module):
        def __init__(self):
            super().__init__()
            self.gru = nn.GRU(channels, hidden, num_layers=1, batch_first=True)
            self.static = nn.Linear(static_dim, GRU_STATIC_OUT)
            self.drop = nn.Dropout(GRU_DROPOUT)
            self.out = nn.Linear(hidden + GRU_STATIC_OUT, 6)

        def forward(self, seq, static):
            _, h = self.gru(seq)
            import torch
            return self.out(self.drop(torch.cat([h[-1], torch.relu(self.static(static))], dim=1)))
    return Net()


def _standardise(train, *others, axes):
    mean = train.mean(axis=axes, keepdims=True)
    std = train.std(axis=axes, keepdims=True)
    std = np.where(std > 0, std, 1.0)
    return [(a - mean) / std for a in (train,) + others], mean.squeeze(), std.squeeze()


def fit_gru(seq_tr, st_tr, ytr, seq_va, st_va, yva, seed, max_epochs=GRU_MAX_EPOCHS, patience=GRU_PATIENCE,
            hidden_grid=GRU_HIDDEN):
    import torch
    (s_tr, s_va), s_mean, s_std = _standardise(seq_tr, seq_va, axes=(0, 1))
    (c_tr, c_va), c_mean, c_std = _standardise(st_tr, st_va, axes=0)
    t = lambda a: torch.tensor(a, dtype=torch.float32)  # noqa: E731
    s_tr, s_va, c_tr, c_va, y_tr = t(s_tr), t(s_va), t(c_tr), t(c_va), torch.tensor(ytr, dtype=torch.long)
    trace, best = [], None
    for hidden in hidden_grid:
        torch.manual_seed(seed)
        net = _gru_net(seq_tr.shape[2], st_tr.shape[1], hidden)
        opt = torch.optim.Adam(net.parameters(), lr=GRU_LR)
        gen = torch.Generator().manual_seed(seed)
        stale, local = 0, -1.0
        for epoch in range(1, max_epochs + 1):
            net.train()
            for idx in torch.randperm(len(y_tr), generator=gen).split(GRU_BATCH):
                opt.zero_grad()
                torch.nn.functional.cross_entropy(net(s_tr[idx], c_tr[idx]), y_tr[idx]).backward()
                opt.step()
            net.eval()
            with torch.no_grad():
                logits = net(s_va, c_va)
            pred = logits.argmax(1).numpy()
            score = macro_f1(yva, pred)
            trace.append({"hidden": hidden, "epoch": epoch, "validation_macro_f1": score})
            if best is None or score > best[0]:
                best = (score, hidden, epoch, copy.deepcopy(net.state_dict()), pred, torch.softmax(logits, 1).numpy())
            if score > local:
                local, stale = score, 0
            else:
                stale += 1
                if stale >= patience:
                    break
    model = {"state_dict": best[3], "hidden": best[1], "channels": int(seq_tr.shape[2]), "static_dim": int(st_tr.shape[1]),
             "seq_mean": s_mean, "seq_std": s_std, "static_mean": c_mean, "static_std": c_std}
    return {"trace": trace, "selected": {"hidden": best[1], "epoch": best[2], "validation_macro_f1": best[0],
                                         "max_epochs": max_epochs, "patience": patience, "optimizer": "Adam lr 1e-3",
                                         "batch": GRU_BATCH, "dropout": GRU_DROPOUT},
            "model": model, "val_pred": best[4], "val_proba": best[5]}


def prior(ytr, yva):
    top = int(np.bincount(ytr, minlength=6).argmax())
    pred = np.full(len(yva), top)
    p = np.bincount(yva, minlength=6) / len(yva)
    uniform = float(np.mean(2 * p / 6 / (p + 1 / 6)))
    return {"trace": [], "selected": {"majority_label_index": top, "validation_macro_f1": macro_f1(yva, pred),
                                      "uniform_random_expected_macro_f1": uniform}, "model": None, "val_pred": pred,
            "val_proba": None}
