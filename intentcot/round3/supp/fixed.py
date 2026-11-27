"""Fixed-hyperparameter fits for the leave-one-map-out check (addendum 2 section 5): same estimators, seeds and
training loops as intentcot/round3/small/models.py, a fixed number of epochs and no validation data."""
from __future__ import annotations

import numpy as np

from intentcot.round3.small import models as M


def lr_fixed(X, y, C, seed=0):
    from sklearn.linear_model import LogisticRegression
    sc = M._scaler(X)
    est = LogisticRegression(C=C, solver="lbfgs", max_iter=2000, tol=1e-4, random_state=seed).fit(sc.transform(X), y)
    return {"model": {"scaler": sc, "estimator": est}}


def mlp_fixed(X, y, hidden, epochs, seed=0):
    from sklearn.neural_network import MLPClassifier
    sc = M._scaler(X)
    tr = sc.transform(X)
    est = MLPClassifier(hidden_layer_sizes=tuple(hidden), activation="relu", solver="adam", alpha=1e-4,
                        batch_size=min(64, len(y)), learning_rate_init=1e-3, shuffle=True, random_state=seed)
    for _ in range(epochs):
        est.partial_fit(tr, y, classes=M.CLASSES)
    return {"model": {"scaler": sc, "estimator": est}}


def gru_fixed(seq, static, y, hidden, epochs, seed=0):
    import torch
    (s_tr,), s_mean, s_std = M._standardise(seq, axes=(0, 1))
    (c_tr,), c_mean, c_std = M._standardise(static, axes=0)
    t = lambda a: torch.tensor(a, dtype=torch.float32)  # noqa: E731
    s_tr, c_tr, y_tr = t(s_tr), t(c_tr), torch.tensor(y, dtype=torch.long)
    torch.manual_seed(seed)
    net = M._gru_net(seq.shape[2], static.shape[1], hidden)
    opt = torch.optim.Adam(net.parameters(), lr=M.GRU_LR)
    gen = torch.Generator().manual_seed(seed)
    for _ in range(epochs):
        net.train()
        for idx in torch.randperm(len(y_tr), generator=gen).split(M.GRU_BATCH):
            opt.zero_grad()
            torch.nn.functional.cross_entropy(net(s_tr[idx], c_tr[idx]), y_tr[idx]).backward()
            opt.step()
    model = {"state_dict": net.state_dict(), "hidden": hidden, "channels": int(seq.shape[2]),
             "static_dim": int(static.shape[1]), "seq_mean": s_mean, "seq_std": s_std, "static_mean": c_mean,
             "static_std": c_std}
    return {"model": model}


def gru_predict(model, seq, static, proba=False):
    import torch
    net = M._gru_net(model["channels"], model["static_dim"], model["hidden"])
    net.load_state_dict(model["state_dict"])
    net.eval()
    s = (seq - np.reshape(model["seq_mean"], (1, 1, -1))) / np.reshape(model["seq_std"], (1, 1, -1))
    c = (static - np.reshape(model["static_mean"], (1, -1))) / np.reshape(model["static_std"], (1, -1))
    with torch.no_grad():
        logits = net(torch.tensor(s, dtype=torch.float32), torch.tensor(c, dtype=torch.float32))
    if proba:
        return torch.softmax(logits, 1).numpy()
    return logits.argmax(1).numpy()
