"""X10 inference from a saved selected model (no refit)."""
from __future__ import annotations

from pathlib import Path

import numpy as np

from intentcot.round3.x5.infer import _apply_norm


def predict(kind, model, seq, static, device="cpu"):
    import torch
    import torch.nn.functional as F
    from intentcot.round3.x7 import models as XM7
    from intentcot.round3.x10 import models as XM
    if kind != model["kind"]:
        raise ValueError("model kind %s, expected %s" % (model["kind"], kind))
    net = XM.build(model).to(device)
    s, c = _apply_norm(model, seq, static)
    logits = XM7.logits_in_batches(net, torch.tensor(s, dtype=torch.float32, device=device),
                                   torch.tensor(c, dtype=torch.float32, device=device), XM.EVAL_BATCH)
    if kind == "X10-MN":
        return np.asarray(logits.argmax(1).numpy())
    p_nn = F.softmax(logits, dim=1).numpy()
    x_tab = XM._flat_tabular(s, c)
    p_dt = model["dt"].predict_proba(x_tab)
    p_knn = model["knn"].predict_proba(x_tab)
    z = np.concatenate([p_knn, p_dt, p_nn], axis=1)
    return np.asarray(model["meta_lr"].predict(z))


def load(job_dir):
    import torch
    model = torch.load(Path(job_dir) / "model.pt", weights_only=False)
    return model["kind"], model
