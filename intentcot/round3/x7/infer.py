"""X7 inference from a saved selected model (no refit; X7-PF refits TabPFN on its saved context). Used by the test stage
(teststage.x7predict) and the unit tests."""
from __future__ import annotations

from pathlib import Path

import numpy as np

from intentcot.round3.x5.infer import _apply_norm


def predict(kind, model, seq, static, device="cpu"):
    import torch
    from intentcot.round3.x7 import models as XM
    if kind != model["kind"]:
        raise ValueError("model kind %s, expected %s" % (model["kind"], kind))
    if kind == "X7-PF":
        from intentcot.round3.x7 import pfn
        return pfn.predict_pf(model, seq, static, device=device)
    if kind == "X7-GM":
        return XM.gm_predict(model, seq, static, device=device)
    net = XM.build(model).to(device)
    s, c = _apply_norm(model, seq, static)
    batch = XM.TN_EVAL_BATCH if kind == "X7-TN" else XM.EVAL_BATCH
    logits = XM.logits_in_batches(net, torch.tensor(s, dtype=torch.float32, device=device),
                                  torch.tensor(c, dtype=torch.float32, device=device), batch)
    return np.asarray(logits.argmax(1).numpy())


def load(job_dir):
    import torch
    model = torch.load(Path(job_dir) / "model.pt", weights_only=False)
    return model["kind"], model
