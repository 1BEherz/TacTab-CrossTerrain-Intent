"""X8 inference from a saved selected model (no refit). Used by the test stage (teststage.x8predict) and the unit tests."""
from __future__ import annotations

from pathlib import Path

import numpy as np

from intentcot.round3.x5.infer import _apply_norm


def predict(kind, model, seq, static, device="cpu"):
    import torch
    from intentcot.round3.x7 import models as XM7
    from intentcot.round3.x8 import models as XM
    if kind != model["kind"]:
        raise ValueError("model kind %s, expected %s" % (model["kind"], kind))
    net = XM.build(model).to(device)
    s, c = _apply_norm(model, seq, static)
    logits = XM7.logits_in_batches(net, torch.tensor(s, dtype=torch.float32, device=device),
                                   torch.tensor(c, dtype=torch.float32, device=device), XM.EVAL_BATCH)
    return np.asarray(logits.argmax(1).numpy())


def load(job_dir):
    import torch
    model = torch.load(Path(job_dir) / "model.pt", weights_only=False)
    return model["kind"], model
