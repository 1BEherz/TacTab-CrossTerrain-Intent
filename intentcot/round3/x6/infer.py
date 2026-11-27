"""X6 inference from a saved selected model (no refit). Used by the test stage (teststage.x6predict) and the unit tests."""
from __future__ import annotations

from pathlib import Path

import numpy as np

from intentcot.round3.x5.infer import _apply_norm


def build(model):
    from intentcot.round3.x6 import models as XM
    if model["kind"] == "X6-ID":
        net = XM.id_net(model["channels"], model["static_dim"], model["T"], model["kernel"])
    elif model["kind"] == "X6-TG":
        net = XM.tg_net(model["channels"], model["static_dim"], model["T"], model["hidden"])
    else:
        raise ValueError("unknown X6 model %r" % model["kind"])
    net.load_state_dict(model["state_dict"])
    net.eval()
    return net


def predict(kind, model, seq, static):
    import torch
    if kind != model["kind"]:
        raise ValueError("model kind %s, expected %s" % (model["kind"], kind))
    net = build(model)
    s, c = _apply_norm(model, seq, static)
    with torch.no_grad():
        logits = net(torch.tensor(s, dtype=torch.float32), torch.tensor(c, dtype=torch.float32))
    return np.asarray(logits.argmax(1).numpy())


def load(job_dir):
    import torch
    model = torch.load(Path(job_dir) / "model.pt", weights_only=False)
    return model["kind"], model
