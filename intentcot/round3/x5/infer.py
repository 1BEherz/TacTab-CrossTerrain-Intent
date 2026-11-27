"""X5 inference from a saved selected model (no refit). Used by the test stage (teststage.x5predict) and the unit tests."""
from __future__ import annotations

import numpy as np

from intentcot.round3.x5 import models as XM


def _apply_norm(model, seq, static):
    s = (seq - np.reshape(model["seq_mean"], (1, 1, -1))) / np.reshape(model["seq_std"], (1, 1, -1))
    c = (static - np.reshape(model["static_mean"], (1, -1))) / np.reshape(model["static_std"], (1, -1))
    return s, c


def tf_predict(model, seq, static):
    import torch
    net = XM.tf_net(model["channels"], model["static_dim"], model["T"], model["d_model"], model["layers"])
    net.load_state_dict(model["state_dict"])
    net.eval()
    s, c = _apply_norm(model, seq, static)
    with torch.no_grad():
        logits = net(torch.tensor(s, dtype=torch.float32), torch.tensor(c, dtype=torch.float32))
    return logits.argmax(1).numpy()


def mr_predict(model, seq, static):
    s, c = _apply_norm(model, seq, static)
    X = np.concatenate([model["feature_scaler"].transform(XM.mr_features(model["rocket"], s)), c], axis=1)
    return model["ridge"].predict(X)


def load(job_dir):
    from pathlib import Path
    job_dir = Path(job_dir)
    if (job_dir / "model.pt").is_file():
        import torch
        return "X5-TF", torch.load(job_dir / "model.pt", weights_only=False)
    import joblib
    return "X5-MR", joblib.load(job_dir / "model.joblib")


def predict(kind, model, seq, static):
    return tf_predict(model, seq, static) if kind == "X5-TF" else mr_predict(model, seq, static)
