"""X8 estimators (supplement_v1_addendum10 sections 2-3; runs/round3/X8/implementation_note.md sections 3-5).

X8-MS  MambaSL (Jung & Kim, ICLR 2026): the vendored official Model (single-layer time-variant Mamba with multi-head
       adaptive pooling); the selective scan is the official PyTorch reference (D7); terrain enters the per-step logit
       layer (D0).
X8-TS  TimeSliver (Pandey et al., ICLR 2026): rewritten layer by layer from the official SeqComb-MV network (two segment
       sizes 4 and 7, positional encoding, SAX composition, P = Z Q^T, AvgPool3d, linear layer); SAX in the forward pass
       in float64 with z = 0 for a channel that is constant over the window (D8); terrain concatenated before the linear
       layer (D0).

Both train with the committed X7 loop (x7.models.fit_neural): seed before each grid point, seeded shuffling, validation
macro-F1 each epoch, strictly greater replaces the current best (ties keep the earlier grid point, then the earlier
epoch). Training reads train / validation only and loads no saved weights (a unit test parses this module).
"""
from __future__ import annotations

import math
from types import SimpleNamespace

import numpy as np
from scipy.stats import norm as _norm
import torch
import torch.nn as nn
import torch.nn.functional as F

from intentcot.round3.x7 import models as XM
from intentcot.round3.x8 import vendor_loader as VL

N_CLASSES = XM.N_CLASSES          # 6
STATIC_OUT = XM.STATIC_OUT        # 32
EVAL_BATCH = XM.EVAL_BATCH        # 512

# X8-MS: official final configurations of the four UEA datasets with length <= 30, by length (tie order)
MS_GRID = (
    {"name": "a", "dataset": "PenDigits", "d_model": 64, "d_state": 1, "tv_dt": 0, "tv_B": 1, "tv_C": 1},
    {"name": "b", "dataset": "InsectWingbeat", "d_model": 1024, "d_state": 8, "tv_dt": 0, "tv_B": 0, "tv_C": 0},
    {"name": "c", "dataset": "JapaneseVowels", "d_model": 128, "d_state": 8, "tv_dt": 1, "tv_B": 1, "tv_C": 0},
    {"name": "d", "dataset": "RacketSports", "d_model": 1024, "d_state": 4, "tv_dt": 1, "tv_B": 0, "tv_C": 1},
)
MS_LR, MS_WEIGHT_DECAY, MS_BATCH, MS_MAX_EPOCHS, MS_PATIENCE, MS_CLIP = 1e-3, 0.0, 16, 100, 10, 4.0
MS_FIXED = {"dropout": 0.1, "num_kernels": 3, "n_heads": 8, "expand": 1, "d_conv": 4, "use_D": 0, "use_revin": False,
            "mamba_projection_type": "gating"}

# X8-TS: SeqComb-MV structure; grid n (bins per channel) outer, learning rate inner
TS_GRID = tuple({"bins": n, "lr": lr} for n in (10, 20) for lr in (1e-3, 2e-3))
TS_Q, TS_MOTIFS, TS_KERNELS, TS_CNN, TS_PE_DROPOUT, TS_PE_MAX_LEN = 36, (4, 7), (2, 3), (16, 32), 0.05, 18000
TS_BATCH, TS_EPOCHS = 512, 2500


# ---------------------------------------------------------------- X8-MS (MambaSL)

def ms_configs(channels, T, g):
    f = MS_FIXED
    return SimpleNamespace(task_name="classification", seq_len=T, label_len=0, pred_len=0, enc_in=channels,
                           c_out=channels, num_class=N_CLASSES, dropout=f["dropout"], num_kernels=f["num_kernels"],
                           save_csv=False, use_revin=f["use_revin"], embed="timeF", freq="h",
                           mamba_projection_type=f["mamba_projection_type"], n_heads=f["n_heads"], expand=f["expand"],
                           d_conv=f["d_conv"], use_D=f["use_D"], device=None, d_model=g["d_model"], d_ff=g["d_state"],
                           tv_dt=g["tv_dt"], tv_B=g["tv_B"], tv_C=g["tv_C"])


class MSNet(nn.Module):
    """The official MambaSL Model; its per-step logit layer takes [dropout(f_t), terrain 32] (D0). The pooling weights are
    the official ones, computed from the Mamba output f only. Because they sum to 1 over time, this equals concatenating
    the pooled features with the terrain vector before the output layer."""

    def __init__(self, channels, static_dim, T, g):
        super().__init__()
        self.base = VL.mambasl().Model(ms_configs(channels, T, g))
        self.static = nn.Linear(static_dim, STATIC_OUT)
        out = nn.Linear(g["d_model"] + STATIC_OUT, N_CLASSES, bias=False)
        nn.init.xavier_uniform_(out.weight)
        self.base.out_layer[1] = out

    def forward(self, seq, static):
        b = self.base
        f = b.mamba(b.embedding(seq))                                           # (n, T, d_model)
        z = torch.relu(self.static(static)).unsqueeze(1).expand(-1, f.shape[1], -1)
        logits = b.out_layer[1](torch.cat([b.out_layer[0](f), z], dim=2))      # (n, T, 6)
        logits = logits * torch.ones(f.shape[:2], dtype=f.dtype, device=f.device).unsqueeze(2)   # official padding mask
        w = b.attn_weight(f)                                                    # (n, T, 1), softmax over time
        return (logits * w).sum(1)


def ms_net(channels, static_dim, T, g):
    return MSNet(channels, static_dim, T, g)


def fit_ms(seq_tr, st_tr, ytr, seq_va, st_va, yva, seed, grid=MS_GRID, max_epochs=MS_MAX_EPOCHS, patience=MS_PATIENCE,
           device="cpu"):
    opt = lambda net, g, n: (torch.optim.RAdam(net.parameters(), lr=MS_LR, weight_decay=MS_WEIGHT_DECAY), None)  # noqa: E731
    return XM.fit_neural("X8-MS", grid, ms_net, opt, seq_tr, st_tr, ytr, seq_va, st_va, yva, seed,
                         batch=lambda g: MS_BATCH, max_epochs=max_epochs, patience=patience, loss=F.cross_entropy,
                         clip=MS_CLIP, eval_batch=EVAL_BATCH, device=device,
                         describe={"batch": MS_BATCH, "optimizer": "RAdam(lr 1e-3, weight_decay 0)", "clip": MS_CLIP,
                                   "eval_batch": EVAL_BATCH, "fixed": dict(MS_FIXED),
                                   "scan": "selective_scan_ref (state-spaces/mamba v2.2.4)"})


# ---------------------------------------------------------------- X8-TS (TimeSliver)

class PositionalEncoding(nn.Module):
    """Official TimeSliver positional encoding (seqcomb_mv): sinusoid, odd widths built at d + 1 and cut back; input
    (T, n, d)."""

    def __init__(self, d_model, dropout=TS_PE_DROPOUT, max_len=TS_PE_MAX_LEN):
        super().__init__()
        self.dropout = nn.Dropout(p=dropout)
        width = d_model + 1 if d_model % 2 != 0 else d_model
        div_term = torch.exp(torch.arange(0, width, 2) * (-math.log(10000.0) / d_model))
        pe = torch.zeros(max_len, 1, width)
        position = torch.arange(max_len).unsqueeze(1)
        pe[:, 0, 0::2] = torch.sin(position * div_term)
        pe[:, 0, 1::2] = torch.cos(position * div_term)
        if d_model % 2 != 0:
            pe = pe[:, :, 0:-1]
        self.register_buffer("pe", pe)

    def forward(self, x):
        return self.dropout(x + self.pe[: x.size(0)])


def breakpoints(n):
    """SAX breakpoints of the official tokenizer: the n - 1 inner quantiles of the standard normal (float64)."""
    return _norm.ppf(np.linspace(0, 1, n + 1)[1:-1])


class TSNet(nn.Module):
    """TimeSliver, SeqComb-MV network (layers created in the official order; the unused ln4 is left out)."""

    def __init__(self, channels, static_dim, T, g):
        super().__init__()
        C, n, q = channels, int(g["bins"]), TS_Q
        if (n * C) % 2:
            raise ValueError("bins x channels must be even for the official AvgPool3d((2, 1, 2))")
        self.T, self.n, self.C = T, n, C
        self.proj = nn.Linear(C, C)
        self.positional_encoding = PositionalEncoding(C)

        def cnn(k):
            a, b = TS_CNN
            return nn.Sequential(nn.Conv1d(C, a, k, stride=1), nn.ReLU(), nn.Conv1d(a, b, k, stride=1), nn.ReLU(),
                                 nn.Conv1d(b, q, k, stride=1))

        self.cnn1 = cnn(TS_KERNELS[0])
        self.ln1 = nn.LayerNorm(q)
        self.cnn2 = cnn(TS_KERNELS[1])
        self.ln2 = nn.LayerNorm(q)
        self.pool1 = nn.Sequential(*(nn.AvgPool1d(TS_KERNELS[0], stride=1) for _ in range(3)))
        self.pool2 = nn.Sequential(*(nn.AvgPool1d(TS_KERNELS[1], stride=1) for _ in range(3)))
        self.reduction = nn.AvgPool3d((2, 1, 2), stride=(2, 1, 2))
        self.static = nn.Linear(static_dim, STATIC_OUT)
        self.out = nn.Linear(q * n * C // 2 + STATIC_OUT, N_CLASSES)
        self.register_buffer("breakpoints", torch.tensor(breakpoints(n), dtype=torch.float64))

    def sax_symbols(self, seq):
        """(n, T, C) -> symbols 0..bins-1 per sample, time step and channel (D8: z = 0 on a constant channel)."""
        v = seq.double()
        mean = v.mean(1, keepdim=True)
        std = v.std(1, correction=0, keepdim=True)                  # population std, as np.std
        const = v.amax(1, keepdim=True) == v.amin(1, keepdim=True)
        z = torch.where(const, torch.zeros_like(v), (v - mean) / torch.where(const, torch.ones_like(std), std))
        return (z.unsqueeze(-1) > self.breakpoints).sum(-1)

    def sax_onehot(self, seq):
        """(n, T, C * bins); channel j's symbol s is column j * bins + s (official start += category)."""
        s = self.sax_symbols(seq)
        return F.one_hot(s, self.n).reshape(seq.shape[0], seq.shape[1], self.C * self.n).float()

    def forward(self, seq, static):
        sax = self.sax_onehot(seq).permute(0, 2, 1)                                       # (n, C*bins, T)
        out = self.positional_encoding(self.proj(seq).permute(1, 0, 2)).permute(1, 2, 0)    # (n, C, T)
        ps = []
        for cnn, ln, pool, m in ((self.cnn1, self.ln1, self.pool1, TS_MOTIFS[0]),
                                 (self.cnn2, self.ln2, self.pool2, TS_MOTIFS[1])):
            q = ln(cnn(out).permute(0, 2, 1)).permute(0, 2, 1)                              # (n, 36, L')
            d = pool(sax) * m / self.T                                                      # (n, C*bins, L')
            ps.append(torch.matmul(d, q.permute(0, 2, 1)).unsqueeze(-1))                    # (n, C*bins, 36, 1)
        h = self.reduction(torch.cat(ps, dim=3).permute(0, 2, 3, 1)).flatten(1)
        return self.out(torch.cat([h, torch.relu(self.static(static))], dim=1))


def ts_net(channels, static_dim, T, g):
    return TSNet(channels, static_dim, T, g)


def fit_ts(seq_tr, st_tr, ytr, seq_va, st_va, yva, seed, grid=TS_GRID, epochs=TS_EPOCHS, device="cpu"):
    opt = lambda net, g, n: (torch.optim.Adam(net.parameters(), lr=g["lr"]), None)  # noqa: E731
    return XM.fit_neural("X8-TS", grid, ts_net, opt, seq_tr, st_tr, ytr, seq_va, st_va, yva, seed,
                         batch=lambda g: TS_BATCH, max_epochs=epochs, patience=None, loss=F.cross_entropy,
                         clip=None, eval_batch=EVAL_BATCH, device=device,
                         describe={"batch": TS_BATCH, "optimizer": "Adam(lr grid)", "epochs": epochs, "q": TS_Q,
                                   "segments": list(TS_MOTIFS), "eval_batch": EVAL_BATCH})


# ---------------------------------------------------------------- inference rebuild

def build(model):
    kind, g = model["kind"], model["config"]
    C, S, T = model["channels"], model["static_dim"], model["T"]
    if kind == "X8-MS":
        net = ms_net(C, S, T, g)
    elif kind == "X8-TS":
        net = ts_net(C, S, T, g)
    else:
        raise ValueError("not an X8 model: %r" % kind)
    net.load_state_dict(model["state_dict"])
    net.eval()
    return net
