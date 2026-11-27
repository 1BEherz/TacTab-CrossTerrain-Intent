"""Controlled single-GPU inference latency and memory benchmark for Round 3 recognizers (validation split only).

Measures all models on the same GPU under identical measurement rules:
  - Input: first 100 samples of validation_full_T16 (after 10 warm-up samples), never touches test files.
  - Models benchmarked:
      1) GRU (A4, selected primary s0 config)
      2) MIC-Net Intention Layer (X10-MN, IEEE TAES 2025, selected primary s0 config)
      3) MetaMLIR (X10-MM, IEEE TAES 2026, Level-1 CNN + DT + KNN + Level-2 LR, selected primary s0 config)
      4) TacTab-0.5B (Qwen2.5-0.5B-Instruct, bf16, KV-cache 6-label log-likelihood scoring)
      5) TacTab-1.5B (Qwen2.5-1.5B-Instruct, bf16, KV-cache 6-label log-likelihood scoring)
      6) TacTab-7B   (Qwen2.5-7B-Instruct, bf16, KV-cache 6-label log-likelihood scoring)
  - Reports: parameter count, peak GPU memory (MiB), per-sample latency (ms: mean, median, p95) at batch=1,
    and GPU temperature before/after each model to verify no thermal throttling.
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import subprocess
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

LABELS = ("gain_height", "occupy_high", "exposed_approach", "open_flank", "hold_choke", "break_contact")
END_OF_TURN = "<|im_end|>"


def gpu_temp(idx=0):
    try:
        out = subprocess.check_output(
            ["nvidia-smi", f"--id={idx}", "--query-gpu=temperature.gpu,clocks.sm", "--format=csv,noheader,nounits"],
            text=True,
        ).strip()
        parts = [p.strip() for p in out.split(",")]
        return {"temp_c": int(parts[0]), "sm_mhz": int(parts[1])}
    except Exception:
        return None


def reset_gpu():
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()


def summarize(times_ms):
    arr = np.asarray(times_ms, dtype=np.float64)
    return {
        "n": int(len(arr)),
        "mean_ms": float(arr.mean()),
        "median_ms": float(np.median(arr)),
        "p95_ms": float(np.percentile(arr, 95)),
        "throughput_samples_per_s": float(1000.0 / arr.mean()) if arr.mean() > 0 else 0.0,
    }


# ---------------- Lightweight neural models matching exact selected s0 architectures ----------------

class GRUNet(nn.Module):
    def __init__(self, channels=10, static_dim=162, hidden=64, static_out=32):
        super().__init__()
        self.gru = nn.GRU(channels, hidden, batch_first=True)
        self.static = nn.Linear(static_dim, static_out)
        self.out = nn.Linear(hidden + static_out, 6)

    def forward(self, seq, static):
        _, h = self.gru(seq)
        return self.out(torch.cat([h[-1], torch.relu(self.static(static))], dim=1))


class MICNetIntention(nn.Module):
    def __init__(self, channels=10, static_dim=162, hidden=128, heads=8, static_out=32):
        super().__init__()
        d_bi = 2 * hidden
        self.gru = nn.GRU(channels, hidden, num_layers=1, batch_first=True, bidirectional=True)
        self.attn = nn.MultiheadAttention(embed_dim=d_bi, num_heads=heads, dropout=0.1, batch_first=True)
        self.norm = nn.LayerNorm(d_bi)
        self.static = nn.Linear(static_dim, static_out)
        self.out = nn.Linear(d_bi + static_out, 6)

    def forward(self, seq, static):
        out, _ = self.gru(seq)
        attn_out, _ = self.attn(out, out, out, need_weights=False)
        h = self.norm(out + attn_out).mean(dim=1)
        return self.out(torch.cat([h, torch.relu(self.static(static))], dim=1))


class MetaMLIRCNN(nn.Module):
    def __init__(self, channels=10, static_dim=162, T=16, k1=5, static_out=32):
        super().__init__()
        self.conv_block1 = nn.Sequential(
            nn.Conv1d(channels, 32, kernel_size=k1, stride=1, bias=False, padding=k1 // 2),
            nn.BatchNorm1d(32), nn.ReLU(), nn.MaxPool1d(2, stride=2, padding=1), nn.Dropout(0.2),
        )
        self.conv_block2 = nn.Sequential(
            nn.Conv1d(32, 64, kernel_size=8, stride=1, bias=False, padding=4),
            nn.BatchNorm1d(64), nn.ReLU(), nn.MaxPool1d(2, stride=2, padding=1),
        )
        self.conv_block3 = nn.Sequential(
            nn.Conv1d(64, 128, kernel_size=8, stride=1, bias=False, padding=4),
            nn.BatchNorm1d(128), nn.ReLU(), nn.MaxPool1d(2, stride=2, padding=1),
        )
        with torch.no_grad():
            out = self.conv_block3(self.conv_block2(self.conv_block1(torch.zeros(1, channels, T))))
            out_len, flat_dim = int(out.shape[2]), int(out.shape[1] * out.shape[2])
        pos = torch.arange(0, out_len, dtype=torch.float32).unsqueeze(1)
        div = torch.exp(torch.arange(0, 128, 2, dtype=torch.float32) * -(math.log(10000.0) / 128))
        pe = torch.zeros(out_len, 128, dtype=torch.float32)
        pe[:, 0::2] = torch.sin(pos * div)
        pe[:, 1::2] = torch.cos(pos * div)
        self.register_buffer("inv_pe", pe.flip(0).transpose(0, 1).unsqueeze(0))
        self.static = nn.Linear(static_dim, static_out)
        head_dim = flat_dim + static_out
        self.linear1 = nn.Linear(head_dim, head_dim)
        self.linear2 = nn.Linear(head_dim, 6)

    def forward(self, seq, static):
        x = self.conv_block3(self.conv_block2(self.conv_block1(seq.transpose(1, 2))))
        x = x + self.inv_pe[:, :, :x.shape[2]]
        emb = torch.sigmoid(self.linear1(torch.cat([x.reshape(x.shape[0], -1), torch.relu(self.static(static))], dim=1)))
        return self.linear2(emb)


@torch.inference_mode()
def bench_neural(name, net, seq, static, n_warm, n_meas, device="cuda"):
    reset_gpu()
    t_before = gpu_temp()
    net = net.to(device).eval()
    params = sum(p.numel() for p in net.parameters())
    x_all = torch.tensor(seq, dtype=torch.float32, device=device)
    c_all = torch.tensor(static, dtype=torch.float32, device=device)
    for i in range(n_warm):
        _ = net(x_all[i:i + 1], c_all[i:i + 1])
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    times = []
    for i in range(n_warm, n_warm + n_meas):
        t0 = time.perf_counter()
        logits = net(x_all[i:i + 1], c_all[i:i + 1])
        _ = int(logits.argmax(1).item())
        torch.cuda.synchronize()
        times.append((time.perf_counter() - t0) * 1000.0)
    peak_mib = float(torch.cuda.max_memory_allocated() / (1024 ** 2))
    # Also batch=64 throughput
    t0 = time.perf_counter()
    for _ in range(10):
        _ = net(x_all[:64], c_all[:64])
    torch.cuda.synchronize()
    b64_ms = (time.perf_counter() - t0) * 1000.0 / (10 * 64)
    t_after = gpu_temp()
    del net, x_all, c_all
    reset_gpu()
    return {
        "name": name, "params": int(params), "peak_gpu_mib": round(peak_mib, 2),
        "batch1": summarize(times), "batch64_ms_per_sample": float(b64_ms),
        "gpu_before": t_before, "gpu_after": t_after,
    }


def bench_metamlir(seq_tr, st_tr, y_tr, seq_va, st_va, n_warm, n_meas, device="cuda"):
    from sklearn.linear_model import LogisticRegression
    from sklearn.neighbors import KNeighborsClassifier
    from sklearn.tree import DecisionTreeClassifier

    reset_gpu()
    t_before = gpu_temp()
    net = MetaMLIRCNN(k1=5).to(device).eval()
    params = sum(p.numel() for p in net.parameters())
    x_tr_tab = np.concatenate([seq_tr.reshape(len(seq_tr), -1), st_tr], axis=1).astype(np.float32)
    x_va_tab = np.concatenate([seq_va.reshape(len(seq_va), -1), st_va], axis=1).astype(np.float32)
    dt = DecisionTreeClassifier(min_samples_leaf=40, criterion="entropy", random_state=0).fit(x_tr_tab, y_tr)
    knn = KNeighborsClassifier(n_neighbors=15).fit(x_tr_tab, y_tr)
    lr = LogisticRegression(C=0.1, solver="lbfgs", max_iter=200).fit(np.random.RandomState(0).randn(300, 18), np.arange(300) % 6)

    x_all = torch.tensor(seq_va, dtype=torch.float32, device=device)
    c_all = torch.tensor(st_va, dtype=torch.float32, device=device)
    with torch.inference_mode():
        for i in range(n_warm):
            p_nn = F.softmax(net(x_all[i:i + 1], c_all[i:i + 1]), dim=1).cpu().numpy()
            _ = lr.predict(np.concatenate([knn.predict_proba(x_va_tab[i:i + 1]), dt.predict_proba(x_va_tab[i:i + 1]), p_nn], axis=1))
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        times = []
        for i in range(n_warm, n_warm + n_meas):
            t0 = time.perf_counter()
            p_nn = F.softmax(net(x_all[i:i + 1], c_all[i:i + 1]), dim=1).cpu().numpy()
            row = x_va_tab[i:i + 1]
            z = np.concatenate([knn.predict_proba(row), dt.predict_proba(row), p_nn], axis=1)
            _ = int(lr.predict(z)[0])
            torch.cuda.synchronize()
            times.append((time.perf_counter() - t0) * 1000.0)
        peak_mib = float(torch.cuda.max_memory_allocated() / (1024 ** 2))
    t_after = gpu_temp()
    del net, x_all, c_all
    reset_gpu()
    return {
        "name": "MetaMLIR (CNN+DT+KNN+LR)", "params": int(params), "peak_gpu_mib": round(peak_mib, 2),
        "batch1": summarize(times), "gpu_before": t_before, "gpu_after": t_after,
    }


def _continuation_ids(tokenizer, prompt, label):
    turns = [{"role": "user", "content": prompt}]
    prefix = tokenizer.encode(tokenizer.apply_chat_template(turns, tokenize=False, add_generation_prompt=True),
                              add_special_tokens=False)
    full = tokenizer.encode(tokenizer.apply_chat_template(turns + [{"role": "assistant", "content": label}],
                                                          tokenize=False), add_special_tokens=False)
    end = tokenizer.convert_tokens_to_ids(END_OF_TURN)
    rest = full[len(prefix):]
    cont = rest[:rest.index(end) + 1]
    return prefix, cont


def _score_one(model, tokenizer, prompt, device="cuda"):
    pairs = [_continuation_ids(tokenizer, prompt, label) for label in LABELS]
    prefix = pairs[0][0]
    conts = [c for _, c in pairs]
    with torch.inference_mode(), torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=True):
        out = model(input_ids=torch.tensor([prefix], device=device), use_cache=True)
        first = torch.log_softmax(out.logits[0, -1].float(), dim=-1)
        scores = [float(first[c[0]]) for c in conts]
        width = max(len(c) for c in conts) - 1
        if width > 0:
            cache = out.past_key_values
            if hasattr(cache, "batch_repeat_interleave"):
                cache.batch_repeat_interleave(len(conts))
            else:
                cache = tuple((k.repeat_interleave(len(conts), dim=0), v.repeat_interleave(len(conts), dim=0)) for k, v in cache)
            feed = torch.zeros((len(conts), width), dtype=torch.long, device=device)
            for i, c in enumerate(conts):
                feed[i, :len(c) - 1] = torch.tensor(c[:-1], device=device)
            mask = torch.ones((len(conts), len(prefix) + width), dtype=torch.long, device=device)
            logp = torch.log_softmax(model(input_ids=feed, attention_mask=mask, past_key_values=cache, use_cache=True).logits.float(), dim=-1)
            for i, c in enumerate(conts):
                scores[i] += sum(float(logp[i, j - 1, c[j]]) for j in range(1, len(c)))
    return int(np.argmax(scores)), len(prefix)


def bench_llm(name, model_dir, prompts, n_warm, n_meas, device="cuda"):
    from transformers import AutoModelForCausalLM, AutoTokenizer
    reset_gpu()
    t_before = gpu_temp()
    tok = AutoTokenizer.from_pretrained(model_dir, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(model_dir, torch_dtype=torch.bfloat16, local_files_only=True).to(device).eval()
    params = sum(p.numel() for p in model.parameters())
    for i in range(n_warm):
        _score_one(model, tok, prompts[i], device=device)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    times, tok_lens = [], []
    for i in range(n_warm, n_warm + n_meas):
        t0 = time.perf_counter()
        _, ntok = _score_one(model, tok, prompts[i], device=device)
        torch.cuda.synchronize()
        times.append((time.perf_counter() - t0) * 1000.0)
        tok_lens.append(ntok)
    peak_mib = float(torch.cuda.max_memory_allocated() / (1024 ** 2))
    t_after = gpu_temp()
    del model, tok
    reset_gpu()
    return {
        "name": name, "params": int(params), "peak_gpu_mib": round(peak_mib, 2),
        "mean_prompt_tokens": float(np.mean(tok_lens)),
        "batch1": summarize(times), "gpu_before": t_before, "gpu_after": t_after,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--val-npz", required=True)
    ap.add_argument("--train-npz", required=True)
    ap.add_argument("--val-prompts", required=True)
    ap.add_argument("--qwen05", required=True)
    ap.add_argument("--qwen15", required=True)
    ap.add_argument("--qwen7", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--n-warm", type=int, default=10)
    ap.add_argument("--n-meas", type=int, default=100)
    args = ap.parse_args()

    va = np.load(args.val_npz)
    tr = np.load(args.train_npz)
    seq_va = va["seq"][: args.n_warm + args.n_meas].astype(np.float32)
    st_va = va["patch"][: args.n_warm + args.n_meas].reshape(len(seq_va), -1).astype(np.float32)
    seq_tr = tr["seq"].astype(np.float32)
    st_tr = tr["patch"].reshape(len(seq_tr), -1).astype(np.float32)
    y_tr = tr["label"].astype(np.int64)
    prompts = []
    with open(args.val_prompts, encoding="utf-8") as f:
        for i, line in enumerate(f):
            if i >= args.n_warm + args.n_meas:
                break
            prompts.append(json.loads(line)["prompt"])

    results = {
        "gpu": torch.cuda.get_device_name(0),
        "torch": torch.__version__,
        "n_warm": args.n_warm,
        "n_meas": args.n_meas,
        "split": "validation_full_T16",
        "note": "LoRA adapters merged into base weights incur zero extra inference cost; LLMs timed with exact KV-cache 6-label log-likelihood scoring in bfloat16.",
        "models": [],
    }
    results["models"].append(bench_neural("GRU (A4)", GRUNet(hidden=64), seq_va, st_va, args.n_warm, args.n_meas))
    results["models"].append(bench_neural("MIC-Net (IEEE TAES 2025)", MICNetIntention(hidden=128, heads=8), seq_va, st_va, args.n_warm, args.n_meas))
    results["models"].append(bench_metamlir(seq_tr, st_tr, y_tr, seq_va, st_va, args.n_warm, args.n_meas))
    results["models"].append(bench_llm("TacTab-0.5B (Qwen2.5-0.5B, bf16)", args.qwen05, prompts, args.n_warm, args.n_meas))
    results["models"].append(bench_llm("TacTab-1.5B (Qwen2.5-1.5B, bf16)", args.qwen15, prompts, args.n_warm, args.n_meas))
    results["models"].append(bench_llm("TacTab-7B (Qwen2.5-7B, bf16)", args.qwen7, prompts, args.n_warm, args.n_meas))

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    for m in results["models"]:
        print(f"{m['name']:36s} | params={m['params']:>12,d} | mem={m['peak_gpu_mib']:>8.1f} MiB | b1_med={m['batch1']['median_ms']:>7.2f} ms | b1_mean={m['batch1']['mean_ms']:>7.2f} ms", flush=True)


if __name__ == "__main__":
    main()
