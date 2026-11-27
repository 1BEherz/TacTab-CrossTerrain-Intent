# Controlled Single-GPU Inference Latency and Memory Benchmark (IEEE TAES)

- **Date**: 2026-11-26
- **Hardware**: Single NVIDIA GeForce RTX 3090 (24 GiB, `asus` GPU1, 0% background load, 65–68 °C steady across all runs)
- **Software**: PyTorch 2.5.1+cu124, Transformers 4.57.6, scikit-learn 1.5.2
- **Script**: `experiments/bench_round3_inference_cost.py`
- **Raw JSON**: `runs/round3/timing_bench_taes_20261126/inference_cost_rtx3090.json`
- **Protocol**: First 110 samples of `validation_full_T16` (10 warm-up + 100 measured, batch = 1; never touches test files). LLMs timed in `bfloat16` using exact KV-cache 6-label log-likelihood scoring (merged LoRA adds zero runtime overhead; mean prompt length 1,115.7 tokens).

| Model | Parameters | Peak GPU Memory (MiB) | Batch=1 Median (ms) | Batch=1 Mean (ms) | Batch=1 p95 (ms) | Throughput (samples/s) | Test T16 Macro-F1 (from v6) |
|---|---:|---:|---:|---:|---:|---:|---:|
| GRU (A4) | 20,390 | 16.5 | 0.09 | 0.15 | 0.10 | 6,595.4 | 0.863 |
| MIC-Net (IEEE TAES 2025) | 378,150 | 26.3 | 0.22 | 0.22 | 0.25 | 4,550.4 | 0.872 |
| MetaMLIR (IEEE TAES 2026, CNN+DT+KNN+LR) | 388,934 (CNN) | 10.8 | 4.26 | 4.11 | 4.83 | 243.3 | 0.878 |
| TacTab-0.5B (Qwen2.5-0.5B, bf16) | 494,032,768 | 1,404.9 | 47.34 | 47.29 | 48.13 | 21.1 | 0.886 |
| TacTab-1.5B (Qwen2.5-1.5B, bf16) | 1,543,714,304 | 3,522.9 | 96.80 | 97.06 | 97.70 | 10.3 | 0.894 |
| TacTab-7B (Qwen2.5-7B, bf16) | 7,615,616,512 | 15,391.5 | 325.80 | 326.40 | 327.42 | 3.1 | 0.904 |
