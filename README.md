# TacTab: Cross-Terrain Tactical Intent Recognition for Maneuvering Units

Official source code, benchmark configurations, frozen validation-only model-selection records, SHA-256 data manifests, and single-GPU inference benchmarking scripts for:

> **Cross-Terrain Tactical Intent Recognition for Maneuvering Units via Fine-Tuned Language Models on Numeric Tables**  
> Zirui Jiang, Jia Liu, and Dapeng Chen  
> *Submitted to IEEE Transactions on Aerospace and Electronic Systems (IEEE TAES)*

---

## Overview

TacTab serializes egocentric unit kinematics (10 per-frame channels strictly within the evaluated $T$-frame window) and local elevation-and-pathability terrain patches ($9\times 9$ grid) into structured numeric-table prompts, adapts a pretrained language model (`Qwen2.5-7B-Instruct`, as well as compact `0.5B` and `1.5B` scales) via LoRA, and classifies six terrain-functional tactical intents by exact KV-cached candidate label log-likelihood without free-text generation or opponent planner inputs at inference.

### Key Results (3 Unseen Test Maps: Fracture, Odyssey, Redshift; $n = 3{,}537$ Units)

| Recognizer | Paradigm | Full Obs. ($T=16$) | Natural Vis. (FoW) | Threshold Shift | Candidate Shift | Execution Shift |
|---|---|---:|---:|---:|---:|---:|
| GRU | Recurrent (scratch) | 0.863 | 0.436 | 0.821 | 0.772 | 0.834 |
| MIC-Net (TAES 2025, adapted) | Intent layer (scratch) | 0.872 | 0.431 | 0.813 | 0.783 | 0.841 |
| MetaMLIR (TAES 2026, adapted) | Maneuver meta-ens. (scratch) | 0.878 | 0.443 | 0.828 | 0.784 | 0.843 |
| TabPFN v2 | Pretrained tabular ICL | 0.894 | **0.459** | 0.830 | 0.798 | **0.876** |
| **TacTab-7B (ours)** | **Pretrained 7B LLM + LoRA** | **0.904** | 0.445 | **0.847** | **0.810** | 0.874 |
| Inverse-planning reference | Model-driven (privileged) | 0.905 | — | 0.839 | 0.788 | 0.915 |

### Controlled Single-GPU Inference Benchmark (NVIDIA RTX 3090, Batch Size 1, $T=16$)

| Model | Parameters | Peak VRAM (MiB) | Median Latency (ms) | p95 Latency (ms) | Throughput (samp./s) | Test T16 Macro-F1 |
|---|---:|---:|---:|---:|---:|---:|
| GRU | 20,390 | 16.5 | 0.09 | 0.10 | 6,595.4 | 0.863 |
| MIC-Net (TAES 2025) | 378,150 | 26.3 | 0.22 | 0.25 | 4,550.4 | 0.872 |
| MetaMLIR (TAES 2026) | 388,934 (CNN) | 10.8 | 4.26 | 4.83 | 243.3 | 0.878 |
| TacTab-0.5B (bf16) | 494,032,768 | 1,404.9 | 47.34 | 48.13 | 21.1 | 0.886 |
| TacTab-1.5B (bf16) | 1,543,714,304 | 3,522.9 | 96.80 | 97.70 | 10.3 | 0.894 |
| TacTab-7B (bf16) | 7,615,616,512 | 15,391.5 | 325.80 | 327.42 | 3.1 | 0.904 |

---

## Repository Structure

```text
├── intentcot/round3/              # Core benchmark, egocentric features, TacTab LoRA/scoring,
│   ├── features.py                #   strict window-bounded egocentric feature & prompt builder
│   ├── llm/                       #   TacTab LoRA training and KV-cached label-likelihood scoring
│   ├── small/                     #   LR, MLP, GRU baselines
│   ├── supp/                      #   Inverse-planning & observation-based rule references
│   ├── x5/                        #   Transformer & MiniRocket baselines
│   ├── x6/                        #   IDERDL & TF-GRU task-adapted reimplementations
│   ├── x7/                        #   GRNet, GRAML, TimesNet, ModernTCN, GPT4TS, TabPFN v2
│   ├── x8/                        #   MambaSL & TimeSliver baselines
│   ├── x10/                       #   MetaMLIR (TAES 2026) & MIC-Net (TAES 2025) adaptations
│   ├── teststage/                 #   Leakage-controlled test evaluation & clustered bootstrap
│   └── tests/                     #   Unit tests covering features, models, and leakage guards
├── experiments/
│   └── bench_round3_inference_cost.py   # Controlled single-GPU latency & VRAM benchmark
├── configs/
│   ├── prereg/                    # Frozen split definitions, feature spec, SHA-256 manifests
│   ├── selection/                 # Frozen validation-only hyperparameter & epoch selections
│   ├── manifests/                 # SHA-256 integrity manifests for splits and shift suites
│   └── timing_bench_rtx3090/      # Raw RTX 3090 telemetry JSON & summary
├── LICENSE                        # MIT License
└── README.md
```

---

## Running Unit Tests

```bash
pytest -v intentcot/round3/tests/test_features.py intentcot/round3/tests/test_x10.py
```

## Data & Checkpoints

- **StarCraft II Maps**: Official Blizzard ladder map packs (2017 Season 1 – 2019 Season 3, plus Melee), used under the Blizzard StarCraft II AI and Machine Learning License.
- **Derived Datasets & Trained Checkpoints**: Because of storage size, recorded episode trajectories, derived `.npz` feature matrices, and trained LoRA adapters are available from the corresponding author upon reasonable request. SHA-256 integrity manifests for all splits and shift suites are included under `configs/`.

## License

This codebase is released under the [MIT License](LICENSE).  
StarCraft and StarCraft II are trademarks or registered trademarks of Blizzard Entertainment, Inc.
