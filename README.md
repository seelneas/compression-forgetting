# Compression & Selective Forgetting in Plant-Disease Classification

An empirical study of neural network compression methods on plant-disease classification, evaluating not only aggregate accuracy and model size, but also class-level performance, confidence calibration, real CPU inference latency, and out-of-distribution generalization.

---

## Overview & Motivation

Standard compression benchmarks focus heavily on top-1 accuracy and theoretical parameter reduction. However, prior work on selective forgetting and model calibration shows that aggregate metrics can hide disproportionate degradation on rare or visually similar classes, miscalibrated confidence scores, and poor transfer to real-world conditions.

This project compares four compression approaches—**post-training quantization (PTQ)**, **knowledge distillation**, **unstructured pruning**, and **structured channel pruning**—against a **ResNet-18** baseline on controlled laboratory leaf images (**PlantVillage**) and an external field-image subset (**PlantDoc**).

### Research Questions
1. How do pruning, quantization, and distillation affect PlantVillage validation accuracy and macro (class-balanced) accuracy?
2. Does compression degrade confidence calibration (**NLL** and **ECE**), even when accuracy remains high?
3. Which methods translate theoretical sparsity or parameter reduction into actual **serialized model size** and **CPU inference latency** gains?
4. How do compressed models behave under domain shift on real-world **PlantDoc** images?

For literature background and detailed research framing, see [notes/research_positioning.md](notes/research_positioning.md) and [notes/primer.md](notes/primer.md).

---

## Datasets

| Dataset | Role | Classes | Images | Split / Manifest |
|---|---|---:|---:|---|
| **PlantVillage** (`mohanty/PlantVillage`, color) | In-domain training, calibration, validation & testing | 38 | 54,305 | `data/plantvillage/splits.csv` (Train: 39,234 · Val: 4,362 · Test: 10,709) |
| **PlantDoc** (`pratikkayal/PlantDoc-Dataset`) | External real-world robustness check | 14 mapped | 115 evaluated (2,572 in local checkout) | `data/plantdoc/plantdoc_test_manifest.csv` & `configs/plantdoc_mapping.csv` |

### Preprocessing & Caveats
- **Transforms** (`src/compress/data.py`):
  - *Train*: `Resize(256)` → `RandomCrop(224)` → `RandomHorizontalFlip()` → ImageNet normalization.
  - *Validation / Test / Calibration / PlantDoc*: `Resize(256)` → `CenterCrop(224)` → ImageNet normalization.
- **PlantDoc Mapping**: Only PlantDoc classes with an unambiguous match to a PlantVillage class (`decision == include` in `configs/plantdoc_mapping.csv`) are evaluated. Because the evaluated PlantDoc subset contains only 115 images across 14 represented classes (and six paths in the upstream PlantDoc repo collide on case-insensitive macOS filesystems), PlantDoc metrics should be interpreted as a preliminary external check rather than a definitive field benchmark.
- **Gitignored Data**: The `data/` and `checkpoints/` directories are excluded via `.gitignore`. Place the datasets under `data/plantvillage/` and `data/plantdoc/` matching the CSV manifests before running training or evaluation scripts.

---

## Methods Evaluated

All compression experiments start from the same **ResNet-18** baseline (pretrained on ImageNet, final `fc` layer adapted to 38 classes, fine-tuned for 1 epoch on PlantVillage with SGD, `lr=0.001`, `momentum=0.9`, batch size 16).

| Method | Implementation | Key Configuration |
|---|---|---|
| **Baseline (ResNet-18)** | `scripts/train_baseline.py` | 1 epoch, SGD (`lr=0.001`, `momentum=0.9`), batch size 16 |
| **INT8 PTQ** | `scripts/quantize_ptq.py` | FX graph-mode PTQ (`prepare_fx` / `convert_fx`), `qnnpack` CPU backend, calibrated on 100 deterministic training batches |
| **Knowledge Distillation** | `scripts/train_distillation.py` | Teacher: Baseline ResNet-18; Student: pretrained `MobileNetV3-Small`; loss = $0.5 \cdot \text{CE} + 0.5 \cdot T^2 \cdot \text{KL}$ ($T=4.0$); 5 epochs (epoch 1 at `lr=0.001`, epochs 2–5 at `lr=0.0005`) |
| **Unstructured Pruning** | `scripts/prune_baseline.py` | Global L1 unstructured pruning on `Conv2d` and `Linear` weights at 30%, 50%, 70%, 90% sparsity (`prune.remove` applied, no fine-tuning) |
| **Structured Channel Pruning** | `scripts/prune_structured.py`, `scripts/finetune_structured.py` | Dependency-aware L2 magnitude pruning via `torch-pruning` (`round_to=8`, `model.fc` ignored) at 10%, 20%, 30% requested ratios + 3 recovery fine-tuning epochs (SGD `lr=0.0001`, `momentum=0.9`, `weight_decay=1e-4`, batch size 32) |

---

## Results Summary

Detailed per-experiment logs and methodology notes are documented in [docs/baseline_results.md](docs/baseline_results.md).

### Predictive Performance & Calibration

| Method | PlantVillage Val Acc | PlantVillage Macro Acc | PlantVillage NLL | PlantVillage ECE | PlantDoc Acc (115 imgs) | PlantDoc Macro Acc | PlantDoc NLL | PlantDoc ECE |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Baseline ResNet-18** | 98.37% | 97.78% | 0.0524 | 0.00745 | 25.22% | 24.82% | 3.4784 | 0.3902 |
| **INT8 PTQ (`qnnpack`)** | 98.23% | 97.78% | 0.0564 | 0.00771 | 26.09% | 25.41% | 3.5099 | 0.3849 |
| **Distillation (MobileNetV3-S, ep 5)** | **98.65%** | **98.15%** | **0.0428** | **0.00729** | **28.70%** | **29.04%** | 3.6332 | 0.3517 |
| **Unstructured Pruning 30%** | 98.37% | 97.90% | 0.0536 | 0.00786 | 26.09% | 26.09% | 3.4723 | 0.3914 |
| **Unstructured Pruning 50%** | 97.98% | 96.93% | 0.0618 | 0.00921 | 26.96% | 26.92% | 3.7308 | 0.4157 |
| **Unstructured Pruning 70%** | 93.70% | 90.11% | 0.2312 | 0.06571 | 23.48% | 24.12% | 3.9123 | 0.3572 |
| **Unstructured Pruning 90%** | 7.11% | 6.45% | 6.2963 | 0.39771 | 8.70% | 7.30% | 6.3705 | 0.3948 |
| **Structured Pruning 10% + FT** | 98.42% | 97.74% | 0.0588 | 0.02070 | 26.96% | 27.64% | **3.0576** | 0.2791 |
| **Structured Pruning 20% + FT** | 97.82% | 96.37% | 0.0866 | 0.03070 | 26.96% | 28.73% | 3.2076 | 0.2687 |
| **Structured Pruning 30% + FT** | 97.11% | 94.79% | 0.1236 | 0.04640 | 23.48% | 24.00% | 3.2746 | **0.2605** |

### Model Size & CPU Latency

Benchmarked on CPU with `torch.inference_mode()` using synthetic `(B, 3, 224, 224)` inputs (10 warmup runs, 50 timed repeats).

| Method | Parameters | Size (MB) | Batch 1 (ms/img) | Batch 16 (ms/img) |
|---|---:|---:|---:|---:|
| **Baseline ResNet-18** | 11,196,006 | 42.78* | 10.38 | 16.66 |
| **INT8 PTQ (`qnnpack`)** | — | ~11.00† | 12.94 | 12.61 |
| **Distillation (MobileNetV3-S, ep 5)** | **1,556,806** | **6.07** | 29.33 | 25.53 |
| **Unstructured Pruning 30%** | 11,196,006 | 42.79 | 9.82 | 16.48 |
| **Unstructured Pruning 50%** | 11,196,006 | 42.79 | 10.76 | 17.64 |
| **Unstructured Pruning 70%** | 11,196,006 | 42.79 | 10.73 | 17.63 |
| **Unstructured Pruning 90%** | 11,196,006 | 42.79 | 12.70 | 17.96 |
| **Structured Pruning 10% + FT** | 8,789,726 | 33.60* | 8.66 | 14.05 |
| **Structured Pruning 20% + FT** | 6,990,502 | 26.73* | 7.31 | 10.72 |
| **Structured Pruning 30% + FT** | 5,283,902 | 20.22* | **6.33** | **9.13** |

*\* Baseline and structured-pruning sizes are normalized model-only `state_dict` files saved in the same format (full training checkpoints with metadata are ~42.79 MB for baseline). † INT8 size is from a quantized `state_dict` file and is not a strict apples-to-apples comparison.*

<p align="center">
  <img src="figures/accuracy_comparison.png" alt="Classification Accuracy by Compression Method" width="48%" />
  <img src="figures/model_size_comparison.png" alt="Model Size by Compression Method" width="48%" />
</p>

### Key Takeaways
- **Unstructured pruning** preserves accuracy at 30–50% sparsity and collapses at 90%, while offering **zero storage or CPU speed benefit** under standard dense execution.
- **Structured channel pruning** physically shrinks tensor dimensions, cutting parameters by 52.81%, model-only size by 52.73%, batch-1 latency by 39.0%, and batch-16 latency by 45.2% at the 30% ratio—at the cost of a 1.26 pp drop in PlantVillage accuracy and higher ECE (0.0464 vs. 0.00745).
- **Knowledge distillation** into MobileNetV3-Small achieves the highest PlantVillage (98.65%) and PlantDoc (28.70%) accuracy with ~86% fewer parameters (6.07 MB), though depthwise convolutions ran slower than ResNet-18 on this CPU configuration.
- **INT8 PTQ** retains baseline accuracy (98.23%) and speeds up batched CPU inference (12.61 vs. 16.66 ms/img at batch 16), though batch-1 latency was slightly higher (12.94 ms/img).
- **Domain gap remains large**: all models drop from ~97–98% on PlantVillage to ~23–29% on the PlantDoc subset.

---

## Repository Structure

```text
compression-forgetting/
├── configs/
│   ├── plantdoc_mapping.csv      # Label mapping decisions (PlantDoc -> PlantVillage)
│   ├── base.yaml                 # (Placeholder) Base experiment config
│   └── experiments/              # (Placeholder) Per-experiment configs
├── data/                         # Gitignored; holds PlantVillage & PlantDoc manifests/images
├── docs/
│   ├── baseline_results.md       # Full experimental writeup and consolidated tables
│   └── dataset_status.md         # Dataset splits and integrity check summary
├── figures/
│   ├── accuracy_comparison.png   # Generated by scripts/make_figures.py
│   └── model_size_comparison.png # Generated by scripts/make_figures.py
├── notes/
│   ├── paper_01_hooker.md ... paper_12_hooker.md  # Literature notes
│   ├── primer.md                 # Conceptual primer on compression & evaluation
│   └── research_positioning.md   # Research questions, hypotheses, and gap analysis
├── scripts/
│   ├── pilot_train.py            # 20-batch smoke test on PlantVillage
│   ├── train_baseline.py         # Train ResNet-18 baseline (1 epoch)
│   ├── evaluate_baseline.py      # Evaluate baseline on PlantVillage validation
│   ├── evaluate_plantdoc.py      # Evaluate baseline on PlantDoc external subset
│   ├── benchmark_baseline.py     # Benchmark baseline size & CPU latency
│   ├── quantize_ptq.py           # FX INT8 PTQ calibration, eval & CPU benchmark
│   ├── train_distillation.py     # Distill ResNet-18 -> MobileNetV3-Small (epochs 2–5)
│   ├── evaluate_distilled.py     # Evaluate distilled student on PlantDoc
│   ├── benchmark_distilled.py    # Benchmark distilled student size & CPU latency
│   ├── prune_baseline.py         # Global L1 unstructured pruning (30/50/70/90%)
│   ├── evaluate_pruned.py        # Evaluate unstructured-pruned models
│   ├── benchmark_pruned.py       # Benchmark unstructured-pruned models on CPU
│   ├── prune_structured.py       # Dependency-aware structured pruning (Torch-Pruning)
│   ├── finetune_structured.py    # 3-epoch recovery fine-tuning for structured models
│   ├── evaluate_structured.py    # Evaluate structured model (PlantVillage & PlantDoc)
│   ├── benchmark_structured.py   # Benchmark structured model size & CPU latency
│   └── make_figures.py           # Generate comparison charts in figures/
├── src/compress/
│   ├── data.py                   # Manifest readers, datasets, and dataloaders
│   ├── models.py                 # ResNet-18 teacher/baseline & MobileNetV3-Small student
│   ├── train.py                  # Standard & distillation epoch training loops
│   ├── evaluate.py               # Full DataLoader evaluation wrapper
│   └── metrics.py                # Accuracy, macro accuracy, per-class accuracy, NLL, ECE
├── checkpoints/                  # Gitignored; saved .pt model checkpoints
├── notebooks/, report/, results/, tests/  # Scaffolding directories
├── requirements.txt
└── LICENSE                       # MIT License
```

> **Note on current codebase state**: Core data loading, model builders, training loops, and metric computation live in `src/compress/{data,models,train,evaluate,metrics}.py`, while compression workflows live in `scripts/`. Several scaffolding files (`src/compress/{distill,latency,prune,quantize,utils}.py`, `scripts/{check_runs,run_experiement,run_grid}.py`, and `configs/base.yaml`) are currently empty placeholders.

---

## Setup

Python 3.10+ (tested on Python 3.13) is recommended.

```bash
git clone https://github.com/seelneas/compression-forgetting.git
cd compression-forgetting

python -m venv .venv
source .venv/bin/activate

pip install -r requirements.txt
```

Core dependencies include `torch`, `torchvision`, `torch-pruning`, `numpy`, `pandas`, `scikit-learn`, `matplotlib`, `Pillow`, `onnx`, and `onnxruntime`.

---

## Running the Experiments

Run all scripts from the repository root so relative paths (`checkpoints/`, `data/`, `figures/`) resolve correctly.

### 1. Baseline Training & Evaluation
```bash
python scripts/pilot_train.py          # Optional 20-batch smoke test
python scripts/train_baseline.py       # Saves checkpoints/resnet18_baseline_epoch1.pt
python scripts/evaluate_baseline.py    # PlantVillage validation metrics
python scripts/evaluate_plantdoc.py    # PlantDoc external evaluation
python scripts/benchmark_baseline.py   # CPU latency & parameter/size check
```

### 2. Post-Training Quantization (INT8)
```bash
python scripts/quantize_ptq.py         # Requires qnnpack backend; calibrates, benchmarks, and evaluates
```

### 3. Knowledge Distillation
```bash
# Resumes from checkpoints/mobilenetv3_small_distilled_epoch1.pt for epochs 2–5
python scripts/train_distillation.py
python scripts/evaluate_distilled.py
python scripts/benchmark_distilled.py
```

### 4. Unstructured Pruning
```bash
python scripts/prune_baseline.py       # Produces 30%, 50%, 70%, 90% pruned checkpoints
python scripts/evaluate_pruned.py
python scripts/benchmark_pruned.py
```

### 5. Structured Channel Pruning
```bash
python scripts/prune_structured.py     # Applies dependency-aware pruning (currently set to 30% ratio)
python scripts/finetune_structured.py  # 3-epoch recovery fine-tuning
python scripts/evaluate_structured.py  # PlantVillage & PlantDoc evaluation
python scripts/benchmark_structured.py # CPU latency & size benchmark
```
*(To run the 10% or 20% structured pruning trials, update `pruning_ratio` and checkpoint filenames in `scripts/prune_structured.py`, `scripts/finetune_structured.py`, `scripts/evaluate_structured.py`, and `scripts/benchmark_structured.py`.)*

### 6. Regenerating Figures
```bash
python scripts/make_figures.py         # Outputs figures/accuracy_comparison.png & figures/model_size_comparison.png
```

---

## Documentation & Notes

- **[docs/baseline_results.md](docs/baseline_results.md)** — Detailed methodology, metrics, comparisons, and limitations across all evaluated compression trials.
- **[docs/dataset_status.md](docs/dataset_status.md)** — PlantVillage and PlantDoc manifest counts and integrity checks.
- **[notes/research_positioning.md](notes/research_positioning.md)** — Research questions, hypotheses, and motivation for class-level & calibration evaluation.
- **[notes/primer.md](notes/primer.md)** — Primer on unstructured/structured pruning, PTQ, and fair deployment comparisons.
- **[notes/paper_01_hooker.md](notes/paper_01_hooker.md) – [paper_12_hooker.md](notes/paper_12_hooker.md)** — Reading notes on selective forgetting, pruning, quantization, distillation, calibration, and plant-disease datasets.

---

## License

This project is licensed under the MIT License — see [LICENSE](LICENSE) for details.
