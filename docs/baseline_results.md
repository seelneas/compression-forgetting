

# Baseline Results

Model: pretrained ResNet18, fine-tuned for one epoch  
Checkpoint: `checkpoints/resnet18_baseline_epoch1.pt`

## PlantVillage validation

- Accuracy: 98.37%
- Macro accuracy: 97.78%
- NLL: 0.0524
- ECE: 0.00745

Lowest class accuracies:
- Corn Cercospora leaf spot / gray leaf spot: 78.05% (41 examples)
- Tomato late blight: 87.58% (153 examples)
- Tomato target spot: 91.96% (112 examples)

## PlantDoc external evaluation

- Evaluated samples: 115
- Represented classes: 14
- Accuracy: 25.22%
- Macro accuracy: 24.82%
- NLL: 3.4784
- ECE: 0.3902

Interpretation: strong PlantVillage validation performance does not transfer to the PlantDoc sample. Treat PlantDoc as an external robustness check; its sample is limited and uses the project's label mapping.

## CPU benchmark

- Checkpoint size: 42.79 MB
- Parameters: 11,196,006
- Batch size 1: 10.38 ms/image
- Batch size 16: 16.66 ms/image

## INT8 Post-Training Quantization (PTQ)

### Method
- Applied FX graph-mode INT8 post-training quantization to the baseline ResNet18.
- Calibrated using 100 batches from the PlantVillage training split.
- Calibration used deterministic evaluation transforms and a non-shuffled loader.
- Evaluated on PlantVillage validation and the mapped PlantDoc external test set.
- Benchmarked CPU inference with batch sizes 1 and 16.

### PlantVillage Validation Results
| Metric | Result |
|---|---:|
| Accuracy | 98.23% |
| Macro accuracy | 97.78% |
| NLL | 0.0564 |
| ECE | 0.0077 |

### PlantDoc External Test Results
| Metric | Result |
|---|---:|
| Accuracy | 26.09% |
| Macro accuracy | 25.41% |
| NLL | 3.5099 |
| ECE | 0.3849 |

PlantDoc results are based on a small, mapped external test set and should be interpreted cautiously.

### CPU Benchmark
| Batch size | Latency per batch | Latency per image |
|---:|---:|---:|
| 1 | 12.94 ms | 12.94 ms |
| 16 | 201.77 ms | 12.61 ms |

### Notes
- INT8 PTQ retained PlantVillage validation accuracy close to the baseline.
- Compared with the baseline, INT8 inference was slower at batch size 1 (12.94 vs. 10.38 ms/image) but faster per image at batch size 16 (12.61 vs. 16.66 ms/image).
- The quantized state-dict file was approximately 11 MB. This is not a strict apples-to-apples size comparison with the 42.79 MB baseline checkpoint, which includes additional checkpoint data.
- The current benchmark uses the converted quantized model on CPU; timing differences should be interpreted in light of hardware and runtime variability.

## Knowledge Distillation

### Method
- Used the baseline ResNet18 checkpoint as the teacher.
- Used pretrained MobileNetV3-Small as the student, with its final classifier adapted for the project's 38 classes.
- Trained the student using a combination of hard-label cross-entropy and teacher-student KL-divergence loss.
- Used temperature 4.0 and alpha 0.5 for distillation.
- Trained for five epochs total. Epoch 1 used learning rate 0.001; epochs 2–5 continued from the previous student checkpoint at learning rate 0.0005.
- Evaluated the epoch-1 and epoch-5 checkpoints on PlantVillage validation and the mapped PlantDoc external test set.

### PlantVillage Validation Results
| Metric | Student, epoch 1 | Student, epoch 5 |
|---|---:|---:|
| Accuracy | 95.48% | 98.65% |
| Macro accuracy | 94.49% | 98.15% |
| NLL | 0.1320 | 0.0428 |
| ECE | 0.0093 | 0.0073 |

### PlantDoc External Test Results
| Metric | Student, epoch 1 | Student, epoch 5 |
|---|---:|---:|
| Accuracy | 26.96% | 28.70% |
| Macro accuracy | 27.49% | 29.04% |
| NLL | 3.7085 | 3.6332 |
| ECE | 0.3048 | 0.3517 |

PlantDoc contains only 115 evaluated images across 14 represented classes. Treat these external-test results as limited evidence, not a definitive estimate of real-world performance. ECE improved from epoch 1 to epoch 5 on PlantVillage, but worsened on PlantDoc.

### CPU Benchmark
| Metric | Student, epoch 1 | Student, epoch 5 |
|---|---:|---:|
| Checkpoint size | 6.07 MB | 6.07 MB |
| Parameters | 1,556,806 | 1,556,806 |
| Batch size 1 | 29.52 ms/image | 29.33 ms/image |
| Batch size 16 | 25.09 ms/image | 25.53 ms/image |

### Notes
- From epoch 1 to epoch 5, the student improved on both PlantVillage validation and PlantDoc accuracy, though PlantDoc ECE increased.
- The epoch-5 student has about 86% fewer parameters and an approximately 86% smaller checkpoint than the ResNet18 baseline.
- Despite its smaller size, the student was slower than ResNet18 in this CPU benchmark: 29.33 vs. 10.38 ms/image at batch size 1, and 25.53 vs. 16.66 ms/image at batch size 16.
- The student therefore demonstrates a substantial model-size reduction, but not a CPU latency improvement on this setup.
- Benchmark timings are specific to the hardware and runtime configuration and may vary across runs.


## Unstructured Pruning Results

### Methodology

Global L1 unstructured pruning was applied independently to the original ResNet18 baseline checkpoint.

Pruning was performed on Conv2d and Linear layer weights at four sparsity levels:

- 30%
- 50%
- 70%
- 90%

The resulting zero-valued weights were made permanent using `prune.remove`.

All models were evaluated on:
1. PlantVillage validation set
2. PlantDoc external test set

CPU inference was benchmarked using batch sizes 1 and 16, with 10 warmup iterations and 50 timed iterations.

### PlantVillage Validation Results

| Sparsity | Accuracy | Macro Accuracy | NLL | ECE |
|---|---:|---:|---:|---:|
| 30% | 98.37% | 97.90% | 0.0536 | 0.00786 |
| 50% | 97.98% | 96.93% | 0.0618 | 0.00921 |
| 70% | 93.70% | 90.11% | 0.2312 | 0.06571 |
| 90% | 7.11% | 6.45% | 6.2963 | 0.39771 |

### PlantDoc External Evaluation Results

| Sparsity | Accuracy | Macro Accuracy | NLL | ECE |
|---|---:|---:|---:|---:|
| 30% | 26.09% | 26.09% | 3.4723 | 0.39136 |
| 50% | 26.96% | 26.92% | 3.7308 | 0.41572 |
| 70% | 23.48% | 24.12% | 3.9123 | 0.35718 |
| 90% | 8.70% | 7.30% | 6.3705 | 0.39476 |

PlantDoc evaluation contains 115 images across 14 represented classes. Results should therefore be interpreted cautiously.

### CPU Benchmark Results

| Sparsity | Checkpoint Size | Parameters | Batch 1 (ms/image) | Batch 16 (ms/image) |
|---|---:|---:|---:|---:|
| 30% | 42.79 MB | 11,196,006 | 9.82 | 16.48 |
| 50% | 42.79 MB | 11,196,006 | 10.76 | 17.64 |
| 70% | 42.79 MB | 11,196,006 | 10.73 | 17.63 |
| 90% | 42.79 MB | 11,196,006 | 12.70 | 17.96 |

### Discussion

Unstructured pruning produced different accuracy outcomes depending on the sparsity level.

At 30% and 50% sparsity, the model retained strong PlantVillage validation performance. At 70%, performance declined noticeably. At 90%, the model experienced severe classification degradation.

However, increasing sparsity did not reduce checkpoint size or parameter count. All pruned checkpoints remained approximately 42.79 MB with 11,196,006 parameters.

CPU inference latency also did not improve with increasing sparsity. The 90% sparse model was slower than the 30% sparse model in both benchmark settings.

These results demonstrate that unstructured weight sparsity does not automatically translate into practical storage or inference efficiency when using a conventional dense model representation and CPU execution.

### Main Finding

Unstructured pruning alone was insufficient to achieve practical model compression or CPU acceleration in this experiment. Moderate sparsity preserved much of the original model's predictive performance, but aggressive sparsity substantially damaged accuracy without providing measurable efficiency benefits.
