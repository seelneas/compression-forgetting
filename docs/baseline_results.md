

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

# Consolidated Compression Comparison

## PlantVillage Validation

| Method | Accuracy | Macro accuracy | NLL | ECE |
|---|---:|---:|---:|---:|
| Baseline ResNet18 | 98.37% | 97.78% | 0.0524 | 0.00745 |
| INT8 PTQ | 98.23% | 97.78% | 0.0564 | 0.00771 |
| Distillation, epoch 5 | 98.65% | 98.15% | 0.0428 | 0.00729 |
| Unstructured pruning 30% | 98.37% | 97.90% | 0.0536 | 0.00786 |
| Unstructured pruning 50% | 97.98% | 96.93% | 0.0618 | 0.00921 |
| Unstructured pruning 70% | 93.70% | 90.11% | 0.2312 | 0.06571 |
| Unstructured pruning 90% | 7.11% | 6.45% | 6.2963 | 0.39771 |
| Structured pruning 10% | 98.42% | 97.74% | 0.0588 | 0.0207 |
| Structured pruning 20% | 97.82% | 96.37% | 0.0866 | 0.0307 |
| Structured pruning 30% | 97.11% | 94.79% | 0.1236 | 0.0464 |

## PlantDoc External Evaluation

| Method | Accuracy | Macro accuracy | NLL | ECE |
|---|---:|---:|---:|---:|
| Baseline ResNet18 | 25.22% | 24.82% | 3.4784 | 0.3902 |
| INT8 PTQ | 26.09% | 25.41% | 3.5099 | 0.3849 |
| Distillation, epoch 5 | 28.70% | 29.04% | 3.6332 | 0.3517 |
| Unstructured pruning 30% | 26.09% | 26.09% | 3.4723 | 0.39136 |
| Unstructured pruning 50% | 26.96% | 26.92% | 3.7308 | 0.41572 |
| Unstructured pruning 70% | 23.48% | 24.12% | 3.9123 | 0.35718 |
| Unstructured pruning 90% | 8.70% | 7.30% | 6.3705 | 0.39476 |
| Structured pruning 10% | 26.96% | 27.64% | 3.0576 | 0.2791 |
| Structured pruning 20% | 26.96% | 28.73% | 3.2076 | 0.2687 |
| Structured pruning 30% | 23.48% | 24.00% | 3.2746 | 0.2605 |

PlantDoc results are based on 115 images across 14 represented classes and use the project's label mapping. They should be interpreted cautiously.

## Model Size and CPU Efficiency

| Method | Checkpoint size | Parameters | Batch 1 (ms/image) | Batch 16 (ms/image) |
|---|---:|---:|---:|---:|
| Baseline ResNet18 | 42.78 MB* | 11,196,006 | 10.38 | 16.66 |
| INT8 PTQ | ~11 MB† | Not directly comparable | 12.94 | 12.61 |
| Distillation, epoch 5 | 6.07 MB | 1,556,806 | 29.33 | 25.53 |
| Unstructured pruning 30% | 42.79 MB | 11,196,006 | 9.82 | 16.48 |
| Unstructured pruning 50% | 42.79 MB | 11,196,006 | 10.76 | 17.64 |
| Unstructured pruning 70% | 42.79 MB | 11,196,006 | 10.73 | 17.63 |
| Unstructured pruning 90% | 42.79 MB | 11,196,006 | 12.70 | 17.96 |
| Structured pruning 10% | 33.60 MB* | 8,789,726 | 8.66 | 14.05 |
| Structured pruning 20% | 26.73 MB* | 6,990,502 | 7.31 | 10.72 |
| Structured pruning 30% | 20.22 MB* | 5,283,902 | 6.33 | 9.13 |

\* Baseline and structured-pruning sizes are model-only state dictionaries saved using the same serialization format. Relative to the baseline, structured pruning reduced model-only checkpoint size by 21.46% at 10%, 37.52% at 20%, and 52.73% at 30%.

† The INT8 file size is approximate and comes from a quantized state-dict file, so it is not a strictly equivalent measurement to the other checkpoints.

## Overall Findings

1. **Knowledge distillation:** The epoch-5 MobileNetV3-Small student achieved the strongest PlantVillage validation accuracy (98.65%) and PlantDoc accuracy (28.70%). It reduced parameter count by approximately 86% and checkpoint size substantially, but CPU inference was slower than the baseline.

2. **INT8 PTQ:** Retained PlantVillage accuracy close to baseline and improved batch-16 CPU latency. However, batch-1 latency was slower. Its checkpoint-size comparison requires consistent serialization formats.

3. **Unstructured pruning:** Moderate sparsity (30–50%) largely preserved PlantVillage performance, but pruning did not reduce checkpoint size or consistently improve CPU latency. At 90% sparsity, predictive performance collapsed.

4. **Structured pruning:** Physically reducing channel dimensions provided parameter, model-size, and CPU latency improvements. Increasing the requested pruning ratio from 10% to 30% improved efficiency but reduced PlantVillage accuracy and macro accuracy. The 30% model had the greatest CPU efficiency among the tested structured models, with 97.11% PlantVillage accuracy and 6.33 ms/image batch-1 latency.

5. **External generalization:** All methods achieved much lower accuracy on PlantDoc than on PlantVillage. PlantDoc results are preliminary because of the small sample size and project-defined label mapping.

6. **Compression trade-offs:** No method was best across every metric. Model size, inference latency, predictive performance, calibration, and external evaluation should be considered together.

## Experimental Limitations

- PlantDoc contains only 115 evaluated images and 14 represented classes.
- PlantDoc uses a project-defined mapping to PlantVillage classes.
- CPU benchmark timings depend on hardware, runtime, and measurement conditions.
- The INT8 checkpoint-size measurement is not directly comparable to the model-only state dictionaries.
- Experiments evaluate specific configurations and should not be interpreted as universal conclusions about compression methods.




## 5. Structured Channel Pruning

### Methodology

Dependency-aware magnitude-based structured pruning was applied to the baseline ResNet18 using Torch-Pruning 1.6.0.

- Requested pruning ratio: 10%
- Importance criterion: L2 magnitude
- Dependency handling: Torch-Pruning dependency graph
- Recovery fine-tuning: 3 epochs
- Optimizer: SGD
- Learning rate: 0.0001
- Batch size: 32

### PlantVillage Results

| Metric | Baseline | Structured + Fine-tuning |
|---|---:|---:|
| Accuracy | 98.37% | 98.42% |
| Macro accuracy | 97.78% | 97.74% |
| NLL | 0.0524 | 0.0588 |
| ECE | 0.00745 | 0.0207 |

### PlantDoc Results

| Metric | Baseline | Structured + Fine-tuning |
|---|---:|---:|
| Accuracy | 25.22% | 26.96% |
| Macro accuracy | 24.82% | 27.64% |
| NLL | 3.4784 | 3.0576 |
| ECE | 0.3902 | 0.2791 |

PlantDoc evaluation contains only 115 images across 14 represented classes. Results should therefore be interpreted cautiously.

### Efficiency Results

| Metric | Baseline | Structured |
|---|---:|---:|
| Checkpoint size | 42.79 MB | 33.61 MB |
| Parameters | 11,196,006 | 8,789,726 |
| Batch 1 latency | 10.38 ms | 8.66 ms |
| Batch 16 latency | 16.66 ms | 14.05 ms |

### Interpretation

Structured channel pruning reduced total parameters by approximately 21.49% and checkpoint size by approximately 21.45%.

CPU inference latency improved by approximately 16.57% at batch size 1 and 15.66% at batch size 16.

After three recovery fine-tuning epochs, PlantVillage accuracy was slightly higher than the baseline, while calibration remained worse. PlantDoc metrics also improved, although its small evaluation sample limits the strength of this conclusion.

Unlike unstructured pruning, structured pruning physically reduced channel dimensions and produced measurable storage and CPU latency improvements.


### Structured Pruning — 20% Trial

#### Methodology

- Requested channel-pruning ratio: 20%
- Importance criterion: L2 magnitude
- Dependency handling: Torch-Pruning 1.6.0
- Recovery fine-tuning: 3 epochs
- Optimizer: SGD
- Learning rate: 0.0001
- Batch size: 32

#### PlantVillage Results

| Metric | Baseline | Structured 20% |
|---|---:|---:|
| Accuracy | 98.37% | 97.82% |
| Macro accuracy | 97.78% | 96.37% |
| NLL | 0.0524 | 0.0866 |
| ECE | 0.00745 | 0.0307 |

#### PlantDoc Results

| Metric | Baseline | Structured 20% |
|---|---:|---:|
| Accuracy | 25.22% | 26.96% |
| Macro accuracy | 24.82% | 28.73% |
| NLL | 3.4784 | 3.2076 |
| ECE | 0.3902 | 0.2687 |

#### Efficiency Results

| Metric | Baseline | Structured 20% |
|---|---:|---:|
| Checkpoint size | 42.79 MB | 26.74 MB |
| Parameters | 11,196,006 | 6,990,502 |
| Batch 1 latency | 10.38 ms | 7.31 ms |
| Batch 16 latency | 16.66 ms | 10.72 ms |

#### Interpretation

The 20% structured-pruning trial reduced total parameters by approximately 37.56% and checkpoint size by approximately 37.51%.

CPU latency improved by approximately 29.58% at batch size 1 and 35.65% at batch size 16.

After three recovery fine-tuning epochs, PlantVillage accuracy was 97.82%, compared with 98.37% for the baseline.

PlantDoc accuracy was 26.96%, with macro accuracy of 28.73%. Since PlantDoc contains only 115 images across 14 represented classes, these external evaluation results are preliminary.

The 20% model provides a stronger efficiency improvement than the 10% model, at the cost of some in-domain accuracy and calibration.

## Structured Channel Pruning — 30% Requested Ratio

### Method

A ResNet-18 baseline was structurally pruned using Torch-Pruning with L2 magnitude importance and a requested pruning ratio of 30%. The resulting model was fine-tuned for three epochs on PlantVillage using SGD (learning rate 0.0001, momentum 0.9, weight decay 0.0001, batch size 32).

The requested pruning ratio refers to the pruning configuration; it does not equal the total parameter reduction. The final model has 52.81% fewer parameters than the baseline.

### PlantVillage Validation

| Metric | Baseline | Structured 30% |
|---|---:|---:|
| Accuracy | 98.37% | 97.11% |
| Macro accuracy | 97.78% | 94.79% |
| NLL | 0.0524 | 0.1236 |
| ECE | 0.00745 | 0.0464 |

### PlantDoc External Evaluation

PlantDoc evaluation contains 115 images across 14 represented classes.

| Metric | Baseline | Structured 30% |
|---|---:|---:|
| Accuracy | 25.22% | 23.48% |
| Macro accuracy | 24.82% | 24.00% |
| NLL | 3.4784 | 3.2746 |
| ECE | 0.3902 | 0.2605 |

PlantDoc results should be interpreted cautiously because of the small evaluation sample.

### Model Efficiency

| Metric | Baseline | Structured 30% |
|---|---:|---:|
| Parameters | 11,196,006 | 5,283,902 |
| Checkpoint size | 42.79 MB | 20.22 MB |
| CPU latency, batch 1 | 10.38 ms/image | 6.33 ms/image |
| CPU latency, batch 16 | 16.66 ms/image | 9.13 ms/image |

Relative to baseline, the structured 30% model has 52.81% fewer parameters, 39.0% lower batch-1 latency, and 45.2% lower batch-16 latency.

The measured checkpoint size is 20.22 MB. However, checkpoint files may contain different metadata or optimizer state, so the size reduction should not be treated as a definitive model-only storage comparison until both models are saved and measured in the same format.

### Interpretation

The 30% structured-pruning model provides the strongest CPU efficiency among the structured-pruning levels tested so far. After three fine-tuning epochs, it reaches 97.11% PlantVillage accuracy, 1.26 percentage points below baseline. Macro accuracy and calibration also decline relative to baseline.

Compared with the 20% structured model, the 30% model is faster and has fewer parameters, but its PlantVillage accuracy is lower by 0.71 percentage points and its PlantDoc accuracy is lower by 3.48 points. Given the limited PlantDoc sample size, external-test differences should be interpreted cautiously. The models were saved as model-only state dictionaries using the same serialization format. The baseline is 42.78 MB and the structured 30% model is 20.22 MB, a 52.73% reduction in model-only checkpoint size. This is consistent with the 52.81% reduction in parameter count.

Overall, this experiment shows a stronger efficiency–accuracy trade-off at the 30% requested pruning ratio. The checkpoint-size comparison remains provisional until normalized model-only files are compared.