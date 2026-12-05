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