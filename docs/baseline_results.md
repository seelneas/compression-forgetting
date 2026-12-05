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