# Paper 11: Pruning Filters for Efficient ConvNets

## 1. Research Problem
Removing individual weights creates irregular sparsity, which may reduce model size without producing practical speedups on standard hardware. The paper investigates how to make convolutional networks faster by removing whole filters.

## 2. Methodology
The authors use **structured filter pruning**. They rank convolutional filters by their L1-norm (the sum of the absolute values of their weights) and remove the lowest-ranked filters along with their output feature maps. The smaller network is then retrained to recover accuracy.

## 3. Experimental Setup
- **Datasets:** CIFAR-10 and ImageNet.
- **Models:** VGG-16, ResNet-56, ResNet-110, and ResNet-34.
- **Metrics:** Accuracy loss and reduction in floating-point operations (FLOPs).

## 4. Key Findings
- Removing whole filters reduces computation and creates a smaller, dense network.
- The method reduced FLOPs by 34% on VGG-16 and 38% on ResNet-110 on CIFAR-10, while retraining recovered much of the original accuracy.

## 5. The Challenge of Pruning ResNets
Residual connections require matching feature-map dimensions. Pruning one layer may therefore require coordinated pruning in connected layers. Some layers are especially sensitive and should not be pruned aggressively.

## 6. Limitations
Pruning sensitivity varies across layers. In ResNets, layers that change feature-map dimensions can be particularly sensitive, and retraining may not recover accuracy after aggressive pruning.

## 7. Connection to Our Research
- **What we can reuse:** Test structured filter pruning on our plant-disease CNNs to reduce computation and potentially improve mobile inference speed.
- **What we can investigate:** Measure each layer’s sensitivity to pruning and identify which layers can be reduced while preserving recognition of important disease symptoms.

## 8. Key Takeaway
Structured filter pruning creates smaller, dense networks that can run efficiently on standard hardware, but pruning must be carefully balanced to preserve accuracy.