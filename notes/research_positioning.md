# Research Positioning

## What These Papers Already Show

### 1. What do prior studies find about pruning?

Prior studies show that pruning can reduce model size and computation, but its effects depend on the pruning method.

- **Unstructured pruning** removes individual weights. It can greatly reduce parameter count, but may not provide practical speedups without specialized hardware or software.
- **Structured pruning** removes entire filters or parameter groups, creating smaller dense models that can run efficiently on standard hardware.
- **Dependency-aware pruning**, such as DepGraph, helps prune connected layers together in architectures with complex connections.
- Pruning can affect classes and individual examples unequally. Overall accuracy may hide these differences.
- Some layers and examples are more sensitive to pruning than others.

### 2. What do prior studies find about quantization?

Quantization represents model weights or activations with fewer bits, reducing storage and potentially improving inference efficiency.

- Deep Compression combines pruning, weight sharing, and Huffman coding to achieve large model-size reductions with little or no reported accuracy loss in its tested models.
- Quantization can affect classes and examples differently, even when overall accuracy changes only slightly.
- The practical speed and energy benefits depend on hardware and software support.

### 3. What do prior studies find about knowledge distillation?

Knowledge distillation transfers information from a large teacher model to a smaller student model.

- Soft targets provide information about relationships between classes, beyond the correct label alone.
- A small student can retain much of a large model’s performance.
- Specialist models can focus on difficult, similar classes, though combining their knowledge into one model remains a challenge.

For plant-disease classification, distillation may help create a smaller model while preserving knowledge needed to distinguish similar diseases.

### 4. What do prior studies say about accuracy, class-level performance, and calibration?

The papers suggest that overall accuracy is not enough to evaluate compressed models.

- **Overall accuracy** measures average performance, but can hide failures on specific classes.
- **Class-level performance** can reveal whether compression disproportionately harms rare, difficult, or visually similar categories.
- **Calibration** measures whether predicted confidence matches actual correctness. A model can retain accuracy while becoming overconfident.
- **Example-level analyses**, such as PIEs and CIEs, can identify individual examples whose predictions change after compression.

These findings motivate evaluating accuracy, worst-class performance, and confidence reliability together.

### 5. What datasets and evaluation settings do they use?

| Research area | Examples from the papers | Common evaluation |
|---|---|---|
| Compression and selective forgetting | CIFAR-10, ImageNet, CelebA | Overall accuracy, class-level changes, prediction differences |
| Pruning methods | CIFAR-10, ImageNet, PTB, WMT | Accuracy, sparsity, FLOPs or MACs |
| Quantization and Deep Compression | MNIST, ImageNet | Model size, accuracy, speed, energy |
| Distillation | MNIST, speech recognition, JFT | Student performance compared with teacher or ensemble |
| Calibration | ImageNet, CIFAR-10/100, SVHN, NLP datasets | ECE, MCE, NLL |
| Plant-disease datasets | PlantVillage, PlantDoc | Disease classification; PlantDoc also supports object detection |

PlantVillage provides a large, controlled image benchmark. PlantDoc adds more realistic images with varied lighting and complex backgrounds, making it useful for testing real-world robustness.

---

## What I Will Add

### 1. What is different about my plant-disease classification setting?

My research will study how model compression affects plant-disease diagnosis, with particular attention to whether compression harms some disease classes more than others.

Plant diseases can have similar visual symptoms, and some classes may have fewer training examples. A compressed model might preserve overall accuracy while becoming less reliable at distinguishing these difficult cases.

The study will compare pruning, quantization, and potentially their combination in a plant-disease classification setting, using both controlled and real-world images.

### 2. Why compare methods at matched model size and CPU latency?

Comparing methods at matched model size or CPU latency makes the comparison more practical and fair.

- **Matched model size:** Shows which method preserves more diagnostic performance within the same storage budget.
- **Matched CPU latency:** Shows which method preserves more performance under the same inference-time constraint.
- **Real-device evaluation:** Checks whether theoretical reductions in parameters or operations actually improve deployment performance.

This helps identify which compression method is most useful for mobile deployment, rather than simply identifying which method produces the highest compression ratio.

### 3. Why evaluate worst-class accuracy and calibration?

Overall accuracy can hide serious weaknesses on individual disease classes.

- **Worst-class accuracy** reveals the poorest-performing disease category and helps identify whether compression disproportionately harms a particular class.
- **Calibration** indicates whether confidence scores remain trustworthy after compression.
- **Example-level analysis** can identify images whose predictions change between the original and compressed models.

Together, these metrics provide a more complete view of diagnostic reliability than overall accuracy alone.

### 4. What will testing on PlantDoc add beyond PlantVillage?

PlantVillage contains mostly controlled images with relatively simple backgrounds. PlantDoc contains more realistic images with varied lighting, clutter, and leaves appearing in complex scenes.

Testing both datasets will help distinguish two questions:

1. Does compression preserve performance on clean, controlled images?
2. Does compression also preserve performance under more realistic field conditions?

This is important because a method that works well on PlantVillage may not work equally well on PlantDoc.

### 5. Main research questions and hypotheses

**RQ1: How do pruning and quantization affect plant-disease classification accuracy?**

- **Hypothesis:** Compression reduces model size and computation, but accuracy loss depends on the method and compression level.

**RQ2: Do compression methods affect disease classes unequally?**

- **Hypothesis:** Rare or visually similar disease classes may experience greater accuracy loss than common or visually distinct classes.

**RQ3: Which compression method offers the best trade-off at matched model size or CPU latency?**

- **Hypothesis:** Structured pruning may provide practical CPU speedups, while quantization may provide efficient storage reduction; their relative benefits will depend on the model and deployment constraint.

**RQ4: Does compression affect calibration?**

- **Hypothesis:** Some compression settings may make confidence scores less reliable, even when overall accuracy changes only slightly. Temperature scaling may improve calibration, but its effectiveness after compression needs to be tested.

**RQ5: Does compression have a greater impact on real-world images than controlled images?**

- **Hypothesis:** Compressed models may lose more accuracy on PlantDoc than on PlantVillage, particularly for difficult classes and images with complex backgrounds.

**RQ6: Can example-level analysis identify which images are most affected by compression?**

- **Hypothesis:** PIE/CIE-style analysis can identify examples where compressed and uncompressed models disagree, helping reveal patterns of selective forgetting.

## Proposed Contribution

This research will compare compression methods for plant-disease classification under practical deployment constraints while evaluating not only overall accuracy, but also worst-class performance, calibration, and robustness across controlled and real-world images. It will investigate whether compression creates selective diagnostic failures that would be missed by standard aggregate metrics.