# Paper 01: What Do Compressed Deep Neural Networks Forget?

## 1. Research Problem

The paper investigates how compressing deep neural networks affects their ability to recognize different classes and individual images.

The main finding is that a model can maintain high overall accuracy while performing poorly on specific classes or examples.

## 2. Methodology

The researchers studied two compression techniques:

- **Pruning:** Removing less important weights from the neural network.
- **Quantization:** Reducing the precision of the numbers used to represent weights.

They examined how these techniques affect model performance.

## 3. Experimental Setup

- **Datasets:** CIFAR-10, ImageNet, and CelebA.
- **Models:** Wide ResNet, ResNet-50, and ResNet-18.
- **Compression levels:** Different pruning levels, ranging from 30% to 99%.
- **Repeated experiments:** 30 independent model trainings per experimental setting to improve reliability.

## 4. Key Findings

The researchers discovered three important things:

1. **Selective forgetting:** Compression does not affect all classes equally. Some classes experience much greater accuracy loss than others.
2. **Difficult examples:** Noisy images, images containing multiple objects, and visually complex images are more likely to be misclassified.
3. **Increased sensitivity:** Compressed models become more sensitive to image quality changes and unfamiliar data.

**Main takeaway:** Overall accuracy does not tell the whole story of what a compressed model forgets.

## 5. What Are PIEs?

PIE stands for **Pruning Identified Exemplars**.

These are images that compressed models struggle to classify compared with uncompressed models.

The researchers identify them by:

1. Collecting predictions from multiple compressed models.
2. Collecting predictions from multiple original, uncompressed models.
3. Comparing the most frequent predicted labels from both groups.
4. Identifying images where the two groups disagree.

In simple terms, PIEs are specific images that compression makes a model more likely to misclassify.

## 6. Pruning vs. Quantization

The researchers found that pruning generally caused more unequal performance loss across classes than quantization.

For example, at 90% pruning on ImageNet:

- Pruning affected 637 classes.
- The most aggressive quantization technique affected 119 classes.

**Conclusion:** Pruning had a greater negative impact on individual classes in their experiments.

## 7. Limitations

- Only computer vision tasks were studied.
- Fairness implications were not investigated.
- No new compression techniques were developed to prevent selective forgetting.

## 8. Connection to Our Plant-Disease Research

We can investigate whether compressing a plant-disease classification model causes it to forget certain diseases or struggle with particular images.

Possible research directions:

- **Rare diseases:** Does compression reduce accuracy on diseases with fewer training images?
- **Visually similar diseases:** Does the model confuse diseases with similar symptoms?
- **Multiple symptoms:** Does it struggle when multiple symptoms appear in one image?
- **Poor-quality images:** Does it struggle with blurry or poorly illuminated images?

We can also adopt the PIE identification approach to identify exactly which images are most affected by compression.

## 9. Key Takeaways

1. Compression can cause selective forgetting.
2. High overall accuracy can hide serious class-level performance losses.
3. Pruning caused more unequal performance loss than quantization in this study.
4. We can investigate the same problem in plant-disease classification.

