# Paper 02: Characterising Bias in Compressed Models

## 1. Research Problem

The paper investigates whether compressing neural networks makes existing biases worse.

In simple terms, the researchers want to know whether compression disproportionately harms underrepresented groups, even when the model's overall accuracy remains high.

## 2. Methodology

The researchers studied two compression techniques:

- **Pruning:** Removing less important weights from the network.
- **Quantization:** Reducing the precision of the numbers used in the network.

## 3. Experimental Setup

- **Dataset:** CelebA (facial images).
- **Task:** Predicting whether a person has blonde hair.
- **Model:** ResNet-18.
- **Compression levels:** Pruning from 30% to 99%.
- **Repeated experiments:** 30 independently trained models for each compression level.

## 4. Key Findings

The researchers found that compression can amplify existing bias.

For example:
- The model's overall accuracy remained almost unchanged.
- However, errors increased disproportionately for underrepresented demographic groups.
- This means some groups experienced worse predictions than others after compression.

**Main takeaway:** A model can maintain good overall accuracy while becoming less reliable for certain groups.

## 5. What Are CIEs?

CIE stands for **Compression Identified Exemplars**.

These are specific data examples where compressed models make different predictions from original, uncompressed models.

The researchers introduced two ways to identify them:

- **Modal CIE:** Finds examples where the most frequent prediction among compressed models differs from the most frequent prediction among original models.
- **Taxicab CIE:** Measures how different the prediction distributions are between compressed and original models, helping rank the most affected examples.

**In simple terms:** CIEs help identify exactly which examples compression affects the most.

## 6. Pruning vs. Quantization

Both techniques reduced performance on compression-affected examples, but aggressive pruning caused greater damage.

For example:
- At 99% pruning, accuracy on Modal CIEs dropped to 39.84%.
- With 8-bit quantization, accuracy on CIEs was approximately 48%.

**Conclusion:** Extreme pruning had a more severe impact than quantization in this experiment.

## 7. Limitations

- Identifying CIEs using training data becomes difficult when models achieve zero training error.
- Measuring demographic bias requires ground-truth demographic labels, which are often unavailable in real-world datasets.

## 8. Connection to Our Plant-Disease Research

We can investigate whether compression introduces bias against underrepresented conditions in agricultural datasets.

For example:

- **Rare crop varieties:** Does compression reduce accuracy on less common crop varieties?
- **Lighting conditions:** Does it perform worse on images captured under unusual lighting?
- **Co-occurring diseases:** Does it struggle when multiple diseases appear together?
- **Rare disease classes:** Does compression disproportionately affect diseases with fewer training examples?

We can also use the **Taxicab CIE method** to rank and identify images most affected by compression, even without manually labeling every environmental condition.

## 9. Key Takeaways

1. Compression can amplify existing biases.
2. Overall accuracy can hide performance differences between groups.
3. Aggressive pruning caused more damage than quantization in this experiment.
4. CIEs help identify the specific examples most affected by compression.
5. We can investigate whether compression creates similar biases in plant-disease classification.

**Our Research Opportunity:**

We should not only investigate whether compression reduces model accuracy, but also whether it makes the model less reliable for rare diseases, crop varieties, and challenging environmental conditions.