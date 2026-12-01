
# Paper 04: To Prune, or Not to Prune – Exploring the Efficacy of Pruning for Model Compression

## 1. Research Problem

The researchers wanted to determine which approach produces better accuracy when both models have the same size:

- **Large-sparse:** Train a large model and then remove unnecessary weights.
- **Small-dense:** Train a smaller model from scratch.

## 2. Methodology

They used **Gradual Magnitude Pruning**.

Instead of removing weights all at once, they gradually remove the smallest weights during training. This allows the model to adjust and recover its accuracy.

## 3. Experimental Setup

- **Datasets:** ImageNet, Penn Tree Bank (PTB), and WMT16.
- **Models:** InceptionV3, MobileNet, LSTMs, and sequence-to-sequence models.
- **Compression levels:** 50%–97.5% sparsity.
- **Experiments:** Multiple models were trained to compare accuracy and model size.

## 4. Key Findings

Large-sparse models consistently performed better than small-dense models with similar parameter counts.

For example, a MobileNet with 90% of its weights removed achieved over 10 percentage points higher top-1 accuracy than a dense MobileNet with the same number of remaining parameters.

**Main takeaway:** Training a large model and gradually pruning it can produce better accuracy than training a small model from scratch.

## 5. The True Cost of Sparsity

Removing weights does not automatically reduce storage by the same amount.

Sparse models need extra information to keep track of which weights remain and where they are located. This is called **storage overhead**.

**Main takeaway:** We must measure the actual saved storage, including the extra information needed to represent sparse weights.

## 6. Optimal Compression Range

The researchers found that it is often better to:

- Start with a model 5–10 times larger than the desired final model.
- Gradually prune it to the required size.

This can produce better accuracy than aggressively pruning a model by 20 times.

## 7. Limitations

- Sparse storage overhead becomes more significant when using low-precision weights such as INT8.
- Some models experienced unstable results and required special pruning strategies.

## 8. Connection to Our Plant-Disease Research

We can apply gradual magnitude pruning to our plant-disease classification model.

We can investigate:

- Whether a large model pruned gradually performs better than a small model trained from scratch.
- How different pruning levels affect classification accuracy.
- How much actual storage is saved after accounting for storage overhead.
- Whether combining pruning with INT8 quantization provides additional benefits.

**Our Research Opportunity:**

Find the best balance between model size, memory usage, computational efficiency, and plant-disease classification accuracy.