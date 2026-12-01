# Paper 03: Understanding Sparsity in Deep Neural Networks

## 1. Research Problem

The researchers wanted to find out whether complex compression techniques are actually better than simple pruning methods.

They also investigated whether a pruned neural network can be trained from scratch and still achieve the same accuracy as a model pruned during training.

## 2. Methodology

They compared four techniques:

- **Magnitude Pruning:** Removes weights with the smallest absolute values.
- **Variational Dropout:** Uses a Bayesian approach to learn which weights should be removed.
- **L0 Regularization:** Encourages the network to use fewer non-zero weights.
- **Random Pruning:** Removes weights randomly as a baseline for comparison.

## 3. Experimental Setup

- **Datasets:** ImageNet and WMT 2014.
- **Models:** ResNet-50 and Transformer.
- **Compression levels:** 50%–98% sparsity.
- **Experiments:** More than 4,000 configurations were tested.

## 4. Key Findings

1. Complex compression techniques do not always perform better. Some worked well on one architecture but failed on another.
2. Simple magnitude pruning achieved similar or better results while requiring fewer computational resources.
3. Keeping the first convolutional layer unpruned improved the compression-accuracy trade-off for ResNet-50.
4. Training a sparse network from scratch did not achieve the same performance as pruning it during training.

**Main takeaway:** Simple magnitude pruning can be more effective and computationally cheaper than complex compression techniques.

## 5. Lottery Ticket Hypothesis

The Lottery Ticket Hypothesis suggests that a large neural network contains smaller subnetworks that can be trained independently and still achieve similar accuracy.

However, this paper found that, at large scale, training these sparse networks from scratch resulted in worse performance.

**In simple terms:** It is not enough to identify which weights to keep; how the network is trained also matters.

## 6. Technique Comparison

Magnitude pruning generally performed as well as or better than the complex methods.

It also:
- Required less memory and computation.
- Trained faster.
- Achieved competitive accuracy at high sparsity levels.

## 7. Limitations

- The researchers could not test every possible hyperparameter configuration.
- Only two main architectures were evaluated.
- Results may differ for other neural network architectures.

## 8. Connection to Our Plant-Disease Research

We can use magnitude pruning as our primary pruning technique because it is relatively simple and computationally efficient.

We can investigate:

- Whether magnitude pruning maintains plant-disease classification accuracy at high sparsity levels.
- Whether keeping the first convolutional layer unpruned improves performance.
- Whether visually similar diseases are more affected by aggressive pruning.
- Whether pruning during training performs better than training a sparse model from scratch.

**Our Research Opportunity:**

Investigate how pruning levels and pruning strategies affect the trade-off between model size, computational efficiency, and plant-disease classification accuracy.