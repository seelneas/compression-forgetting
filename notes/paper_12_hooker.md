# Paper 12: DepGraph: Towards Any Structural Pruning

## 1. Research Problem
Structural pruning removes groups of parameters to make models smaller and faster. However, layers often depend on each other, so pruning one layer may require coordinated changes elsewhere. Existing methods often rely on architecture-specific rules.

## 2. Methodology
DepGraph automatically identifies dependencies between layers and groups connected parameters that must be pruned together. It then uses group-level importance to identify groups that can be safely removed.

## 3. Experimental Setup
- **Datasets:** CIFAR-10/100, ImageNet, AGNews, ModelNet40, and PPI.
- **Models:** CNNs, Vision Transformers, RNNs, GNNs, and other architectures.
- **Metrics:** Classification accuracy and theoretical speedup measured through reduced multiply-accumulate operations (MACs).

## 4. Key Findings
- DepGraph automates structural pruning without requiring manually designed rules for each architecture.
- It achieved competitive results across many network types.
- On CIFAR-10, a pruned ResNet-56 achieved a reported 2.57× speedup with 93.64% accuracy, compared with 93.53% for the original model.

## 5. Dependency Modeling and Group-Level Pruning
Pruning a parameter group can affect connected layers. DepGraph represents these relationships as a dependency graph and evaluates connected groups together, helping preserve valid network structure.

## 6. Limitations
Learned sparsity can sometimes prune certain dimensions too aggressively, potentially reducing them to a size of one and damaging accuracy.

## 7. Connection to Our Research
- **What we can reuse:** Use DepGraph to automate structured pruning of plant-disease models, including architectures with residual connections.
- **What we can investigate:** Compare its accuracy and speed benefits across CNNs and Vision Transformers, and evaluate whether it can make larger models practical for mobile deployment.

## 8. Key Takeaway
DepGraph automates dependency-aware structural pruning across different architectures, helping reduce computation while maintaining model accuracy.