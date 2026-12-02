# Compression Methods Primer

## 1. Unstructured Pruning

- **What is removed?** Individual weights with low importance, often those with small absolute values.
- **What does sparsity mean?** The percentage of weights set to zero. For example, 80% sparsity means 80% of the weights are zero.
- **Why might accuracy change?** Some removed weights may still contribute to useful features. Removing too many can weaken the model’s ability to make correct predictions.

## 2. Structured Pruning

- **What is removed?** Whole groups of parameters, such as convolutional filters, channels, or neurons.
- **How does it differ from unstructured pruning?** Unstructured pruning removes individual weights throughout the network. Structured pruning removes complete, organized units, producing a smaller network with regular dimensions.
- **Why can it reduce inference cost?** The smaller network performs fewer operations and uses smaller intermediate tensors. Standard CPUs can run it efficiently without needing special sparse-matrix support.

## 3. Post-Training Quantization (PTQ)

- **What does INT8 quantization do?** It converts model values, commonly stored as 32-bit floating-point numbers, into 8-bit integers. This reduces storage and can make inference faster on hardware that supports efficient INT8 operations.
- **What are scale and zero-point?** They map real values to integer values. The **scale** determines the size of each quantization step; the **zero-point** represents real zero in the integer range.
- **What is calibration, and why is it needed?** In PTQ, calibration usually means running representative data through the trained model to estimate activation ranges and choose quantization parameters. This helps keep rounding and clipping errors small.

## 4. Fair Comparison

- **Why match model size and CPU latency?** Matching model size compares methods under the same storage budget. Matching CPU latency compares them under the same speed constraint. This shows which method gives better diagnostic performance for a similar deployment cost.
- **Why is accuracy alone insufficient?** Overall accuracy can hide failures on specific disease classes and unreliable confidence scores. Evaluation should also include worst-class accuracy, calibration, model size, and real CPU latency.

## 5. Key Takeaway

Unstructured pruning creates zeros, but an ordinary CPU may still process the weight matrix using the same dense operations. Unless the software or hardware can skip those zeros efficiently, fewer nonzero weights do not automatically mean fewer operations or faster inference.