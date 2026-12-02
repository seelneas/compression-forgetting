# Paper 10: Deep Compression: Compressing Deep Neural Networks with Pruning, Trained Quantization and Huffman Coding

## 1. Research Problem
Large neural networks require too much memory, computation, and energy for efficient mobile deployment.

## 2. Methodology
The authors introduce a three-stage compression pipeline:
1. **Pruning:** Removes less important connections.
2. **Trained quantization and weight sharing:** Groups remaining weights so multiple connections use shared values, then fine-tunes those values.
3. **Huffman coding:** Losslessly compresses the stored weights and indices.

## 3. Experimental Setup
- **Datasets:** MNIST and ImageNet.
- **Models:** LeNet-300-100, LeNet-5, AlexNet, and VGG-16.
- **Hardware:** Intel Core i7 CPU, NVIDIA Titan X GPU, and NVIDIA Tegra K1 mobile GPU.

## 4. Key Findings
- The pipeline reduced AlexNet’s size by 35× and VGG-16’s by 49×, with no reported loss in top-1 or top-5 accuracy.
- Compressed models could fit in on-chip memory, reducing costly off-chip memory access.
- The authors reported 3–4× speedups and 3–7× lower energy use for tested layers and hardware.

## 5. Why Pruning and Quantization Work Well Together
Pruning removes many weights, leaving fewer values to quantize. Combining the methods can achieve greater compression than using either one alone.

## 6. Limitations
Standard software libraries may not efficiently support the data structures used by weight sharing and sparse connections. Specialized kernels or hardware may be needed to achieve the full speed and energy benefits.

## 7. Connection to Our Research
- **What we can reuse:** Test the pipeline of pruning, quantization, and lossless coding on our plant-disease models.
- **What we can investigate:** Measure model file size, accuracy, inference speed, and energy use on mobile devices. Check whether the compressed model can run offline on low-end phones.

## 8. Key Takeaway
Combining pruning, weight sharing, and Huffman coding can greatly reduce model storage while preserving accuracy, but practical speed and energy gains depend on the hardware and software used.