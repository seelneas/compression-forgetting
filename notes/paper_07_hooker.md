# Paper 07: On Calibration of Modern Neural Networks

## 1. Research Problem
Neural networks can be overconfident: their predicted probabilities do not always reflect how likely they are to be correct. The paper studies how to make these confidence scores more reliable.

## 2. Methodology
The authors evaluate post-processing methods that adjust a trained model’s confidence scores using a separate validation set. Methods include histogram binning, isotonic regression, and several forms of Platt scaling.

## 3. Experimental Setup
- **Datasets:** Six vision datasets, including ImageNet and CIFAR-10/100, and four NLP datasets.
- **Models:** ResNets, Wide ResNets, DenseNets, LeNet, and several NLP architectures.
- **Metrics:** Expected Calibration Error (ECE), Maximum Calibration Error (MCE), and Negative Log Likelihood (NLL).

## 4. Key Findings
- Larger and deeper models, and models using Batch Normalization, were often less calibrated.
- Weight decay generally improved calibration.
- Models could improve classification accuracy while becoming worse at estimating reliable probabilities.

## 5. Measuring Miscalibration (ECE)
Expected Calibration Error (ECE) measures the gap between a model’s confidence and its actual accuracy. It groups predictions into confidence bins and calculates a weighted average of the differences.

## 6. Temperature Scaling
Temperature scaling adjusts the model’s logits using one learned parameter, called the temperature. It usually improves confidence calibration without changing the model’s predicted class, making it simple and efficient.

## 7. Limitations
More complex methods can overfit or fail to scale to datasets with many classes. Calibration methods may also provide little benefit when a model is already well-calibrated.

## 8. Connection to Our Plant-Disease Research
- **What we can reuse:** Apply temperature scaling to make the confidence scores of our plant-disease model more reliable.
- **What we can investigate:** Compare calibration before and after pruning or quantization, then test whether temperature scaling corrects any increase in overconfidence.

## 9. Key Takeaway
A model’s accuracy does not guarantee reliable confidence scores. Calibration methods such as temperature scaling can make its probabilities more trustworthy without changing its predicted classes.