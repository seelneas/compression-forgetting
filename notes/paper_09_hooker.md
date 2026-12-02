# Paper 09: PlantDoc: A Dataset for Visual Plant Disease Detection

## 1. Research Problem
Plant-disease models trained on clean, laboratory images may fail in real farm settings, where lighting, backgrounds, and image quality vary.

## 2. Methodology
The authors introduce PlantDoc, a dataset of real-world plant images. Each image is labeled with disease information, and bounding boxes identify the location of leaves for object detection.

## 3. Experimental Setup
- **Dataset:** 2,598 images covering 13 plant species and 27 classes.
- **Classification models:** VGG16, Inception V3, and InceptionResNet V2.
- **Object detection models:** Faster R-CNN and MobileNet SSD.

## 4. Key Findings
- Models trained on controlled datasets performed poorly on real-world images.
- Fine-tuning on PlantDoc improved classification accuracy by up to 31 percentage points, reaching 70.53%.
- Faster R-CNN achieved a mean Average Precision (mAP) of 38.9 for detecting and classifying diseased leaves.

## 5. Mobile Deployment
The authors used MobileNet SSD in a mobile application to locate leaves and predict disease classes in real time on a mobile CPU.

## 6. Limitations
PlantDoc is relatively small, and some visually similar diseases remain difficult to distinguish due to limited training examples and labeling challenges.

## 7. Connection to Our Research
- **What we can reuse:** Use PlantDoc to evaluate plant-disease models under realistic image conditions and consider MobileNet SSD for mobile deployment.
- **What we can investigate:** Compare compressed models on PlantVillage and PlantDoc to see whether pruning or quantization causes greater accuracy loss on noisy, real-world images. Use PIE/CIE-style analysis to identify examples most affected by compression.

## 8. Key Takeaway
Good performance on clean images does not guarantee real-world reliability. PlantDoc helps test whether plant-disease models remain accurate in complex environments.