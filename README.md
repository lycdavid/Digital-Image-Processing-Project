# CT Rectal Tumor Segmentation with U-Net, TransUNet and U-KAN

This repository contains the implementation and comparison of three representative deep learning–based medical image segmentation models—**U-Net**, **TransUNet**, and **U-KAN**—for **automatic rectal tumor segmentation from CT images**.  
The project was completed as part of a *Medical Image Processing* course design.

---

## 1. Project Background

Rectal cancer is one of the most common malignant tumors of the digestive system.  
In clinical practice, CT images are widely used for tumor localization, range assessment, and treatment planning. Accurate segmentation of rectal tumors from CT images is a prerequisite for tumor volume estimation, lesion evaluation, and therapeutic response analysis.

However, rectal tumor segmentation is challenging due to:
- blurred boundaries,
- irregular tumor shapes,
- limited contrast between tumor and surrounding tissues.

This project aims to implement and compare multiple **encoder–decoder–based segmentation models** under a unified experimental setting, focusing on **algorithm implementation, evaluation, and analysis**, rather than proposing new network architectures.

---

## 2. Implemented Models

All models follow a **U-shaped encoder–decoder framework**, with differences mainly in feature modeling strategies.

### 2.1 U-Net
- Classical convolutional encoder–decoder architecture.
- Multi-scale feature extraction with skip connections.
- Serves as a **baseline model**.

### 2.2 TransUNet
- Extends U-Net by introducing **Transformer blocks** in the encoder.
- Combines local convolutional features with **global self-attention modeling**.
- Enhances long-range dependency modeling for complex tumor shapes.

### 2.3 U-KAN
- Maintains the U-shaped architecture while introducing **KAN (Kolmogorov–Arnold Network)** modules.
- Improves nonlinear feature representation through learnable function compositions.
- Emphasizes tumor detection capability and sensitivity.

---

## 3. Dataset and Experimental Setup

- **Data type**: Axial CT slices with pixel-level tumor annotations
- **Task**: Binary segmentation (tumor vs. background)
- **Data split**:  
  - Training: 2139 images  
  - Validation: 306 images  
  - Testing: 612 images  
  - Split ratio: 7 : 1 : 2 (consistent across all models)

All models were trained and evaluated using the same data splits to ensure fairness.

> **Note**: The dataset is not included in this repository due to size and privacy considerations.

---

## 4. Evaluation Metrics

Segmentation performance was evaluated using commonly adopted medical image segmentation metrics:

- Dice Similarity Coefficient (Dice)
- Intersection over Union (IoU)
- Precision (PPV)
- Sensitivity (Recall)
- Specificity
- Accuracy
- F1-score

### Special Case Handling
For CT slices without tumor regions (i.e., ground truth and prediction are both empty), Dice and IoU would result in an indeterminate form (0/0).  
In such cases, the metric value is set to **1**, as the prediction is considered completely correct. This handling better reflects actual clinical significance.

---

## 5. Experimental Results

Quantitative evaluation shows that all three models can successfully perform rectal tumor segmentation:

- **U-Net** provides stable baseline performance but shows limitations in boundary accuracy.
- **TransUNet** achieves the best overall performance in Dice, IoU, and F1-score, benefiting from global context modeling.
- **U-KAN** demonstrates higher Sensitivity and Recall, indicating strong tumor detection ability, though with slight over-segmentation in some cases.

Visualization results further confirm these observations:
- U-Net may under-segment small or complex tumors.
- TransUNet produces more consistent and smooth tumor boundaries.
- U-KAN tends to cover tumor regions more aggressively, reducing false negatives.

---

## 6. Environment

- Python 3.9
- PyTorch 1.13.1
- CUDA 11.6
- Recommended GPU: NVIDIA RTX 3090 / 4090

---

## 7. Repository Structure

```text
.
├── datasets/                 # Dataset loaders and instructions
│   ├── dataset_png.py
│   ├── dataset_synapse.py
│   └── README.md             # Dataset description
├── models/                   # Model implementations (U-Net / TransUNet)
├── outputs/                  # Training logs, metrics and visual results
├── train.py                  # Training script
├── test.py                   # Evaluation script
└── README.md
