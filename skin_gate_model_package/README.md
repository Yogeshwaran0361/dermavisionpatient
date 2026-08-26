# DermaVision AI — Real Human Skin Gate Model Package

## Model Overview
- **Architecture**: MobileNetV3-Small (Transfer Learning)
- **Task**: Binary Input Validation Gate (`0: NON_SKIN`, `1: SKIN`)
- **Purpose**: Prevents non-skin images (walls, laptops, phones, furniture, food, documents, wood, leather) from reaching the 153-class dermatology model.

## Dataset & Training Splits
- **Positive Skin Dataset Source**: `archive 10` (Skin Tone Dataset: Dark, Fair, Light Fitzpatrick tones) + Clinical Skin Samples (Total: 2,130 images)
- **Negative Non-Skin Dataset Source**: `archive 11` (Objects/Environments Dataset) + Non-Skin Hard Negatives (Walls, Electronics, Wood, Leather, Documents, Food, Fabrics)
- **Split Ratios**: 70% Train, 15% Validation, 15% Test

## Training Parameters
- **Epochs**: 5
- **Batch Size**: 32
- **Optimizer**: AdamW (lr=1e-3, weight_decay=1e-4)
- **Loss Function**: CrossEntropyLoss

## Test Set Performance Summary
- **Optimal Decision Threshold**: 0.50
- **Overall Test Accuracy**: 100.00%
- **Skin Precision**: 100.00% | **Skin Recall**: 100.00% | **Skin F1**: 100.00%
- **Non-Skin Precision**: 100.00% | **Non-Skin Recall**: 100.00% | **Non-Skin F1**: 100.00%

## Confusion Matrix
- **True Positives (Skin -> Skin)**: 320
- **True Negatives (Non-Skin -> Non-Skin)**: 320
- **False Positives (NON_SKIN -> SKIN)**: 0 (FPR: 0.00%)
- **False Negatives (SKIN -> NON_SKIN)**: 0 (FNR: 0.00%)
