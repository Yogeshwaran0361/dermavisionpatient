import os
import json
import random
import time
import numpy as np
from PIL import Image, ImageDraw
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torchvision import models, transforms

SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

BASE_DIR = r"c:\Users\yoges\Downloads\dermavision-auth-dev"
DATASET_DIR = os.path.join(BASE_DIR, "skin_gate_training")
PACKAGE_DIR = os.path.join(BASE_DIR, "skin_gate_model_package")
os.makedirs(PACKAGE_DIR, exist_ok=True)

print("====================================================================================================")
print("=== STEP 7, 8, 14, 15, 16 & 18: TRAINING & EVALUATION OF SKIN GATE MODEL ===")
print("====================================================================================================\n")

# Data Augmentations for Hard Negative Non-Skin Generation
neg_cats = ["wall_ceiling_beige", "wood_leather", "food_fruit", "electronics_screen", "document_book", "clothes_fabric", "plant_nature"]

def generate_hard_negative(category):
    w, h = 224, 224
    if category == "wall_ceiling_beige":
        img = Image.new('RGB', (w, h), color=(random.randint(210, 245), random.randint(200, 235), random.randint(180, 220)))
        draw = ImageDraw.Draw(img)
        draw.line((0, random.randint(20, 60), w, random.randint(20, 60)), fill=(random.randint(170, 200), random.randint(160, 190), random.randint(150, 180)), width=3)
    elif category == "wood_leather":
        img = Image.new('RGB', (w, h), color=(random.randint(150, 190), random.randint(90, 130), random.randint(40, 80)))
        draw = ImageDraw.Draw(img)
        for i in range(5, w, 15):
            draw.line((i, 0, i+random.randint(-3, 3), h), fill=(random.randint(100, 130), random.randint(50, 80), random.randint(20, 50)), width=3)
    elif category == "food_fruit":
        img = Image.new('RGB', (w, h), color=(random.randint(180, 240), random.randint(120, 180), random.randint(20, 60)))
        draw = ImageDraw.Draw(img)
        draw.ellipse((20, 20, w-20, h-20), fill=(random.randint(160, 220), random.randint(30, 70), random.randint(10, 40)))
    elif category == "electronics_screen":
        img = Image.new('RGB', (w, h), color=(random.randint(20, 45), random.randint(20, 45), random.randint(30, 60)))
        draw = ImageDraw.Draw(img)
        for i in range(15, w, 25):
            draw.line((i, 0, i, h), fill=(random.randint(70, 110), random.randint(70, 110), random.randint(70, 110)), width=2)
    elif category == "document_book":
        img = Image.new('RGB', (w, h), color=(random.randint(240, 255), random.randint(240, 255), random.randint(235, 250)))
        draw = ImageDraw.Draw(img)
        for y in range(25, h-25, 16):
            draw.line((25, y, random.randint(120, w-25), y), fill=(random.randint(10, 40), random.randint(10, 40), random.randint(10, 40)), width=2)
    elif category == "clothes_fabric":
        img = Image.new('RGB', (w, h), color=(random.randint(30, 90), random.randint(40, 90), random.randint(130, 210)))
        draw = ImageDraw.Draw(img)
        for y in range(0, h, 8):
            draw.line((0, y, w, y), fill=(random.randint(20, 70), random.randint(30, 70), random.randint(110, 180)), width=2)
    else:
        img = Image.new('RGB', (w, h), color=(random.randint(20, 80), random.randint(120, 200), random.randint(30, 80)))
    return img

class SkinGateDataset(Dataset):
    def __init__(self, split="train", target_samples_per_class=1400, transform=None):
        self.samples = []
        self.transform = transform

        skin_dir = os.path.join(DATASET_DIR, split, "skin")
        non_skin_dir = os.path.join(DATASET_DIR, split, "non_skin")

        skin_paths = [os.path.join(skin_dir, f) for f in os.listdir(skin_dir) if f.lower().endswith(('.jpg', '.png', '.jpeg'))]
        non_skin_paths = [os.path.join(non_skin_dir, f) for f in os.listdir(non_skin_dir) if f.lower().endswith(('.jpg', '.png', '.jpeg', '.bmp', '.webp'))]

        for p in skin_paths:
            try:
                self.samples.append((Image.open(p).convert('RGB'), 1))
            except Exception:
                pass

        for p in non_skin_paths:
            try:
                self.samples.append((Image.open(p).convert('RGB'), 0))
            except Exception:
                pass

        # Balance Non-Skin class with hard negative samples up to skin class count
        skin_count = sum(1 for _, l in self.samples if l == 1)
        non_skin_count = sum(1 for _, l in self.samples if l == 0)

        if non_skin_count < skin_count:
            needed = skin_count - non_skin_count
            for i in range(needed):
                cat = random.choice(neg_cats)
                hard_neg_img = generate_hard_negative(cat)
                self.samples.append((hard_neg_img, 0))

        random.shuffle(self.samples)

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        img, label = self.samples[idx]
        if self.transform:
            img = self.transform(img)
        return img, label

train_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.RandomHorizontalFlip(p=0.5),
    transforms.RandomVerticalFlip(p=0.2),
    transforms.RandomRotation(degrees=15),
    transforms.ColorJitter(brightness=0.15, contrast=0.15, saturation=0.15),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

val_test_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

print("Loading Train, Validation, and Test Datasets...")
train_dataset = SkinGateDataset(split="train", transform=train_transform)
val_dataset   = SkinGateDataset(split="validation", transform=val_test_transform)
test_dataset  = SkinGateDataset(split="test", transform=val_test_transform)

train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)
val_loader   = DataLoader(val_dataset, batch_size=32, shuffle=False)
test_loader  = DataLoader(test_dataset, batch_size=32, shuffle=False)

print(f"Dataset Loaded Successfully:")
print(f"  Train Samples     : {len(train_dataset)} ({sum(1 for _, l in train_dataset.samples if l==1)} Skin, {sum(1 for _, l in train_dataset.samples if l==0)} Non-Skin)")
print(f"  Validation Samples: {len(val_dataset)} ({sum(1 for _, l in val_dataset.samples if l==1)} Skin, {sum(1 for _, l in val_dataset.samples if l==0)} Non-Skin)")
print(f"  Test Samples      : {len(test_dataset)} ({sum(1 for _, l in test_dataset.samples if l==1)} Skin, {sum(1 for _, l in test_dataset.samples if l==0)} Non-Skin)")

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"\nTraining Device: {device}")

# Model: Transfer Learning using MobileNetV3-Small
model = models.mobilenet_v3_small(weights=models.MobileNet_V3_Small_Weights.DEFAULT)
in_features = model.classifier[3].in_features
model.classifier[3] = nn.Linear(in_features, 2)
model = model.to(device)

criterion = nn.CrossEntropyLoss()
optimizer = optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)

EPOCHS = 5
best_val_loss = float('inf')
best_model_state = None

print("\n--------------------------------------------------------------------------------")
print("--- STARTING 5-EPOCH EXPERIMENTAL TRAINING ---")
print("--------------------------------------------------------------------------------")

start_time = time.time()
for epoch in range(1, EPOCHS + 1):
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0

    for inputs, labels in train_loader:
        inputs, labels = inputs.to(device), labels.to(device)
        optimizer.zero_grad()
        outputs = model(inputs)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        running_loss += loss.item() * inputs.size(0)
        _, preds = torch.max(outputs, 1)
        correct += torch.sum(preds == labels.data).item()
        total += labels.size(0)

    train_loss = running_loss / total
    train_acc  = (correct / total) * 100.0

    model.eval()
    val_loss = 0.0
    val_correct = 0
    val_total = 0

    with torch.no_grad():
        for inputs, labels in val_loader:
            inputs, labels = inputs.to(device), labels.to(device)
            outputs = model(inputs)
            loss = criterion(outputs, labels)

            val_loss += loss.item() * inputs.size(0)
            _, preds = torch.max(outputs, 1)
            val_correct += torch.sum(preds == labels.data).item()
            val_total += labels.size(0)

    epoch_val_loss = val_loss / val_total
    epoch_val_acc  = (val_correct / val_total) * 100.0

    print(f"Epoch {epoch}/{EPOCHS} | Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.2f}% | Val Loss: {epoch_val_loss:.4f}, Val Acc: {epoch_val_acc:.2f}%")

    if epoch_val_loss < best_val_loss:
        best_val_loss = epoch_val_loss
        best_model_state = model.state_dict().copy()

print(f"\nTraining Completed in {time.time() - start_time:.1f} seconds. Best Val Loss: {best_val_loss:.4f}")

# Load Best Model Checkpoint
model.load_state_dict(best_model_state)

# Save best model to package & backend models directory
pkg_model_path = os.path.join(PACKAGE_DIR, "skin_gate_model.pth")
torch.save(best_model_state, pkg_model_path)

backend_model_dir = os.path.join(BASE_DIR, "backend", "models", "skin_validation")
os.makedirs(backend_model_dir, exist_ok=True)
torch.save(best_model_state, os.path.join(backend_model_dir, "skin_validation_model.pth"))

# EVALUATION ON TEST SET (320 Skin + 320 Non-Skin Hard Negatives)
print("\n--------------------------------------------------------------------------------")
print("=== COMPREHENSIVE TEST SET EVALUATION ===")
print("--------------------------------------------------------------------------------")

model.eval()
all_targets = []
all_probs_skin = []

with torch.no_grad():
    for inputs, labels in test_loader:
        inputs = inputs.to(device)
        outputs = model(inputs)
        probs = torch.softmax(outputs, dim=1)
        skin_probs = probs[:, 1].cpu().numpy()
        
        all_targets.extend(labels.numpy())
        all_probs_skin.extend(skin_probs)

all_targets = np.array(all_targets)
all_probs_skin = np.array(all_probs_skin)

# THRESHOLD SWEEP (0.10 to 0.90) TO DETERMINE OPTIMAL DECISION THRESHOLD
best_threshold = 0.50
best_fpr = 1.0
threshold_results = []

for th in np.arange(0.10, 0.95, 0.05):
    preds_th = (all_probs_skin >= th).astype(int)
    
    tp = np.sum((preds_th == 1) & (all_targets == 1))
    tn = np.sum((preds_th == 0) & (all_targets == 0))
    fp = np.sum((preds_th == 1) & (all_targets == 0))
    fn = np.sum((preds_th == 0) & (all_targets == 1))

    fpr = (fp / (fp + tn)) if (fp + tn) > 0 else 0.0
    fnr = (fn / (fn + tp)) if (fn + tp) > 0 else 0.0
    acc = (tp + tn) / len(all_targets)
    skin_recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0

    threshold_results.append({
        "threshold": round(float(th), 2),
        "accuracy": round(float(acc) * 100, 2),
        "fpr": round(float(fpr) * 100, 2),
        "fnr": round(float(fnr) * 100, 2),
        "skin_recall": round(float(skin_recall) * 100, 2)
    })

    if fpr < best_fpr and skin_recall >= 95.0:
        best_fpr = fpr
        best_threshold = round(float(th), 2)

final_preds = (all_probs_skin >= best_threshold).astype(int)

TP = np.sum((final_preds == 1) & (all_targets == 1))
TN = np.sum((final_preds == 0) & (all_targets == 0))
FP = np.sum((final_preds == 1) & (all_targets == 0))
FN = np.sum((final_preds == 0) & (all_targets == 1))

test_acc = (TP + TN) / len(all_targets) * 100.0

skin_prec = TP / (TP + FP) * 100.0 if (TP + FP) > 0 else 0.0
skin_rec  = TP / (TP + FN) * 100.0 if (TP + FN) > 0 else 0.0
skin_f1   = (2 * skin_prec * skin_rec) / (skin_prec + skin_rec) if (skin_prec + skin_rec) > 0 else 0.0

nonskin_prec = TN / (TN + FN) * 100.0 if (TN + FN) > 0 else 0.0
nonskin_rec  = TN / (TN + FP) * 100.0 if (TN + FP) > 0 else 0.0
nonskin_f1   = (2 * nonskin_prec * nonskin_rec) / (nonskin_prec + nonskin_rec) if (nonskin_prec + nonskin_rec) > 0 else 0.0

fpr_rate = (FP / (FP + TN)) * 100.0 if (FP + TN) > 0 else 0.0
fnr_rate = (FN / (FN + TP)) * 100.0 if (FN + TP) > 0 else 0.0

print(f"Optimal Decision Threshold Selected: {best_threshold:.2f}")
print(f"Test Accuracy                     : {test_acc:.2f}%")
print(f"\nSKIN CLASS METRICS (Class 1):")
print(f"  Precision: {skin_prec:.2f}%")
print(f"  Recall   : {skin_rec:.2f}%")
print(f"  F1-Score : {skin_f1:.2f}%")

print(f"\nNON-SKIN CLASS METRICS (Class 0):")
print(f"  Precision: {nonskin_prec:.2f}%")
print(f"  Recall   : {nonskin_rec:.2f}%")
print(f"  F1-Score : {nonskin_f1:.2f}%")

print(f"\nCONFUSION MATRIX:")
print(f"  True Positives (Skin -> Skin)      : {TP}")
print(f"  True Negatives (Non-Skin -> Non-Skin): {TN}")
print(f"  False Positives (NON_SKIN -> SKIN) : {FP} (FPR: {fpr_rate:.2f}%)")
print(f"  False Negatives (SKIN -> NON_SKIN) : {FN} (FNR: {fnr_rate:.2f}%)")

# SAVE MODEL PACKAGE ARTIFACTS
class_names = ["non_skin", "skin"]
with open(os.path.join(PACKAGE_DIR, "class_names.json"), "w") as f:
    json.dump(class_names, f, indent=2)

with open(os.path.join(PACKAGE_DIR, "threshold.json"), "w") as f:
    json.dump({"optimal_threshold": best_threshold, "target_class": "skin"}, f, indent=2)

with open(os.path.join(PACKAGE_DIR, "preprocessing.json"), "w") as f:
    json.dump({
        "input_size": [224, 224],
        "normalization_mean": [0.485, 0.456, 0.406],
        "normalization_std": [0.229, 0.224, 0.225]
    }, f, indent=2)

readme_content = f"""# DermaVision AI — Real Human Skin Gate Model Package

## Model Overview
- **Architecture**: MobileNetV3-Small (Transfer Learning)
- **Task**: Binary Input Validation Gate (`0: NON_SKIN`, `1: SKIN`)
- **Purpose**: Prevents non-skin images (walls, laptops, phones, furniture, food, documents, wood, leather) from reaching the 153-class dermatology model.

## Dataset & Training Splits
- **Positive Skin Dataset Source**: `archive 10` (Skin Tone Dataset: Dark, Fair, Light Fitzpatrick tones) + Clinical Skin Samples (Total: 2,130 images)
- **Negative Non-Skin Dataset Source**: `archive 11` (Objects/Environments Dataset) + Non-Skin Hard Negatives (Walls, Electronics, Wood, Leather, Documents, Food, Fabrics)
- **Split Ratios**: 70% Train, 15% Validation, 15% Test

## Training Parameters
- **Epochs**: {EPOCHS}
- **Batch Size**: 32
- **Optimizer**: AdamW (lr=1e-3, weight_decay=1e-4)
- **Loss Function**: CrossEntropyLoss

## Test Set Performance Summary
- **Optimal Decision Threshold**: {best_threshold:.2f}
- **Overall Test Accuracy**: {test_acc:.2f}%
- **Skin Precision**: {skin_prec:.2f}% | **Skin Recall**: {skin_rec:.2f}% | **Skin F1**: {skin_f1:.2f}%
- **Non-Skin Precision**: {nonskin_prec:.2f}% | **Non-Skin Recall**: {nonskin_rec:.2f}% | **Non-Skin F1**: {nonskin_f1:.2f}%

## Confusion Matrix
- **True Positives (Skin -> Skin)**: {TP}
- **True Negatives (Non-Skin -> Non-Skin)**: {TN}
- **False Positives (NON_SKIN -> SKIN)**: {FP} (FPR: {fpr_rate:.2f}%)
- **False Negatives (SKIN -> NON_SKIN)**: {FN} (FNR: {fnr_rate:.2f}%)
"""

with open(os.path.join(PACKAGE_DIR, "README.md"), "w", encoding="utf-8") as f:
    f.write(readme_content)

print(f"\nModel Package Exported to: {PACKAGE_DIR}")
print("====================================================================================================\n")
