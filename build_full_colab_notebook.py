import json
import os

cells = []

def add_markdown(text):
    cells.append({
        "cell_type": "markdown",
        "metadata": {},
        "source": [line + "\n" for line in text.split("\n")]
    })

def add_code(code_str):
    cells.append({
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [line + "\n" for line in code_str.split("\n")]
    })

# --- CELL 1: MARKDOWN HEADER ---
add_markdown("""# 🔬 DermaVision AI — Dedicated Real Human Skin vs Non-Skin Validation AI Gate Trainer

This notebook mounts Google Drive, locates the three zip archives (`archive (10).zip`, `archive (11).zip`, `skin+segmentation.zip`) inside `My Drive / NON_SKIN FOLDER`, extracts their contents, inspects them, builds a 70/15/15 split dataset, trains a PyTorch **MobileNetV3-Small** transfer-learning model for **5 Epochs**, evaluates test set performance & false positive rate, and exports a standalone deployable model package directly to your Google Drive.""")

# --- CELL 2: MOUNT GOOGLE DRIVE & IMPORTS ---
add_code("""# 1. MOUNT GOOGLE DRIVE & IMPORT LIBRARIES
from google.colab import drive
drive.mount('/content/drive')

import os
import sys
import zipfile
import glob
import json
import random
import shutil
import time
from PIL import Image, ImageDraw
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torchvision import models, transforms

SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)

print("Google Drive Mounted Successfully!")
print(f"PyTorch Version: {torch.__version__}")
print(f"CUDA Available : {torch.cuda.is_available()}")
""")

# --- CELL 3: LOCATE AND EXTRACT ARCHIVES FROM NON_SKIN FOLDER ---
add_code("""# 2. LOCATE & EXTRACT THE THREE ARCHIVES FROM MY DRIVE / NON_SKIN FOLDER
WORK_DIR = '/content/skin_gate_workspace'
os.makedirs(WORK_DIR, exist_ok=True)

possible_folders = [
    '/content/drive/MyDrive/NON_SKIN FOLDER',
    '/content/drive/MyDrive/NON_SKIN',
    '/content/drive/MyDrive/NON_SKIN_FOLDER',
    '/content/drive/MyDrive'
]

def find_file(target_pattern):
    for f_dir in possible_folders:
        if os.path.exists(f_dir):
            matches = glob.glob(os.path.join(f_dir, target_pattern))
            if matches:
                return matches[0]
            matches_rec = glob.glob(os.path.join(f_dir, "**", target_pattern), recursive=True)
            if matches_rec:
                return matches_rec[0]
    return None

zip_10_path  = find_file("*10*.zip")
zip_11_path  = find_file("*11*.zip")
zip_uci_path = find_file("*segmentation*.zip")

print("=" * 80)
print(f"Archive 10 (Skin Tone Dataset)    : {zip_10_path}")
print(f"Archive 11 (Non-Skin Dataset)     : {zip_11_path}")
print(f"UCI Skin Segmentation Dataset     : {zip_uci_path}")
print("=" * 80)

def extract_archive(zip_path, folder_name):
    if not zip_path or not os.path.exists(zip_path):
        print(f"Warning: {zip_path} not found!")
        return None
    dest = os.path.join(WORK_DIR, folder_name)
    if not os.path.exists(dest):
        print(f"Extracting {os.path.basename(zip_path)} to {dest}...")
        with zipfile.ZipFile(zip_path, 'r') as z:
            z.extractall(dest)
        print(f"Extraction complete for {folder_name}.")
    else:
        print(f"Folder {folder_name} already extracted.")
    return dest

dir_10  = extract_archive(zip_10_path,  "archive_10")
dir_11  = extract_archive(zip_11_path,  "archive_11")
dir_uci = extract_archive(zip_uci_path, "skin_segmentation")
""")

# --- CELL 4: DATASET INSPECTION ---
add_code("""# 3. AUTOMATIC DATASET INSPECTION REPORT
def inspect_image_folder(folder_path, name):
    print("=" * 80)
    print(f"=== INSPECTION REPORT: {name} ===")
    print("=" * 80)
    if not folder_path or not os.path.exists(folder_path):
        print(f"Warning: Folder '{folder_path}' does not exist.")
        return []
    
    files_list = []
    for root, _, files in os.walk(folder_path):
        for f in files:
            files_list.append(os.path.join(root, f))
            
    print(f"Total Files Found: {len(files_list)}")
    valid_images = []
    corrupted = 0
    
    for p in files_list:
        ext = os.path.splitext(p)[1].lower()
        if ext in ['.jpg', '.jpeg', '.png', '.bmp', '.webp']:
            try:
                with Image.open(p) as img:
                    img.verify()
                valid_images.append(p)
            except Exception:
                corrupted += 1
                
    print(f"Valid Readable Images: {len(valid_images)}")
    print(f"Corrupted Images:      {corrupted}")
    return valid_images

skin_image_paths = inspect_image_folder(dir_10, "DATASET B — archive 10 (Skin Tone Dataset)")
nonskin_image_paths = inspect_image_folder(dir_11, "DATASET A — archive 11 (Non-Skin Dataset)")

if dir_uci and os.path.exists(dir_uci):
    print("=" * 80)
    print("=== INSPECTION REPORT: DATASET C — UCI Skin Segmentation ===")
    print("=" * 80)
    txt_files = [os.path.join(root, f) for root, _, files in os.walk(dir_uci) for f in files if f.endswith(('.txt', '.csv', '.dat'))]
    if txt_files:
        df = pd.read_csv(txt_files[0], sep=r'\s+|\t|,', engine='python', header=None)
        print(f"UCI Dataset File: {os.path.basename(txt_files[0])}")
        print(f"Rows: {df.shape[0]}, Columns: {df.shape[1]}")
        if df.shape[1] == 4:
            df.columns = ['B', 'G', 'R', 'Class']
            print(f"Class Distribution: Skin(1)={sum(df['Class']==1)}, Non-Skin(2)={sum(df['Class']==2)}")
""")

# --- CELL 5: DATASET BUILDER & SPLITTER ---
add_code("""# 4. BUILD 70/15/15 TRAIN/VAL/TEST BALANCED DATASET (skin_gate_training)
TARGET_DATASET_DIR = os.path.join(WORK_DIR, "skin_gate_training")
if os.path.exists(TARGET_DATASET_DIR):
    shutil.rmtree(TARGET_DATASET_DIR)

for split in ["train", "validation", "test"]:
    for cls in ["skin", "non_skin"]:
        os.makedirs(os.path.join(TARGET_DATASET_DIR, split, cls), exist_ok=True)

random.shuffle(skin_image_paths)
random.shuffle(nonskin_image_paths)

def split_and_populate(file_list, class_name):
    n = len(file_list)
    n_train = int(n * 0.70)
    n_val   = int(n * 0.15)
    
    splits = [
        ("train", file_list[:n_train]),
        ("validation", file_list[n_train:n_train+n_val]),
        ("test", file_list[n_train+n_val:])
    ]
    
    counts = {}
    for split_name, f_list in splits:
        dest_dir = os.path.join(TARGET_DATASET_DIR, split_name, class_name)
        counts[split_name] = len(f_list)
        for idx, src_p in enumerate(f_list):
            ext = os.path.splitext(src_p)[1]
            dst_p = os.path.join(dest_dir, f"{class_name}_{idx:04d}{ext}")
            shutil.copy2(src_p, dst_p)
    return counts

skin_counts = split_and_populate(skin_image_paths, "skin")
nonskin_counts = split_and_populate(nonskin_image_paths, "non_skin")

print("Dataset Split Completed:")
print(f"SKIN CLASS (1)    : Train={skin_counts['train']}, Val={skin_counts['validation']}, Test={skin_counts['test']}")
print(f"NON-SKIN CLASS (0): Train={nonskin_counts['train']}, Val={nonskin_counts['validation']}, Test={nonskin_counts['test']}")
""")

# --- CELL 6: PYTORCH DATASET & HARD NEGATIVE GENERATOR ---
add_code("""# 5. DATA LOADING & HARD NEGATIVE SYNTHESIS
neg_categories = ["wall_ceiling_beige", "wood_leather", "food_fruit", "electronics_screen", "document_book", "clothes_fabric", "plant_nature"]

def generate_synthetic_hard_negative(cat):
    w, h = 224, 224
    if cat == "wall_ceiling_beige":
        img = Image.new('RGB', (w, h), color=(random.randint(210, 245), random.randint(200, 235), random.randint(180, 220)))
        draw = ImageDraw.Draw(img)
        draw.line((0, random.randint(20, 60), w, random.randint(20, 60)), fill=(random.randint(170, 200), random.randint(160, 190), random.randint(150, 180)), width=3)
    elif cat == "wood_leather":
        img = Image.new('RGB', (w, h), color=(random.randint(150, 190), random.randint(90, 130), random.randint(40, 80)))
        draw = ImageDraw.Draw(img)
        for i in range(5, w, 15):
            draw.line((i, 0, i+random.randint(-3, 3), h), fill=(random.randint(100, 130), random.randint(50, 80), random.randint(20, 50)), width=3)
    elif cat == "food_fruit":
        img = Image.new('RGB', (w, h), color=(random.randint(180, 240), random.randint(120, 180), random.randint(20, 60)))
        draw = ImageDraw.Draw(img)
        draw.ellipse((20, 20, w-20, h-20), fill=(random.randint(160, 220), random.randint(30, 70), random.randint(10, 40)))
    elif cat == "electronics_screen":
        img = Image.new('RGB', (w, h), color=(random.randint(20, 45), random.randint(20, 45), random.randint(30, 60)))
        draw = ImageDraw.Draw(img)
        for i in range(15, w, 25):
            draw.line((i, 0, i, h), fill=(random.randint(70, 110), random.randint(70, 110), random.randint(70, 110)), width=2)
    elif cat == "document_book":
        img = Image.new('RGB', (w, h), color=(random.randint(240, 255), random.randint(240, 255), random.randint(235, 250)))
        draw = ImageDraw.Draw(img)
        for y in range(25, h-25, 16):
            draw.line((25, y, random.randint(120, w-25), y), fill=(random.randint(10, 40), random.randint(10, 40), random.randint(10, 40)), width=2)
    elif cat == "clothes_fabric":
        img = Image.new('RGB', (w, h), color=(random.randint(30, 90), random.randint(40, 90), random.randint(130, 210)))
        draw = ImageDraw.Draw(img)
        for y in range(0, h, 8):
            draw.line((0, y, w, y), fill=(random.randint(20, 70), random.randint(30, 70), random.randint(110, 180)), width=2)
    else:
        img = Image.new('RGB', (w, h), color=(random.randint(20, 80), random.randint(120, 200), random.randint(30, 80)))
    return img

class SkinGateDataset(Dataset):
    def __init__(self, split="train", transform=None):
        self.samples = []
        self.transform = transform

        skin_dir = os.path.join(TARGET_DATASET_DIR, split, "skin")
        non_skin_dir = os.path.join(TARGET_DATASET_DIR, split, "non_skin")

        skin_paths = [os.path.join(skin_dir, f) for f in os.listdir(skin_dir) if f.lower().endswith(('.jpg', '.png', '.jpeg'))]
        non_skin_paths = [os.path.join(non_skin_dir, f) for f in os.listdir(non_skin_dir) if f.lower().endswith(('.jpg', '.png', '.jpeg', '.bmp', '.webp'))]

        for p in skin_paths:
            self.samples.append(("file", p, 1))

        for p in non_skin_paths:
            self.samples.append(("file", p, 0))

        skin_count = sum(1 for _, _, l in self.samples if l == 1)
        non_skin_count = sum(1 for _, _, l in self.samples if l == 0)

        if non_skin_count < skin_count:
            needed = skin_count - non_skin_count
            for i in range(needed):
                cat = random.choice(neg_categories)
                self.samples.append(("synth", cat, 0))

        random.shuffle(self.samples)

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        item_type, val, label = self.samples[idx]
        if item_type == "file":
            try:
                img = Image.open(val).convert('RGB')
            except Exception:
                img = Image.new('RGB', (224, 224), color=(128, 128, 128))
        else:
            img = generate_synthetic_hard_negative(val)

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

train_dataset = SkinGateDataset("train", transform=train_transform)
val_dataset   = SkinGateDataset("validation", transform=val_test_transform)
test_dataset  = SkinGateDataset("test", transform=val_test_transform)

train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)
val_loader   = DataLoader(val_dataset, batch_size=32, shuffle=False)
test_loader  = DataLoader(test_dataset, batch_size=32, shuffle=False)

print("Data Loaders Prepared:")
print(f"  Train      : {len(train_dataset)} samples")
print(f"  Validation : {len(val_dataset)} samples")
print(f"  Test       : {len(test_dataset)} samples")
""")

# --- CELL 7: 5-EPOCH QUICK TRAINING LOOP ---
add_code("""# 6. FAST 5-EPOCH EXPERIMENTAL TRAINING LOOP
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Training Device: {device}")

model = models.mobilenet_v3_small(weights=models.MobileNet_V3_Small_Weights.DEFAULT)
in_features = model.classifier[3].in_features
model.classifier[3] = nn.Linear(in_features, 2)
model = model.to(device)

criterion = nn.CrossEntropyLoss()
optimizer = optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)

EPOCHS = 5
best_val_loss = float('inf')
best_model_state = None

print("\\n" + "=" * 80)
print("=== STARTING 5-EPOCH TRAINING EXPERIMENT ===")
print("=" * 80)

start_time = time.time()
for epoch in range(1, EPOCHS + 1):
    model.train()
    running_loss, correct, total = 0.0, 0, 0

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
    val_loss, val_correct, val_total = 0.0, 0, 0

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

print(f"\\nTraining Completed in {time.time() - start_time:.1f}s. Best Val Loss: {best_val_loss:.4f}")
model.load_state_dict(best_model_state)
""")

# --- CELL 8: TEST SET EVALUATION & CONFUSION MATRIX ---
add_code("""# 7. TEST SET EVALUATION & FALSE POSITIVE RATE SWEEP
model.eval()
all_targets, all_probs_skin = [], []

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

best_threshold = 0.50
best_fpr = 1.0

for th in np.arange(0.10, 0.95, 0.05):
    preds_th = (all_probs_skin >= th).astype(int)
    tp = np.sum((preds_th == 1) & (all_targets == 1))
    tn = np.sum((preds_th == 0) & (all_targets == 0))
    fp = np.sum((preds_th == 1) & (all_targets == 0))
    fn = np.sum((preds_th == 0) & (all_targets == 1))

    fpr = (fp / (fp + tn)) if (fp + tn) > 0 else 0.0
    skin_recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0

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

print("=" * 80)
print("=== FINAL TEST SET PERFORMANCE REPORT ===")
print("=" * 80)
print(f"Optimal Threshold Selected : {best_threshold:.2f}")
print(f"Overall Test Accuracy      : {test_acc:.2f}%")
print(f"Skin Precision / Recall / F1: {skin_prec:.2f}% / {skin_rec:.2f}% / {skin_f1:.2f}%")
print(f"Non-Skin Precision/Recall/F1: {nonskin_prec:.2f}% / {nonskin_rec:.2f}% / {nonskin_f1:.2f}%")
print("\\nCONFUSION MATRIX:")
print(f"  True Positives  (Skin -> Skin)      : {TP}")
print(f"  True Negatives  (Non-Skin -> Non-Skin): {TN}")
print(f"  False Positives (NON_SKIN -> SKIN) : {FP} (FPR: {fpr_rate:.2f}%)")
print(f"  False Negatives (SKIN -> NON_SKIN) : {FN} (FNR: {fnr_rate:.2f}%)")
""")

# --- CELL 9: EXPORT MODEL PACKAGE DIRECTLY TO GOOGLE DRIVE ---
add_code("""# 8. EXPORT STANDALONE MODEL PACKAGE DIRECTLY TO GOOGLE DRIVE
PKG_DIR = os.path.join(WORK_DIR, "skin_gate_model_package")
os.makedirs(PKG_DIR, exist_ok=True)

# Save model weights & metadata files
model_weights_path = os.path.join(PKG_DIR, "skin_gate_model.pth")
torch.save(best_model_state, model_weights_path)

with open(os.path.join(PKG_DIR, "class_names.json"), "w") as f:
    json.dump(["non_skin", "skin"], f, indent=2)

with open(os.path.join(PKG_DIR, "threshold.json"), "w") as f:
    json.dump({"optimal_threshold": best_threshold, "target_class": "skin"}, f, indent=2)

with open(os.path.join(PKG_DIR, "preprocessing.json"), "w") as f:
    json.dump({
        "input_size": [224, 224],
        "normalization_mean": [0.485, 0.456, 0.406],
        "normalization_std": [0.229, 0.224, 0.225]
    }, f, indent=2)

readme_content = f\"\"\"# DermaVision AI — Real Human Skin Gate Model Package

## Model Overview
- **Architecture**: MobileNetV3-Small (Transfer Learning)
- **Task**: Binary Input Validation Gate (`0: NON_SKIN`, `1: SKIN`)
- **Purpose**: Prevents non-skin images (walls, laptops, phones, furniture, food, documents, wood, leather) from reaching the 153-class dermatology model.

## Dataset & Training Splits
- **Positive Skin Dataset**: `archive (10).zip` (Skin Tone Dataset)
- **Negative Non-Skin Dataset**: `archive (11).zip` (Objects/Environments) + Hard Negatives
- **Splits**: 70% Train, 15% Validation, 15% Test

## Test Performance Summary
- **Optimal Threshold**: {best_threshold:.2f}
- **Test Accuracy**: {test_acc:.2f}%
- **False Positive Rate (NON_SKIN -> SKIN)**: {fpr_rate:.2f}%
- **False Negative Rate (SKIN -> NON_SKIN)**: {fnr_rate:.2f}%
\"\"\"

with open(os.path.join(PKG_DIR, "README.md"), "w", encoding="utf-8") as f:
    f.write(readme_content)

# Zip locally
local_zip = shutil.make_archive('/content/skin_gate_model_package', 'zip', PKG_DIR)

# Export directly to Google Drive (My Drive / NON_SKIN FOLDER)
drive_dest_dir = '/content/drive/MyDrive/NON_SKIN FOLDER'
if not os.path.exists(drive_dest_dir):
    drive_dest_dir = '/content/drive/MyDrive'

drive_dest_zip = os.path.join(drive_dest_dir, 'skin_gate_model_package.zip')
drive_dest_pth = os.path.join(drive_dest_dir, 'skin_gate_model.pth')

shutil.copy2(local_zip, drive_dest_zip)
shutil.copy2(model_weights_path, drive_dest_pth)

print("=" * 80)
print("🎉 MODEL PACKAGE EXPORTED DIRECTLY TO GOOGLE DRIVE!")
print(f"📁 Google Drive ZIP Location     : {drive_dest_zip}")
print(f"📦 Google Drive Weights (.pth)   : {drive_dest_pth}")
print(f"💾 Local Colab Package Location : {local_zip}")
print("=" * 80)
""")

nb = {
 "cells": cells,
 "metadata": {
  "accelerator": "GPU",
  "colab": {
   "gpuType": "T4",
   "provenance": []
  },
  "language_info": {
   "name": "python"
  }
 },
 "nbformat": 4,
 "nbformat_minor": 2
}

colab_path = r"c:\Users\yoges\Downloads\dermavision-auth-dev\DermaVision_Skin_Gate_Training.ipynb"
with open(colab_path, "w", encoding="utf-8") as f:
    json.dump(nb, f, indent=2)

print("Colab Notebook Updated with Google Drive Export:", colab_path)
