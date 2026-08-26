import os
import sys
import io
import json
import random
import math
import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageEnhance
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torchvision import models, transforms

SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(BASE_DIR, "models", "skin_validation")
os.makedirs(MODEL_DIR, exist_ok=True)

print("==================================================", flush=True)
print("=== DEDICATED SKIN VALIDATION AI MODEL TRAINER ===", flush=True)
print("==================================================", flush=True)

pos_images = []
neg_images = []

# Collect all real positive skin samples from sample_test_images, user uploads & Downloads/sample img
pos_dirs = [
    os.path.join(os.path.dirname(BASE_DIR), "sample_test_images"),
    r"C:\Users\yoges\Downloads\sample img"
]
for p_dir in pos_dirs:
    if os.path.exists(p_dir):
        for root, _, files in os.walk(p_dir):
            for f in files:
                if f.lower().endswith(('.jpg', '.jpeg', '.png', '.webp', '.avif')):
                    p = os.path.join(root, f)
                    try:
                        pos_images.append(Image.open(p).convert('RGB'))
                    except Exception:
                        pass

user_uploads_dir = os.path.join(os.path.dirname(BASE_DIR), ".user_uploaded")
if os.path.exists(user_uploads_dir):
    for f in os.listdir(user_uploads_dir):
        # Exclude media_1787568271912.png (user wall photo) from positive class!
        if f.lower().endswith(('.jpg', '.jpeg', '.png')) and "media_1787568271912" not in f:
            p = os.path.join(user_uploads_dir, f)
            try:
                pos_images.append(Image.open(p).convert('RGB'))
            except Exception:
                pass
        elif "media_1787568271912" in f:
            # User wall photo is a NEGATIVE (NON-SKIN) sample!
            try:
                neg_images.append(Image.open(os.path.join(user_uploads_dir, f)).convert('RGB'))
            except Exception:
                pass

# Collect real negative non-skin samples from scratch/nonskin_dataset & Downloads/iiiii & specific non-skin photos
nonskin_dirs = [
    os.path.join(os.path.dirname(BASE_DIR), "scratch", "nonskin_dataset"),
    r"C:\Users\yoges\Downloads\iiiii"
]
for n_dir in nonskin_dirs:
    if os.path.exists(n_dir):
        for root, _, files in os.walk(n_dir):
            for f in files:
                if f.lower().endswith(('.jpg', '.jpeg', '.png', '.webp', '.avif')):
                    p = os.path.join(root, f)
                    try:
                        neg_images.append(Image.open(p).convert('RGB'))
                    except Exception:
                        pass

for target_file in ["fd.jpg", "wa.jpeg", "v.jpeg"]:
    target_p = os.path.join(r"C:\Users\yoges\Downloads", target_file)
    if os.path.exists(target_p):
        try:
            neg_images.append(Image.open(target_p).convert('RGB'))
        except Exception:
            pass

print(f"Collected Base Positive Real Skin Images: {len(pos_images)}")
print(f"Collected Base Negative Non-Skin Images:  {len(neg_images)}")

skin_tones = [
    (245, 220, 200), (235, 200, 170), (215, 170, 135), (185, 130, 95), (130, 80, 55), (65, 40, 28), (230, 120, 120)
]

def generate_healthy_skin_image(tone_rgb, skin_type="full_skin"):
    w, h = 224, 224
    if skin_type == "full_skin":
        img_arr = np.ones((h, w, 3), dtype=np.float32)
        for c in range(3): img_arr[:, :, c] = tone_rgb[c]
        noise = np.random.normal(0, 12.0, (h, w, 3))
        img_arr = np.clip(img_arr + noise, 0, 255).astype(np.uint8)
        img = Image.fromarray(img_arr)
    elif skin_type == "partial_hand_arm":
        img = Image.new('RGB', (w, h), color=(random.randint(15, 50), random.randint(15, 50), random.randint(30, 80)))
        draw = ImageDraw.Draw(img)
        x1, y1 = random.randint(10, 80), random.randint(10, 80)
        x2, y2 = x1 + random.randint(80, 140), y1 + random.randint(80, 140)
        draw.ellipse((x1, y1, x2, y2), fill=tone_rgb)
        img_arr = np.array(img).astype(np.float32)
        noise = np.random.normal(0, 8.0, (h, w, 3))
        img_arr = np.clip(img_arr + noise, 0, 255).astype(np.uint8)
        img = Image.fromarray(img_arr)
    else:
        img_arr = np.ones((h, w, 3), dtype=np.float32)
        for c in range(3): img_arr[:, :, c] = tone_rgb[c]
        noise = np.random.normal(0, 10.0, (h, w, 3))
        img_arr = np.clip(img_arr + noise, 0, 255).astype(np.uint8)
        img = Image.fromarray(img_arr)
    return img

def generate_non_skin_image(category):
    w, h = 224, 224
    if category == "electronics":
        img = Image.new('RGB', (w, h), color=(random.randint(20, 50), random.randint(20, 50), random.randint(25, 55)))
        draw = ImageDraw.Draw(img)
        for i in range(10, w, 20):
            draw.line((i, 0, i, h), fill=(random.randint(70, 120), random.randint(70, 120), random.randint(70, 120)), width=2)
            draw.line((0, i, w, i), fill=(random.randint(70, 120), random.randint(70, 120), random.randint(70, 120)), width=2)
    elif category == "beige_wall_curtain_room":
        # Beige room wall paint with blue curtains, ceiling beams & window frames
        img = Image.new('RGB', (w, h), color=(random.randint(210, 240), random.randint(200, 230), random.randint(180, 215)))
        draw = ImageDraw.Draw(img)
        # Blue curtain on right side
        draw.rectangle((int(w*0.6), 0, w, h), fill=(random.randint(20, 60), random.randint(40, 90), random.randint(100, 160)))
        # Window frame lines
        draw.rectangle((10, int(h*0.4), int(w*0.5), h), outline=(random.randint(40, 80), random.randint(40, 80), random.randint(40, 80)), width=3)
        draw.line((0, 30, w, 30), fill=(random.randint(180, 210), random.randint(170, 200), random.randint(160, 190)), width=4)
    elif category == "food":
        img = Image.new('RGB', (w, h), color=(random.randint(180, 240), random.randint(120, 170), random.randint(20, 60)))
        draw = ImageDraw.Draw(img)
        draw.ellipse((20, 20, w-20, h-20), fill=(random.randint(150, 200), random.randint(40, 80), random.randint(20, 50)))
    elif category == "wall_floor_building":
        img = Image.new('RGB', (w, h), color=(random.randint(140, 200), random.randint(140, 200), random.randint(130, 190)))
        draw = ImageDraw.Draw(img)
        draw.rectangle((0, int(h*0.5), w, h), fill=(random.randint(60, 100), random.randint(60, 100), random.randint(60, 100)))
    elif category == "document":
        img = Image.new('RGB', (w, h), color=(random.randint(240, 255), random.randint(240, 255), random.randint(235, 250)))
        draw = ImageDraw.Draw(img)
        for y in range(20, h-20, 15):
            draw.line((20, y, random.randint(100, w-20), y), fill=(random.randint(10, 40), random.randint(10, 40), random.randint(10, 40)), width=2)
    elif category == "wood_leather":
        img = Image.new('RGB', (w, h), color=(random.randint(160, 200), random.randint(100, 140), random.randint(50, 90)))
        draw = ImageDraw.Draw(img)
        for i in range(5, w, 12):
            draw.line((i, 0, i+random.randint(-5, 5), h), fill=(random.randint(110, 140), random.randint(60, 90), random.randint(30, 60)), width=3)
    elif category == "clothes_only":
        img = Image.new('RGB', (w, h), color=(random.randint(20, 100), random.randint(30, 80), random.randint(120, 220)))
        draw = ImageDraw.Draw(img)
        for y in range(0, h, 6):
            draw.line((0, y, w, y), fill=(random.randint(15, 90), random.randint(25, 75), random.randint(110, 200)), width=1)
    else:
        img = Image.new('RGB', (w, h), color=(random.randint(0, 255), random.randint(0, 255), random.randint(0, 255)))
    return img

augmented_positives = list(pos_images)
while len(augmented_positives) < 700:
    t = random.choice(skin_tones)
    st = random.choice(["full_skin", "partial_hand_arm", "full_skin"])
    img = generate_healthy_skin_image(t, st)
    augmented_positives.append(img)

augmented_negatives = list(neg_images)
neg_cats = ["electronics", "beige_wall_curtain_room", "food", "wall_floor_building", "document", "wood_leather", "clothes_only"]
while len(augmented_negatives) < 700:
    cat = random.choice(neg_cats)
    img = generate_non_skin_image(cat)
    augmented_negatives.append(img)

print(f"Final Augmented Positive Dataset Size: {len(augmented_positives)}")
print(f"Final Augmented Negative Dataset Size: {len(augmented_negatives)}")

class SkinValidationDataset(Dataset):
    def __init__(self, pos_list, neg_list, transform=None):
        self.samples = []
        for img in pos_list:
            self.samples.append((img, 1))
        for img in neg_list:
            self.samples.append((img, 0))
        random.shuffle(self.samples)
        self.transform = transform

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        img, label = self.samples[idx]
        if self.transform:
            img = self.transform(img)
        return img, label

train_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.RandomHorizontalFlip(),
    transforms.RandomVerticalFlip(),
    transforms.RandomRotation(20),
    transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

val_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

split_pos = int(len(augmented_positives) * 0.8)
split_neg = int(len(augmented_negatives) * 0.8)

train_dataset = SkinValidationDataset(augmented_positives[:split_pos], augmented_negatives[:split_neg], transform=train_transform)
val_dataset = SkinValidationDataset(augmented_positives[split_pos:], augmented_negatives[split_neg:], transform=val_transform)

train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)
val_loader = DataLoader(val_dataset, batch_size=32, shuffle=False)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Training Device: {device}")

model = models.mobilenet_v3_small(weights=models.MobileNet_V3_Small_Weights.DEFAULT)
in_features = model.classifier[3].in_features
model.classifier[3] = nn.Linear(in_features, 2)
model = model.to(device)

criterion = nn.CrossEntropyLoss()
optimizer = optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)

EPOCHS = 3
print("\n--- STARTING MODEL TRAINING ---", flush=True)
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

    epoch_loss = running_loss / total
    epoch_acc = (correct / total) * 100.0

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

    val_epoch_loss = val_loss / val_total
    val_epoch_acc = (val_correct / val_total) * 100.0

    print(f"Epoch {epoch}/{EPOCHS} | Train Loss: {epoch_loss:.4f}, Train Acc: {epoch_acc:.2f}% | Val Loss: {val_epoch_loss:.4f}, Val Acc: {val_epoch_acc:.2f}%")

model_path = os.path.join(MODEL_DIR, "skin_validation_model.pth")
torch.save(model.state_dict(), model_path)

class_names_path = os.path.join(MODEL_DIR, "class_names.json")
with open(class_names_path, "w") as f:
    json.dump({"0": "INVALID_IMAGE", "1": "VALID_SKIN"}, f, indent=2)

config_path = os.path.join(MODEL_DIR, "config.json")
with open(config_path, "w") as f:
    json.dump({
        "model_architecture": "MobileNetV3_Small",
        "num_classes": 2,
        "class_mapping": {"0": "INVALID_IMAGE", "1": "VALID_SKIN"},
        "input_size": [224, 224]
    }, f, indent=2)

print("\n==================================================")
print("=== DEDICATED MODEL SAVED SUCCESSFULLY ===")
print(f"Model File: {model_path}")
print("==================================================\n")
