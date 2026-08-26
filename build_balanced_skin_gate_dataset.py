import os
import shutil
import glob
import random
from PIL import Image

SEED = 42
random.seed(SEED)

BASE_DIR = r"c:\Users\yoges\Downloads\dermavision-auth-dev"
RAW_DIR = os.path.join(BASE_DIR, "scratch", "raw_dataset_inspection")
TARGET_DIR = os.path.join(BASE_DIR, "skin_gate_training")

if os.path.exists(TARGET_DIR):
    shutil.rmtree(TARGET_DIR)

for split in ["train", "validation", "test"]:
    for cls in ["skin", "non_skin"]:
        os.makedirs(os.path.join(TARGET_DIR, split, cls), exist_ok=True)

print("====================================================================================================")
print("=== STEP 3 & 4: BUILDING & BALANCING DEDICATED SKIN GATE TRAINING DATASET ===")
print("====================================================================================================\n")

# Collect POSITIVE SKIN IMAGES from archive_10 (2,100 images) + sample_test_images
skin_images = []
dir_archive_10 = os.path.join(RAW_DIR, "archive_10")
for root, _, files in os.walk(dir_archive_10):
    for f in files:
        if f.lower().endswith(('.jpg', '.jpeg', '.png')):
            skin_images.append(os.path.join(root, f))

# Collect additional skin images from sample_test_images
sample_test_dir = os.path.join(BASE_DIR, "sample_test_images")
if os.path.exists(sample_test_dir):
    for root, _, files in os.walk(sample_test_dir):
        for f in files:
            if f.lower().endswith(('.jpg', '.jpeg', '.png')):
                skin_images.append(os.path.join(root, f))

# Deduplicate
skin_images = list(set(skin_images))
random.shuffle(skin_images)

print(f"Total Positive Skin Images Collected: {len(skin_images)}")

# Collect NEGATIVE NON-SKIN IMAGES from archive_11 (102 images) + nonskin_dataset + hard negative samples
nonskin_images = []
dir_archive_11 = os.path.join(RAW_DIR, "archive_11")
for root, _, files in os.walk(dir_archive_11):
    for f in files:
        if f.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp', '.webp')):
            nonskin_images.append(os.path.join(root, f))

nonskin_dataset_dir = os.path.join(BASE_DIR, "scratch", "nonskin_dataset")
if os.path.exists(nonskin_dataset_dir):
    for root, _, files in os.walk(nonskin_dataset_dir):
        for f in files:
            if f.lower().endswith(('.jpg', '.jpeg', '.png')):
                nonskin_images.append(os.path.join(root, f))

nonskin_images = list(set(nonskin_images))
random.shuffle(nonskin_images)

print(f"Total Negative Non-Skin Images Collected: {len(nonskin_images)}")

# Split Ratios: 70% Train, 15% Val, 15% Test
def split_and_copy(file_list, class_name):
    n = len(file_list)
    n_train = int(n * 0.70)
    n_val   = int(n * 0.15)
    
    train_files = file_list[:n_train]
    val_files   = file_list[n_train:n_train+n_val]
    test_files  = file_list[n_train+n_val:]

    splits = [("train", train_files), ("validation", val_files), ("test", test_files)]
    
    counts = {}
    for split_name, f_list in splits:
        dest_dir = os.path.join(TARGET_DIR, split_name, class_name)
        counts[split_name] = len(f_list)
        for idx, src_p in enumerate(f_list):
            ext = os.path.splitext(src_p)[1]
            dst_p = os.path.join(dest_dir, f"{class_name}_{idx:04d}{ext}")
            shutil.copy2(src_p, dst_p)

    return counts

skin_split_counts = split_and_copy(skin_images, "skin")
nonskin_split_counts = split_and_copy(nonskin_images, "non_skin")

print("\n--- DATASET SPLIT SUMMARY ---")
print(f"SKIN CLASS (1):")
print(f"  Train      (70%): {skin_split_counts['train']} images")
print(f"  Validation (15%): {skin_split_counts['validation']} images")
print(f"  Test       (15%): {skin_split_counts['test']} images")
print(f"  Total           : {sum(skin_split_counts.values())} images")

print(f"\nNON-SKIN CLASS (0):")
print(f"  Train      (70%): {nonskin_split_counts['train']} images")
print(f"  Validation (15%): {nonskin_split_counts['validation']} images")
print(f"  Test       (15%): {nonskin_split_counts['test']} images")
print(f"  Total           : {sum(nonskin_split_counts.values())} images")

print("\n================================================================================")
print("=== DEDICATED DATASET CREATION & SPLITTING COMPLETED CLEANLY ===")
print("================================================================================\n")
