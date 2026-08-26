import os
import zipfile
import glob
import io
import json
import hashlib
from PIL import Image
import pandas as pd
import numpy as np

DOWNLOADS_DIR = r"C:\Users\yoges\Downloads"
INSPECT_DIR = r"c:\Users\yoges\Downloads\dermavision-auth-dev\scratch\raw_dataset_inspection"
os.makedirs(INSPECT_DIR, exist_ok=True)

archive_11_path = os.path.join(DOWNLOADS_DIR, "archive (11).zip")
archive_10_path = os.path.join(DOWNLOADS_DIR, "archive (10).zip")
skin_seg_path   = os.path.join(DOWNLOADS_DIR, "skin+segmentation.zip")

print("====================================================================================================")
print("=== STEP 1: AUTOMATIC INSPECTION OF RAW DATASET FILES ===")
print("====================================================================================================\n")

def extract_if_needed(zip_path, target_folder_name):
    dest = os.path.join(INSPECT_DIR, target_folder_name)
    if not os.path.exists(dest):
        os.makedirs(dest, exist_ok=True)
        print(f"Extracting {os.path.basename(zip_path)} to {dest}...")
        with zipfile.ZipFile(zip_path, 'r') as zip_ref:
            zip_ref.extractall(dest)
        print(f"Extraction complete for {target_folder_name}.")
    else:
        print(f"Directory {target_folder_name} already extracted.")
    return dest

dir_archive_11 = extract_if_needed(archive_11_path, "archive_11")
dir_archive_10 = extract_if_needed(archive_10_path, "archive_10")
dir_skin_seg   = extract_if_needed(skin_seg_path,   "skin_segmentation")

def inspect_image_folder(folder_path, name):
    print(f"\n--------------------------------------------------------------------------------")
    print(f"=== INSPECTION REPORT FOR DATASET: {name} ===")
    print(f"Path: {folder_path}")
    print(f"--------------------------------------------------------------------------------")

    all_files = []
    for root, dirs, files in os.walk(folder_path):
        for f in files:
            all_files.append(os.path.join(root, f))

    print(f"Total Files Found: {len(all_files)}")

    extensions = {}
    corrupted_count = 0
    valid_images = []
    dimensions = []
    hashes = set()
    duplicates_count = 0

    subfolder_counts = {}

    for p in all_files:
        ext = os.path.splitext(p)[1].lower()
        extensions[ext] = extensions.get(ext, 0) + 1

        rel_parent = os.path.dirname(os.path.relpath(p, folder_path))
        subfolder_counts[rel_parent] = subfolder_counts.get(rel_parent, 0) + 1

        if ext in ['.jpg', '.jpeg', '.png', '.bmp', '.webp']:
            try:
                with Image.open(p) as img:
                    img.verify()
                with Image.open(p) as img:
                    w, h = img.size
                    dimensions.append((w, h))

                with open(p, 'rb') as f:
                    file_hash = hashlib.md5(f.read()).hexdigest()
                    if file_hash in hashes:
                        duplicates_count += 1
                    else:
                        hashes.add(file_hash)
                        valid_images.append(p)
            except Exception:
                corrupted_count += 1

    print("\nFile Types / Extensions Distribution:")
    for ext, count in sorted(extensions.items()):
        print(f"  {ext if ext else '[No Ext]'}: {count} files")

    print("\nFolder Structure & Class Subfolders:")
    for sub, count in sorted(subfolder_counts.items()):
        print(f"  Folder '{sub}': {count} files")

    print(f"\nValid Readable Images: {len(valid_images)}")
    print(f"Corrupted Images:      {corrupted_count}")
    print(f"Duplicate Images:      {duplicates_count}")

    if dimensions:
        widths = [d[0] for d in dimensions]
        heights = [d[1] for d in dimensions]
        print(f"Image Dimensions Summary:")
        print(f"  Min Width: {min(widths)}, Max Width: {max(widths)}, Mean Width: {np.mean(widths):.1f}")
        print(f"  Min Height: {min(heights)}, Max Height: {max(heights)}, Mean Height: {np.mean(heights):.1f}")

    return valid_images

images_archive_11 = inspect_image_folder(dir_archive_11, "archive 11 (NON-SKIN OBJECT DATASET)")
images_archive_10 = inspect_image_folder(dir_archive_10, "archive 10 (SKIN TONE DATASET)")

def inspect_uci_segmentation(folder_path):
    print(f"\n--------------------------------------------------------------------------------")
    print(f"=== INSPECTION REPORT FOR DATASET C: skin+segmentation (UCI DATASET) ===")
    print(f"Path: {folder_path}")
    print(f"--------------------------------------------------------------------------------")

    seg_files = []
    for root, dirs, files in os.walk(folder_path):
        for f in files:
            seg_files.append(os.path.join(root, f))

    print("Found files:")
    for f in seg_files:
        print(f"  {os.path.basename(f)} (Size: {os.path.getsize(f)} bytes)")

    txt_files = [f for f in seg_files if f.endswith(('.txt', '.csv', '.dat', '.data'))]
    if txt_files:
        data_file = txt_files[0]
        print(f"\nParsing UCI data file: {os.path.basename(data_file)}...")
        try:
            df = pd.read_csv(data_file, sep=r'\s+|\t|,', engine='python', header=None)
            print(f"Data Shape: {df.shape[0]} rows × {df.shape[1]} columns")
            print("\nFirst 5 Rows:")
            print(df.head())

            if df.shape[1] == 4:
                df.columns = ['B', 'G', 'R', 'Class']
                print("\nColumn Summary:")
                print("  Columns: [B, G, R, Class]")
                print("  Class Distribution:")
                class_counts = df['Class'].value_counts().to_dict()
                for c_k, c_v in class_counts.items():
                    label_name = "Skin (1)" if c_k == 1 else ("Non-Skin (2)" if c_k == 2 else f"Class {c_k}")
                    print(f"    {label_name}: {c_v} rows ({c_v/len(df)*100:.2f}%)")
                print(f"  RGB Ranges:")
                print(f"    R Range: {df['R'].min()} - {df['R'].max()}")
                print(f"    G Range: {df['G'].min()} - {df['G'].max()}")
                print(f"    B Range: {df['B'].min()} - {df['B'].max()}")
        except Exception as e:
            print(f"Error parsing UCI data file: {e}")

inspect_uci_segmentation(dir_skin_seg)

print("\n================================================================================")
print("=== RAW DATASET INSPECTION COMPLETED CLEANLY ===")
print("================================================================================\n")
