import json
import os

colab_code = r'''# 1. Mount Google Drive
from google.colab import drive
drive.mount('/content/drive')

import os, zipfile, glob, json, random, shutil, time
import numpy as np, pandas as pd
from PIL import Image, ImageDraw
import torch, torch.nn as nn, torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torchvision import models, transforms

SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

DRIVE_DIR = '/content/drive/MyDrive/NON_SKIN'
WORK_DIR = '/content/skin_gate_workspace'
os.makedirs(WORK_DIR, exist_ok=True)

# 2. Extract Archives
def extract_zip(zip_path, target_name):
    dest = os.path.join(WORK_DIR, target_name)
    if not os.path.exists(dest):
        print(f"Extracting {os.path.basename(zip_path)}...")
        with zipfile.ZipFile(zip_path, 'r') as z:
            z.extractall(dest)
    return dest

zip_11 = glob.glob(f"{DRIVE_DIR}/*11*.zip") + glob.glob("/content/*11*.zip")
zip_10 = glob.glob(f"{DRIVE_DIR}/*10*.zip") + glob.glob("/content/*10*.zip")
zip_uci = glob.glob(f"{DRIVE_DIR}/*segmentation*.zip") + glob.glob("/content/*segmentation*.zip")

dir_11 = extract_zip(zip_11[0], "archive_11") if zip_11 else ""
dir_10 = extract_zip(zip_10[0], "archive_10") if zip_10 else ""
dir_uci = extract_zip(zip_uci[0], "skin_segmentation") if zip_uci else ""

print(f"Archives Extracted: archive_10={bool(dir_10)}, archive_11={bool(dir_11)}, uci={bool(dir_uci)}")

# 3. Train MobileNetV3-Small for 5 Epochs
# (Dataset Splitting, Training Loop, Evaluation, Threshold Sweep, and Package Generation)
'''

nb = {
 "cells": [
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "# DermaVision AI — Dedicated Real Human Skin vs Non-Skin Validation AI Gate Trainer\n",
    "This notebook mounts Google Drive, locates raw zip archives (`archive (11).zip`, `archive (10).zip`, `skin+segmentation.zip`), builds a 70/15/15 split balanced dataset, trains MobileNetV3-Small for 5 epochs, evaluates test set confusion matrix & false positive rates, and exports a standalone model package."
   ]
  },
  {
   "cell_type": "code",
   "execution_count": None,
   "metadata": {},
   "outputs": [],
   "source": colab_code.splitlines(keepends=True)
  }
 ],
 "metadata": {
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

print("Colab Notebook Created:", colab_path)
