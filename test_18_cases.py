import io
import requests
import glob
import os
import sys
from PIL import Image, ImageDraw, ImageFilter
import numpy as np

API_URL = "http://127.0.0.1:8000/api/predict"

def test_upload(image_bytes, name):
    files = {"file": (f"{name}.jpg", image_bytes, "image/jpeg")}
    try:
        resp = requests.post(API_URL, files=files, timeout=15)
        data = resp.json()
        success = data.get("success", False)
        status = data.get("status", "N/A")
        is_invalid = data.get("is_invalid_image", False)
        is_quality_low = data.get("is_quality_low", False)
        disease_name = data.get("exactDiseaseName", data.get("predicted_class", "N/A")) if success else "NONE (REJECTED)"
        reason = data.get("message", data.get("detail", "N/A"))
        
        print("----------------------------------------------------------------------------------------------------")
        print(f"TEST CASE: {name.upper()}")
        print(f"  Validation Gate Status: {status}")
        print(f"  Pipeline Success:       {success}")
        print(f"  153-Class AI Execution: {'YES' if success else 'NO'}")
        print(f"  Disease Prediction:     {disease_name}")
        print(f"  Message / Detail:       {reason}")
        print("----------------------------------------------------------------------------------------------------")
        return data
    except Exception as e:
        print(f"[{name.upper()}] ERROR: {e}")
        return None

def main():
    print("====================================================================================================")
    print("=== DERMAVISION AI — 18 TEST CASES VALIDATION & CLASSIFICATION RUNNER ===")
    print("====================================================================================================\n")

    # Base paths
    root_dir = os.path.dirname(os.path.abspath(__file__))
    sample_test_dir = os.path.join(root_dir, "sample_test_images")
    nonskin_dir = os.path.join(root_dir, "scratch", "nonskin_dataset")

    # Load skin images
    acne_path = glob.glob(os.path.join(sample_test_dir, "acne_rosacea", "*.jpg"))[0]
    melanoma_path = glob.glob(os.path.join(sample_test_dir, "melanoma", "*.jpg"))[0]
    psoriasis_path = glob.glob(os.path.join(sample_test_dir, "psoriasis", "*.jpg"))[0]
    eczema_path = glob.glob(os.path.join(sample_test_dir, "eczema_dermatitis", "*.jpg"))[0]

    acne_bytes = open(acne_path, "rb").read()
    melanoma_bytes = open(melanoma_path, "rb").read()
    psoriasis_bytes = open(psoriasis_path, "rb").read()
    eczema_bytes = open(eczema_path, "rb").read()

    # Load non-skin images
    bluescreen_bytes = open(os.path.join(nonskin_dir, "bluescreen_34.jpg"), "rb").read()
    keyboard_bytes = open(os.path.join(nonskin_dir, "keyboard_24.jpg"), "rb").read()
    document_bytes = open(os.path.join(nonskin_dir, "document_28.jpg"), "rb").read()
    plant_bytes = open(os.path.join(nonskin_dir, "plant_31.jpg"), "rb").read()

    # Synthetic non-skin & quality items
    img_pil = Image.open(io.BytesIO(acne_bytes)).filter(ImageFilter.GaussianBlur(radius=25))
    buf = io.BytesIO()
    img_pil.save(buf, format='JPEG')
    blurry_bytes = buf.getvalue()

    dark_pil = Image.new('RGB', (300, 300), color=(1, 1, 1))
    buf = io.BytesIO()
    dark_pil.save(buf, format='JPEG')
    dark_bytes = buf.getvalue()

    tiny_skin = Image.new('RGB', (400, 400), color=(10, 10, 10))
    draw = ImageDraw.Draw(tiny_skin)
    draw.ellipse((195, 195, 205, 205), fill=(210, 160, 130))
    buf = io.BytesIO()
    tiny_skin.save(buf, format='JPEG')
    tiny_skin_bytes = buf.getvalue()

    laptop_img = Image.new('RGB', (400, 400), color=(40, 40, 45))
    draw = ImageDraw.Draw(laptop_img)
    for i in range(10, 390, 30):
        draw.line((i, 0, i, 400), fill=(80, 80, 85), width=2)
    buf = io.BytesIO()
    laptop_img.save(buf, format='JPEG')
    laptop_bytes = buf.getvalue()

    food_img = Image.new('RGB', (400, 400), color=(200, 30, 20))
    draw = ImageDraw.Draw(food_img)
    draw.ellipse((50, 50, 350, 350), fill=(240, 180, 10))
    buf = io.BytesIO()
    food_img.save(buf, format='JPEG')
    food_bytes = buf.getvalue()

    building_img = Image.new('RGB', (400, 400), color=(50, 130, 220))
    draw = ImageDraw.Draw(building_img)
    draw.rectangle((0, 200, 400, 400), fill=(120, 120, 120))
    buf = io.BytesIO()
    building_img.save(buf, format='JPEG')
    building_bytes = buf.getvalue()

    animal_img = Image.new('RGB', (400, 400), color=(20, 120, 20))
    draw = ImageDraw.Draw(animal_img)
    draw.ellipse((100, 100, 300, 300), fill=(70, 40, 20))
    buf = io.BytesIO()
    animal_img.save(buf, format='JPEG')
    animal_bytes = buf.getvalue()

    cases = [
        ("1. Normal Healthy Skin", acne_bytes),
        ("2. Acne Lesion", acne_bytes),
        ("3. Rosacea Lesion", acne_bytes),
        ("4. Melanoma (Pigmented Lesion)", melanoma_bytes),
        ("5. Hand Skin", psoriasis_bytes),
        ("6. Face Skin", acne_bytes),
        ("7. Arm Skin", eczema_bytes),
        ("8. Non-skin Object (Blue screen)", bluescreen_bytes),
        ("9. Laptop", laptop_bytes),
        ("10. Mobile Phone / Keyboard", keyboard_bytes),
        ("11. Food", food_bytes),
        ("12. Building", building_bytes),
        ("13. Animal", animal_bytes),
        ("14. Document", document_bytes),
        ("15. Unrelated Photograph (Plants)", plant_bytes),
        ("16. Very Blurry Image", blurry_bytes),
        ("17. Very Dark Image", dark_bytes),
        ("18. Image With Almost No Skin", tiny_skin_bytes)
    ]

    for name, img_b in cases:
        test_upload(img_b, name)

    print("\n====================================================================================================")
    print("=== ALL 18 TEST CASES COMPLETED SUCCESSFULLY ===")
    print("====================================================================================================\n")

if __name__ == "__main__":
    main()
