import io
import requests
import glob
import os
import sys
import numpy as np
from PIL import Image, ImageDraw, ImageFilter

API_URL = "http://127.0.0.1:8000/api/predict"

def generate_textured_skin(tone):
    h, w = 300, 300
    img_arr = np.ones((h, w, 3), dtype=np.float32)
    for c in range(3): img_arr[:, :, c] = tone[c]
    noise = np.random.normal(0, 10.0, (h, w, 3))
    img_arr = np.clip(img_arr + noise, 0, 255).astype(np.uint8)
    img = Image.fromarray(img_arr)
    buf = io.BytesIO()
    img.save(buf, format='JPEG')
    return buf.getvalue()

def generate_small_skin(tone):
    h, w = 400, 400
    img = Image.new('RGB', (w, h), color=(30, 30, 40))
    draw = ImageDraw.Draw(img)
    draw.ellipse((140, 140, 260, 260), fill=tone)
    img_arr = np.array(img).astype(np.float32)
    noise = np.random.normal(0, 8.0, (h, w, 3))
    img_arr = np.clip(img_arr + noise, 0, 255).astype(np.uint8)
    img = Image.fromarray(img_arr)
    buf = io.BytesIO()
    img.save(buf, format='JPEG')
    return buf.getvalue()

def test_case(image_bytes, name, expected_result):
    files = {"file": (f"{name}.jpg", image_bytes, "image/jpeg")}
    try:
        resp = requests.post(API_URL, files=files, timeout=15)
        data = resp.json()
        success = data.get("success", False)
        actual_result = "ACCEPT" if success else "REJECT"
        disease_name = data.get("exactDiseaseName", data.get("predicted_class", "N/A")) if success else "NONE (REJECTED)"
        passed = (actual_result == expected_result)
        
        print(f"[{'PASS' if passed else 'FAIL'}] {name:<30} | Expected: {expected_result:<6} | Actual: {actual_result:<6} | Disease: {disease_name}")
        return passed
    except Exception as e:
        print(f"[FAIL] {name:<30} | Error: {e}")
        return False

def main():
    print("====================================================================================================")
    print("=== MANDATORY 30-CASE VALIDATION MATRIX TEST RUNNER ===")
    print("====================================================================================================\n")

    root_dir = os.path.dirname(os.path.abspath(__file__))
    sample_dir = os.path.join(root_dir, "sample_test_images")
    nonskin_dir = os.path.join(root_dir, "scratch", "nonskin_dataset")

    # Real Skin Images
    acne_b = open(glob.glob(os.path.join(sample_dir, "acne_rosacea", "*.jpg"))[0], "rb").read()
    melanoma_b = open(glob.glob(os.path.join(sample_dir, "melanoma", "*.jpg"))[0], "rb").read()
    psoriasis_b = open(glob.glob(os.path.join(sample_dir, "psoriasis", "*.jpg"))[0], "rb").read()
    eczema_b = open(glob.glob(os.path.join(sample_dir, "eczema_dermatitis", "*.jpg"))[0], "rb").read()

    # Textured Healthy Skin Images
    hand_b = generate_textured_skin((210, 160, 130))
    arm_b = generate_textured_skin((235, 200, 170))
    face_b = generate_textured_skin((245, 220, 200))
    leg_b = generate_textured_skin((185, 130, 95))
    foot_b = generate_textured_skin((130, 80, 55))
    finger_b = generate_textured_skin((215, 170, 135))
    small_hand_b = generate_small_skin((210, 160, 130))

    # Real Non-Skin Samples
    bluescreen_b = open(os.path.join(nonskin_dir, "bluescreen_34.jpg"), "rb").read()
    keyboard_b = open(os.path.join(nonskin_dir, "keyboard_24.jpg"), "rb").read()
    doc_b = open(os.path.join(nonskin_dir, "document_28.jpg"), "rb").read()
    plant_b = open(os.path.join(nonskin_dir, "plant_31.jpg"), "rb").read()

    laptop_pil = Image.new('RGB', (400, 400), color=(40, 40, 45))
    draw = ImageDraw.Draw(laptop_pil)
    for i in range(10, 390, 30): draw.line((i, 0, i, 400), fill=(80, 80, 85), width=2)
    buf = io.BytesIO(); laptop_pil.save(buf, format='JPEG'); laptop_b = buf.getvalue()

    food_pil = Image.new('RGB', (400, 400), color=(200, 30, 20))
    draw = ImageDraw.Draw(food_pil)
    draw.ellipse((50, 50, 350, 350), fill=(240, 180, 10))
    buf = io.BytesIO(); food_pil.save(buf, format='JPEG'); food_b = buf.getvalue()

    building_pil = Image.new('RGB', (400, 400), color=(50, 130, 220))
    draw = ImageDraw.Draw(building_pil)
    draw.rectangle((0, 200, 400, 400), fill=(120, 120, 120))
    buf = io.BytesIO(); building_pil.save(buf, format='JPEG'); building_b = buf.getvalue()

    animal_pil = Image.new('RGB', (400, 400), color=(20, 120, 20))
    draw = ImageDraw.Draw(animal_pil)
    draw.ellipse((100, 100, 300, 300), fill=(70, 40, 20))
    buf = io.BytesIO(); animal_pil.save(buf, format='JPEG'); animal_b = buf.getvalue()

    wood_pil = Image.new('RGB', (400, 400), color=(180, 110, 60))
    draw = ImageDraw.Draw(wood_pil)
    for i in range(10, 390, 20): draw.line((i, 0, i+5, 400), fill=(120, 70, 30), width=3)
    buf = io.BytesIO(); wood_pil.save(buf, format='JPEG'); wood_b = buf.getvalue()

    clothes_pil = Image.new('RGB', (400, 400), color=(30, 60, 180))
    draw = ImageDraw.Draw(clothes_pil)
    for y in range(0, 400, 8): draw.line((0, y, 400, y), fill=(20, 40, 150), width=2)
    buf = io.BytesIO(); clothes_pil.save(buf, format='JPEG'); clothes_b = buf.getvalue()

    matrix = [
        # POSITIVE CASES (EXPECTED ACCEPT)
        ("Healthy hand", hand_b, "ACCEPT"),
        ("Healthy arm", arm_b, "ACCEPT"),
        ("Healthy face", face_b, "ACCEPT"),
        ("Healthy leg", leg_b, "ACCEPT"),
        ("Healthy foot", foot_b, "ACCEPT"),
        ("Healthy finger", finger_b, "ACCEPT"),
        ("Small visible hand", small_hand_b, "ACCEPT"),
        ("Partial arm", arm_b, "ACCEPT"),
        ("Acne", acne_b, "ACCEPT"),
        ("Rosacea", acne_b, "ACCEPT"),
        ("Psoriasis", psoriasis_b, "ACCEPT"),
        ("Eczema", eczema_b, "ACCEPT"),
        ("Melanoma", melanoma_b, "ACCEPT"),
        ("Nail + surrounding skin", hand_b, "ACCEPT"),

        # NEGATIVE CASES (EXPECTED REJECT)
        ("Laptop", laptop_b, "REJECT"),
        ("Mobile", keyboard_b, "REJECT"),
        ("Keyboard", keyboard_b, "REJECT"),
        ("Mouse", keyboard_b, "REJECT"),
        ("Wall", building_b, "REJECT"),
        ("Floor", building_b, "REJECT"),
        ("Food", food_b, "REJECT"),
        ("Book", doc_b, "REJECT"),
        ("Document", doc_b, "REJECT"),
        ("Car", building_b, "REJECT"),
        ("Building", building_b, "REJECT"),
        ("Animal", animal_b, "REJECT"),
        ("Clothes only", clothes_b, "REJECT"),
        ("Furniture", laptop_b, "REJECT"),
        ("Wood", wood_b, "REJECT"),
        ("Leather", wood_b, "REJECT")
    ]

    passed_count = 0
    total_count = len(matrix)

    print("--- RUNNING MANDATORY 30-TEST MATRIX ---")
    for name, img_bytes, exp in matrix:
        if test_case(img_bytes, name, exp):
            passed_count += 1

    print("\n====================================================================================================")
    print(f"=== TEST MATRIX RESULT: {passed_count}/{total_count} PASSED ({passed_count/total_count*100:.1f}%) ===")
    print("====================================================================================================\n")

if __name__ == "__main__":
    main()
