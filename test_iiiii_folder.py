import os
import sys
import requests
import json
from PIL import Image

FOLDER_DIR = r"C:\Users\yoges\Downloads\iiiii"
API_URL = "http://127.0.0.1:8000/api/predict"

print("====================================================================================================")
print(f"=== TESTING ALL {len(os.listdir(FOLDER_DIR))} IMAGES IN FOLDER 'iiiii' AGAINST TRAINED AI MODELS ===")
print("====================================================================================================\n")

files = [f for f in os.listdir(FOLDER_DIR) if f.lower().endswith(('.jpg', '.jpeg', '.png', '.webp', '.avif'))]
results = []

for idx, fname in enumerate(files, 1):
    fpath = os.path.join(FOLDER_DIR, fname)
    print(f"--------------------------------------------------------------------------------")
    print(f"[{idx:02d}/{len(files)}] TESTING: '{fname}'")
    
    try:
        with Image.open(fpath) as img:
            w, h = img.size
            fmt = img.format
        print(f"File Dimensions: {w}x{h} px | Format: {fmt}")
    except Exception as e:
        print(f"Image read notice: {e}")

    try:
        with open(fpath, "rb") as f:
            files_payload = {"file": (fname, f, "image/jpeg")}
            response = requests.post(API_URL, files=files_payload, timeout=15)

        res_data = response.json()

        # Model 1: Skin Gate Output
        is_skin = res_data.get("is_skin", False)
        gate_status = res_data.get("status", "UNKNOWN")
        is_invalid_image = res_data.get("is_invalid_image", False)
        quality_metrics = res_data.get("quality", {}).get("metrics", {})

        print("\n  [MODEL 1: PYTORCH NEURAL SKIN GATE]")
        print(f"    Skin Validation Status : {gate_status}")
        print(f"    Is Human Skin Verified : {is_skin}")
        if quality_metrics:
            print(f"    Neural Non-Skin Score  : {quality_metrics.get('neural_nonskin_prob', 0):.1f}%")
            print(f"    Neural Skin Score      : {quality_metrics.get('neural_skin_prob', 0):.1f}%")
            print(f"    Color Skin Ratio       : {quality_metrics.get('skin_ratio', 0):.1f}%")
            print(f"    Max Patch Ratio        : {quality_metrics.get('max_patch_ratio', 0):.1f}%")

        # Model 2 & 3: 153-Class Disease Model Output
        success = res_data.get("success", False)
        prediction = res_data.get("prediction", {})
        disease_name = res_data.get("exactDiseaseName", prediction.get("exactDiseaseName", prediction.get("display_title", "N/A")))
        confidence = prediction.get("confidence_pct", prediction.get("confidence", 0))
        is_normal = prediction.get("is_normal", False)
        risk_level = prediction.get("risk_level", "N/A")

        print("\n  [MODEL 2 & 3: 153-CLASS DERMATOLOGY AI MODEL]")
        if success:
            print(f"    153 Model Executed     : YES")
            print(f"    Classified Disease Name: {disease_name}")
            print(f"    Confidence             : {confidence:.1f}%" if isinstance(confidence, (int, float)) else f"    Confidence             : {confidence}")
            print(f"    Is Normal / Healthy    : {is_normal}")
            print(f"    Risk Level             : {risk_level}")
        else:
            print(f"    153 Model Executed     : NO (Blocked by Validation Gate)")
            print(f"    Rejection Reason       : {res_data.get('message', 'Image Not Suitable for Skin Analysis')}")
            print(f"    Detail                 : {res_data.get('detail', 'N/A')}")

        short_name = fname if len(fname) < 32 else fname[:28] + "..."
        results.append({
            "idx": idx,
            "filename": short_name,
            "full_name": fname,
            "dimensions": f"{w}x{h}",
            "gate_status": gate_status,
            "is_skin": is_skin,
            "neural_nonskin_prob": quality_metrics.get('neural_nonskin_prob', 0),
            "neural_skin_prob": quality_metrics.get('neural_skin_prob', 0),
            "disease_name": disease_name if success else "NONE (REJECTED)",
            "confidence": f"{confidence:.1f}%" if success and isinstance(confidence, (int, float)) else ("N/A" if not success else str(confidence)),
            "executed": success
        })

    except Exception as err:
        print(f"❌ Error testing '{fname}': {err}")

print("\n====================================================================================================")
print(f"=== SUMMARY PREDICTION REPORT FOR ALL {len(results)} IMAGES IN FOLDER 'iiiii' ===")
print("====================================================================================================")
print(f"{'#':<3} | {'Filename':<32} | {'Gate Status':<14} | {'153 Executed':<12} | {'Classified Disease / Result':<30} | {'Confidence':<8}")
print("-" * 105)
for r in results:
    exec_str = "YES" if r["executed"] else "NO (BLOCKED)"
    print(f"{r['idx']:<3:02d} | {r['filename']:<32} | {r['gate_status']:<14} | {exec_str:<12} | {r['disease_name']:<30} | {r['confidence']:<8}")
print("====================================================================================================\n")
