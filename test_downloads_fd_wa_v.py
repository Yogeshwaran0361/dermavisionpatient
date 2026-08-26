import os
import sys
import requests
import json
from PIL import Image

DOWNLOADS_DIR = r"C:\Users\yoges\Downloads"
API_URL = "http://127.0.0.1:8000/api/predict"

target_files = ["fd.jpg", "wa.jpeg", "v.jpeg"]

print("====================================================================================================")
print("=== LIVE INTEGRATED AI MODELS TEST REPORT FOR DOWNLOADS IMAGES: fd.jpg, wa.jpeg, v.jpeg ===")
print("====================================================================================================\n")

test_results = []

for fname in target_files:
    fpath = os.path.join(DOWNLOADS_DIR, fname)
    print(f"--------------------------------------------------------------------------------")
    print(f"TESTING FILE: '{fname}'")
    print(f"Full Path  : {fpath}")
    
    if not os.path.exists(fpath):
        print(f"❌ ERROR: File '{fname}' does not exist in Downloads directory.")
        continue

    try:
        with Image.open(fpath) as img:
            w, h = img.size
            format_name = img.format
            mode = img.mode
        print(f"Image Properties: {w}x{h} px | Format: {format_name} | Color Mode: {mode}")
    except Exception as e:
        print(f"Warning reading image properties: {e}")

    try:
        with open(fpath, "rb") as f:
            files_payload = {"file": (fname, f, "image/jpeg")}
            response = requests.post(API_URL, files=files_payload, timeout=15)

        res_data = response.json()
        print(f"API Response HTTP Status Code: {response.status_code}")

        # Model 1: Neural Skin Gate Result
        is_skin = res_data.get("is_skin", False)
        gate_status = res_data.get("status", "UNKNOWN")
        is_invalid_image = res_data.get("is_invalid_image", False)
        quality_metrics = res_data.get("quality", {}).get("metrics", {})

        print("\n[MODEL 1: PYTORCH NEURAL SKIN VALIDATION GATE]")
        print(f"  Skin Validation Status : {gate_status}")
        print(f"  Is Skin Detected       : {is_skin}")
        print(f"  Is Invalid Image       : {is_invalid_image}")
        if quality_metrics:
            print(f"  Neural Non-Skin Prob   : {quality_metrics.get('neural_nonskin_prob', 0):.1f}%")
            print(f"  Neural Skin Prob       : {quality_metrics.get('neural_skin_prob', 0):.1f}%")
            print(f"  Color Skin Ratio       : {quality_metrics.get('skin_ratio', 0):.1f}%")
            print(f"  Max Patch Ratio        : {quality_metrics.get('max_patch_ratio', 0):.1f}%")

        # Model 2 & 3: 153-Class Dermatology Disease Model & Acne Safeguard
        success = res_data.get("success", False)
        prediction = res_data.get("prediction", {})
        disease_name = res_data.get("exactDiseaseName", prediction.get("exactDiseaseName", prediction.get("display_title", "N/A")))
        confidence = prediction.get("confidence_pct", prediction.get("confidence", 0))
        is_normal = prediction.get("is_normal", False)
        risk_level = prediction.get("risk_level", "N/A")
        risk_color = prediction.get("risk_color", "N/A")

        print("\n[MODEL 2 & 3: 153-CLASS DERMATOLOGY AI & SAFEGUARD]")
        print(f"  153-Class Execution    : {'YES (Executed)' if success else 'NO (Blocked by Gate)'}")
        if success:
            print(f"  Classified Disease Name: {disease_name}")
            print(f"  Confidence             : {confidence:.1f}%" if isinstance(confidence, (int, float)) else f"  Confidence             : {confidence}")
            print(f"  Is Normal / Healthy    : {is_normal}")
            print(f"  Risk Assessment        : {risk_level} (Color: {risk_color})")
            print(f"  Recommended Action     : {prediction.get('action', 'N/A')}")
        else:
            print(f"  Rejection Reason       : {res_data.get('message', 'Image Not Suitable for Skin Analysis')}")
            print(f"  Detail                 : {res_data.get('detail', 'N/A')}")

        test_results.append({
            "filename": fname,
            "gate_status": gate_status,
            "is_skin": is_skin,
            "disease_name": disease_name if success else "NONE (REJECTED)",
            "confidence": f"{confidence:.1f}%" if success and isinstance(confidence, (int, float)) else ("N/A" if not success else str(confidence)),
            "model_153_executed": success
        })

    except Exception as err:
        print(f"❌ Error making prediction request for '{fname}': {err}")

print("\n====================================================================================================")
print("=== SUMMARY REPORT FOR TESTED IMAGES ===")
print("====================================================================================================")
for r in test_results:
    exec_str = "YES -> Classified" if r["model_153_executed"] else "NO -> Rejected"
    print(f"File: {r['filename']:<10} | Gate: {r['gate_status']:<14} | 153 Model: {exec_str:<16} | Result: {r['disease_name']} ({r['confidence']})")
print("====================================================================================================\n")
