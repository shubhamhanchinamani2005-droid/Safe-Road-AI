import cv2
import numpy as np
import base64
import json
import io
from PIL import Image
import sys
import os

# Add ai-engine to path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "ai-engine")))
import road_detector

def to_base64(img_bgr):
    _, buf = cv2.imencode('.jpg', img_bgr)
    return "data:image/jpeg;base64," + base64.b64encode(buf).decode('utf-8')

def test_suite():
    print("==========================================")
    print("RUNNING AI ROAD DAMAGE VALIDATION TESTS")
    print("==========================================")
    h, w = 400, 400

    # 1. Pothole Image (Asphalt with sunken dark cavity)
    asphalt = np.random.normal(85, 12, (h, w)).clip(45, 135).astype(np.uint8)
    pothole_bgr = cv2.cvtColor(asphalt, cv2.COLOR_GRAY2BGR)
    cv2.ellipse(pothole_bgr, (200, 200), (55, 38), 20, 0, 360, (20, 20, 20), -1)
    cv2.circle(pothole_bgr, (195, 195), 20, (10, 10, 10), -1)
    b64_pothole = to_base64(pothole_bgr)
    res_pothole = road_detector.validate_and_classify_road_damage(b64_pothole)
    print("\n[TEST 1] Pothole Road Photo:")
    print(f"  Result: is_road_damage={res_pothole['is_road_damage']}, type={res_pothole['damage_type']}, severity={res_pothole['severity']}, conf={res_pothole['confidence']}")
    assert res_pothole['is_road_damage'] == True, "Pothole should be verified as road damage"
    assert res_pothole['damage_type'] == "Pothole", "Should detect Pothole"
    print("  PASSED: Pothole photo accepted.")

    # 2. Cracked Road Image (Asphalt with irregular fissure network)
    cracks_bgr = cv2.cvtColor(asphalt.copy(), cv2.COLOR_GRAY2BGR)
    pts1 = np.array([[80, 50], [120, 110], [110, 190], [170, 260], [210, 320], [280, 370]], np.int32)
    cv2.polylines(cracks_bgr, [pts1], False, (10, 10, 10), 3)
    pts2 = np.array([[170, 260], [230, 240], [280, 270], [330, 250], [370, 280]], np.int32)
    cv2.polylines(cracks_bgr, [pts2], False, (10, 10, 10), 2)
    b64_cracks = to_base64(cracks_bgr)
    res_cracks = road_detector.validate_and_classify_road_damage(b64_cracks)
    print("\n[TEST 2] Cracked Road Photo:")
    print(f"  Result: is_road_damage={res_cracks['is_road_damage']}, type={res_cracks['damage_type']}, severity={res_cracks['severity']}, conf={res_cracks['confidence']}")
    assert res_cracks['is_road_damage'] == True, "Cracked road should be verified as road damage"
    print("  PASSED: Cracked road photo accepted.")

    # 3. Clean Undamaged Road (Smooth asphalt with no defects)
    clean_asphalt = np.full((h, w), 90, dtype=np.uint8)
    clean_asphalt_bgr = cv2.cvtColor(clean_asphalt, cv2.COLOR_GRAY2BGR)
    b64_clean = to_base64(clean_asphalt_bgr)
    res_clean = road_detector.validate_and_classify_road_damage(b64_clean)
    print("\n[TEST 3] Clean Undamaged Road Photo:")
    print(f"  Result: is_road_damage={res_clean['is_road_damage']}")
    assert res_clean['is_road_damage'] == False, "Clean road without damage should be rejected"
    print("  PASSED: Clean road photo rejected with explanation.")

    # 4. Non-Road Photo (Indoor/Bright Colorful / Living Room)
    indoor_bgr = np.zeros((h, w, 3), dtype=np.uint8)
    indoor_bgr[:, :] = (40, 120, 230) # Bright orange/gold
    b64_indoor = to_base64(indoor_bgr)
    res_indoor = road_detector.validate_and_classify_road_damage(b64_indoor)
    print("\n[TEST 4] Non-Road Indoor/Object Photo:")
    print(f"  Result: is_road_damage={res_indoor['is_road_damage']}")
    assert res_indoor['is_road_damage'] == False, "Non-road photo should be rejected"
    print("  PASSED: Non-road photo rejected.")

    # 5. Non-Road Photo (Green Nature / Foliage)
    green_bgr = np.zeros((h, w, 3), dtype=np.uint8)
    green_bgr[:, :] = (30, 180, 50) # Bright green foliage
    b64_green = to_base64(green_bgr)
    res_green = road_detector.validate_and_classify_road_damage(b64_green)
    print("\n[TEST 5] Non-Road Foliage Photo:")
    print(f"  Result: is_road_damage={res_green['is_road_damage']}")
    assert res_green['is_road_damage'] == False, "Foliage without road should be rejected"
    print("  PASSED: Foliage photo rejected.")

    print("\n==========================================")
    print("ALL 5 AI VALIDATION TESTS PASSED SUCCESSFULLY!")
    print("==========================================")

if __name__ == "__main__":
    test_suite()
