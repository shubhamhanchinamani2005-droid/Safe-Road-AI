"""
Comprehensive validation test suite for road damage detection.
"""
import cv2
import numpy as np
import base64
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'ai-engine'))
import road_detector

def b64(img):
    _, buf = cv2.imencode('.jpg', img)
    return base64.b64encode(buf).decode('utf-8')

# 1. Pothole Road Photo
asphalt = np.random.normal(85, 10, (480, 640)).clip(40, 130).astype(np.uint8)
pothole = cv2.cvtColor(asphalt, cv2.COLOR_GRAY2BGR)
cv2.ellipse(pothole, (320, 240), (90, 60), 20, 0, 360, (20, 20, 20), -1)
cv2.ellipse(pothole, (320, 240), (95, 65), 20, 0, 360, (50, 50, 50), 3)

# 2. Cracked Road Photo
cracked = cv2.cvtColor(asphalt.copy(), cv2.COLOR_GRAY2BGR)
pts = [(100, 200), (160, 220), (220, 210), (300, 270), (380, 260), (450, 320), (520, 310), (600, 380)]
for i in range(len(pts)-1):
    cv2.line(cracked, pts[i], pts[i+1], (15, 15, 15), 3)
    cv2.line(cracked, (pts[i][0]+10, pts[i][1]+40), (pts[i+1][0]+10, pts[i+1][1]+40), (15, 15, 15), 2)
    cv2.line(cracked, (pts[i][0]-20, pts[i][1]+80), (pts[i+1][0]-20, pts[i+1][1]+80), (15, 15, 15), 2)

# 3. Clean Undamaged Road Photo (no potholes, no cracks)
clean_road = cv2.cvtColor(asphalt.copy(), cv2.COLOR_GRAY2BGR)

# 4. Indoor Room / Desk (wooden table, colorful objects)
indoor = np.full((480, 640, 3), (40, 80, 160), dtype=np.uint8) # wood brown/warm
cv2.rectangle(indoor, (50, 50), (250, 350), (200, 200, 200), -1) # white paper/laptop
cv2.rectangle(indoor, (300, 100), (450, 280), (30, 180, 240), -1) # yellow notebook

# 5. Living Room / Couch / Floor (grey floor with colorful items)
living_room = np.full((480, 640, 3), (120, 120, 120), dtype=np.uint8) # grey floor
cv2.rectangle(living_room, (50, 50), (590, 200), (180, 60, 40), -1) # blue/red sofa
cv2.circle(living_room, (320, 340), 80, (40, 200, 50), -1) # green cushion

# 6. Foliage / Nature photo
foliage = np.full((480, 640, 3), (35, 130, 45), dtype=np.uint8)

tests = [
    ("Real Pothole Road", pothole, True),
    ("Real Cracked Road", cracked, True),
    ("Clean Undamaged Road", clean_road, False),
    ("Indoor Desk / Objects", indoor, False),
    ("Living Room / Furniture", living_room, False),
    ("Foliage / Trees", foliage, False)
]

all_passed = True
print("="*60)
print("STRICT ROAD DAMAGE VALIDATION TEST SUITE")
print("="*60)
for name, img, expected in tests:
    res = road_detector.validate_and_classify_road_damage(b64(img))
    is_valid = res["is_road_damage"]
    status = "PASSED" if is_valid == expected else "FAILED"
    if status == "FAILED":
        all_passed = False
    print(f"[{status}] {name}")
    print(f"   Expected: {expected} | Got: {is_valid}")
    if not is_valid:
        print(f"   Reason: {res['rejection_reason'][:80]}...")
    else:
        print(f"   Type: {res['damage_type']} | Severity: {res['severity']} | Conf: {res['confidence']}")
    print()

print("="*60)
if all_passed:
    print("ALL TESTS PASSED SUCCESSFULLY!")
else:
    print("SOME TESTS FAILED!")
print("="*60)
