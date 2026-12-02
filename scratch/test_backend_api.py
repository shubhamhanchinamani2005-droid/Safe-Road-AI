import urllib.request
import json
import base64
import numpy as np
import cv2

# Create test images
h, w = 300, 300
asphalt = np.random.normal(85, 12, (h, w)).clip(45, 135).astype(np.uint8)
pothole_bgr = cv2.cvtColor(asphalt, cv2.COLOR_GRAY2BGR)
cv2.ellipse(pothole_bgr, (150, 150), (45, 30), 20, 0, 360, (20, 20, 20), -1)
_, buf = cv2.imencode('.jpg', pothole_bgr)
b64_pothole = "data:image/jpeg;base64," + base64.b64encode(buf).decode('utf-8')

# Non-road
indoor_bgr = np.zeros((h, w, 3), dtype=np.uint8)
indoor_bgr[:, :] = (30, 200, 240)
_, buf2 = cv2.imencode('.jpg', indoor_bgr)
b64_indoor = "data:image/jpeg;base64," + base64.b64encode(buf2).decode('utf-8')

def test_endpoints():
    print("Testing AI Engine FastAPI endpoints at http://127.0.0.1:8000...")
    
    # 1. Test /validate-road-damage with pothole
    req = urllib.request.Request(
        'http://127.0.0.1:8000/validate-road-damage',
        data=json.dumps({"image": b64_pothole}).encode('utf-8'),
        headers={'Content-Type': 'application/json'}
    )
    with urllib.request.urlopen(req) as resp:
        data = json.loads(resp.read().decode('utf-8'))
        print("Pothole validation response:", data['is_road_damage'], data['damage_type'], data['severity'])
        assert data['is_road_damage'] == True

    # 2. Test /validate-road-damage with non-road
    req_nr = urllib.request.Request(
        'http://127.0.0.1:8000/validate-road-damage',
        data=json.dumps({"image": b64_indoor}).encode('utf-8'),
        headers={'Content-Type': 'application/json'}
    )
    with urllib.request.urlopen(req_nr) as resp:
        data_nr = json.loads(resp.read().decode('utf-8'))
        print("Non-road validation response: is_road_damage =", data_nr['is_road_damage'])
        assert data_nr['is_road_damage'] == False

    print("AI Engine HTTP endpoints verified successfully!")

if __name__ == "__main__":
    test_endpoints()
