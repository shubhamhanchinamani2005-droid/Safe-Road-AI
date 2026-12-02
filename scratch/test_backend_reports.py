import urllib.request
import urllib.error
import json
import base64
import numpy as np
import cv2

# Create pothole image
h, w = 300, 300
asphalt = np.random.normal(85, 12, (h, w)).clip(45, 135).astype(np.uint8)
pothole_bgr = cv2.cvtColor(asphalt, cv2.COLOR_GRAY2BGR)
cv2.ellipse(pothole_bgr, (150, 150), (45, 30), 20, 0, 360, (20, 20, 20), -1)
_, buf = cv2.imencode('.jpg', pothole_bgr)
b64_pothole = "data:image/jpeg;base64," + base64.b64encode(buf).decode('utf-8')

# Non-road image
indoor_bgr = np.zeros((h, w, 3), dtype=np.uint8)
indoor_bgr[:, :] = (30, 200, 240)
_, buf2 = cv2.imencode('.jpg', indoor_bgr)
b64_indoor = "data:image/jpeg;base64," + base64.b64encode(buf2).decode('utf-8')

def test_backend_reports():
    print("Testing Backend POST /api/reports...")

    # 1. Test Non-Road Rejection
    payload_nr = {
        "lat": 28.6139,
        "lng": 77.2090,
        "image_url": b64_indoor,
        "damage_type": "Pothole",
        "severity": "High"
    }
    req_nr = urllib.request.Request(
        'http://127.0.0.1:5000/api/reports',
        data=json.dumps(payload_nr).encode('utf-8'),
        headers={'Content-Type': 'application/json'}
    )

    try:
        urllib.request.urlopen(req_nr)
        print("ERROR: Non-road submission was accepted unexpectedly!")
        assert False
    except urllib.error.HTTPError as e:
        body = json.loads(e.read().decode('utf-8'))
        print(f"Non-road submission correctly rejected with HTTP {e.code}: error={body.get('error')}")
        assert e.code == 400
        assert body.get('error') == 'REJECTED_NON_ROAD_IMAGE'

    # 2. Test Road Damage Acceptance
    payload_valid = {
        "lat": 28.6139,
        "lng": 77.2090,
        "image_url": b64_pothole,
        "damage_type": "Pothole",
        "severity": "High"
    }
    req_valid = urllib.request.Request(
        'http://127.0.0.1:5000/api/reports',
        data=json.dumps(payload_valid).encode('utf-8'),
        headers={'Content-Type': 'application/json'}
    )

    with urllib.request.urlopen(req_valid) as resp:
        body = json.loads(resp.read().decode('utf-8'))
        print(f"Road damage submission accepted with HTTP {resp.code}: success={body.get('success')}, risk={body.get('report', {}).get('risk_category')}")
        assert resp.code == 201
        assert body.get('success') == True

    print("ALL BACKEND REPORT TESTS PASSED!")

if __name__ == "__main__":
    test_backend_reports()
