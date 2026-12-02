# SafeRoad AI — Complete Project Documentation

SafeRoad AI is a full-stack, AI-powered road hazard reporting, geofenced danger-zone alerting, and municipal repair management system. Citizens upload road damage photos from their phone or computer, an AI computer-vision engine validates that the photo depicts genuine road damage (strictly rejecting selfies, indoor objects, and undamaged roads), and a live interactive map highlights Red/Yellow/Green risk zones with 500 m proximity alerts.

---

## 1. System Architecture

SafeRoad AI consists of three local services launched together via `start.bat`:

| Service | Tech Stack | Port | Entry File |
|---|---|---|---|
| **Frontend** | React + Vite + Tailwind CSS + Leaflet (`react-leaflet`) + `exifr` + PWA | `5173` | `frontend/src/App.jsx` |
| **Backend API** | Node.js + Express + Mongoose (MongoDB Atlas + In-Memory fallback) | `5000` | `backend/server.js` |
| **AI Engine** | Python + FastAPI + Uvicorn + OpenCV + ONNX Runtime (MobileNetV2) | `8000` | `ai-engine/app.py` |

```text
[Citizen Browser / Phone]
   │  http://localhost:5173
   ▼
[Frontend (React + Vite :5173)]
   │  POST /api/ai/analyze, /api/reports, /api/auth/*
   ▼
[Backend (Express :5000)] ◄──► [MongoDB Atlas (with In-Memory fallback)]
   │  POST /validate-road-damage, /predict
   ▼
[AI Engine (FastAPI :8000)]
   ├── MobileNetV2 ONNX (mobilenetv2.onnx + imagenet_classes.json)
   ├── OpenCV Scene & Surface Filters (road_detector.py)
   └── Dataset Feature Bank (road_feature_bank.npz — 160 prototypes)
```

---

## 2. Folder & File Structure

```text
e:\SafeRoadAI\
├── start.bat                         # Launches AI Engine (8000), Backend (5000), Frontend (5173)
├── readmeshubham.md                  # This documentation file
├── ai-engine/
│   ├── app.py                        # FastAPI server (/analyze-image, /validate-road-damage, /predict, /dataset/status)
│   ├── road_detector.py              # Multi-stage road validation, classification, and physical severity engine
│   ├── index_dataset.py              # Extracts composite embeddings from dataset/ into road_feature_bank.npz
│   ├── mobilenetv2.onnx              # Pretrained MobileNetV2 ONNX backbone
│   ├── imagenet_classes.json         # 1000 ImageNet class labels
│   ├── road_feature_bank.npz         # Indexed dataset embeddings (160 prototype images)
│   ├── dataset/                      # Labeled road image folders:
│   │   ├── pothole/                  #   32 images
│   │   ├── cracked_road/             #   32 images
│   │   ├── broken_sign/              #   31 images
│   │   ├── faded_lane_markings/      #   35 images
│   │   └── normal_road/              #   30 images (negative/undamaged road prototypes)
│   └── venv/                         # Python virtual environment (onnxruntime, opencv-python-headless, fastapi, uvicorn, etc.)
├── backend/
│   ├── server.js                     # Express API, MongoDB connection + in-memory fallback, duplicate & risk logic
│   ├── models/Report.js              # Mongoose GeoJSON Report schema
│   └── .env                          # MONGO_URI (MongoDB Atlas connection string)
└── frontend/
    └── src/
        ├── App.jsx                   # Root app, continuous geolocation watch, 5s report polling, municipal auth, geofence alerts
        ├── pages/
        │   ├── ReportHazard.jsx      # Citizen hazard reporting form, EXIF GPS + live GPS fallback, 500m check, AI scan UI
        │   └── MunicipalDashboard.jsx# Admin table, analytics, locate hazard on map, mark repaired, delete report
        └── components/
            └── LiveRiskMap.jsx       # Leaflet map with live blue user marker, violet hazard marker, and Red/Yellow/Green/Black zones
```

---

## 3. How Each Component Works

### A. AI Road Damage Engine (`ai-engine/road_detector.py` & `app.py`)

When a photo is uploaded in the frontend, it is resized (max width `640px`, JPEG quality `0.65`) and sent as base64 to `POST /api/ai/analyze`, which forwards it to the AI Engine's `POST /analyze-image` (and `POST /validate-road-damage` on submission).

`validate_and_classify_road_damage()` runs a **4-stage pipeline**:

1. **Stage 1 — Deep Learning Non-Road Object Filter (`check_deep_learning_non_road`)**:
   - Runs the image through `mobilenetv2.onnx`.
   - Checks the top-5 ImageNet predictions against `UNAMBIGUOUS_NON_ROAD_KEYWORDS` (computers, keyboards, screens, furniture, bathroom items, food/bottles, apparel/selfie-related classes like `jersey`, `mask`, `sunglasses`, `lipstick`, `cardigan`, and household pets).
   - Rejects if the top-1 prediction matches (`prob >= 0.10`) or cumulative matching top-5 probability is `>= 0.25`.

2. **Stage 2 — Geometric & Color Scene Filters (`is_obvious_non_road`)**:
   - **Skin / Selfie Filter:** Combines YCrCb + HSV skin chrominance masks with connected-component analysis (`largest_blob_ratio >= 0.08` or `total_skin_ratio >= 0.18`). To avoid false positives on warm-toned sunset/clay roads, it measures Laplacian roughness *inside* the detected skin mask (`skin_roughness > 18.0 and total_ground_ratio > 0.15`) or overwhelming neutral asphalt (`total_ground_ratio > 0.65`).
   - **Excessive Vegetation:** Rejects if green foliage pixels exceed `60%`.
   - **Sky / Water:** Rejects if blue sky/water pixels exceed `50%` and neutral ground coverage is `< 15%`.
   - **Blank Document / Featureless Surface:** Rejects bright white paper (`gray > 220` over `60%` with low texture `texture_var < 200.0`) or flat featureless surfaces (`texture_var < 15.0`).
   - **Rectilinear Grids:** Uses Canny + `HoughLinesP` to block manufactured grids (keyboards/screens) when neutral ground coverage is `< 30%` and edge density is `> 0.08`.
   - *Dataset Guard:* If an image achieves `top_damage_similarity >= 0.78` against the indexed road damage feature bank, false geometric rejections are bypassed.

3. **Stage 3 — Road Surface & Roadside Validation (`evaluate_road_and_damage`)**:
   - Verifies authentic asphalt/concrete texture (`is_road_like`), strict neutral asphalt/roadside vegetation coverage (`total_ground_ratio >= 0.35`), or strong broken roadside sign similarity (`sign_similarity >= 0.72`).
   - Rejects photos without roadway context (`No Road Surface Detected`).

4. **Stage 4 — Feature Bank Matching & Physical Visual Severity**:
   - Extracts a normalized **composite embedding** (`extract_balanced_embedding`):
     - `60%` standardized MobileNetV2 logits
     - `25%` HSV Hue + Saturation histograms (16 bins each)
     - `25%` Sobel gradient magnitude histogram (16 bins)
   - Computes cosine similarity against `road_feature_bank.npz` and takes the **top-3 average score** per category (`Pothole`, `Cracked Road`, `Faded Lane Markings`, `Broken Sign`, `Normal Road`).
   - Rejects as **Undamaged Road Surface** if `Normal Road` scores `>= 0.80` and beats all damage categories.
   - Rejects if `best_damage_score < 0.62` (prevents arbitrary un-indexed photos from matching).
   - **Visual Severity** is computed from **physical visual measurements** (independent of dataset match confidence):
     - **Pothole:** Dark cavity morphological opening (`cavity_ratio`, `estimated_size_cm`).
     - **Cracked Road:** Canny `edge_density` and `estimated_size_cm`.
     - **Broken Sign:** Tilted/disrupted `HoughLinesP` line ratio and line count.
     - **Faded Lane Markings:** Remaining white/yellow paint coverage (`mark_ratio` — less paint = higher fading severity).

#### Re-indexing the Dataset
Whenever you add or remove images in `ai-engine/dataset/<category>/`, re-index the feature bank using the virtual environment's Python:
```powershell
cd e:\SafeRoadAI\ai-engine
.\venv\Scripts\python.exe index_dataset.py
```

---

### B. Backend API (`backend/server.js`)

Runs on port `5000` (`0.0.0.0:5000`):
- **Database:** Connects to `MONGO_URI` from `backend/.env` (MongoDB Atlas). If offline, automatically falls back to an **In-Memory array** (`useInMemory = true`) and retries MongoDB every 15 seconds.
- **Key Endpoints:**
  - `POST /api/ai/analyze` — Proxies photo validation to `http://127.0.0.1:8000/analyze-image`.
  - `POST /api/reports` — Re-validates via AI Engine if needed (blocks if AI Engine is offline or rejects image), computes `risk_score` via `http://127.0.0.1:8000/predict`, maps citizen `severity` to `risk_category` (`High` → `Red`, `Medium` → `Yellow`, `Low` → `Green`), flags duplicates within **20 m** (`0.02 km`) for the same pending `damage_type`, saves to MongoDB/memory, and logs a mock SMS alert for `Red` hazards.
  - `GET /api/reports` — Returns all reports sorted newest-first.
  - `PATCH /api/reports/:id/repair` — Marks a hazard as `Repaired` and changes its `risk_category` to `Black`.
  - `DELETE /api/reports/:id` — Deletes a report.
  - `GET /api/analytics` — Returns total, Red, Yellow, and Green counts.
  - `POST /api/auth/login` & `POST /api/auth/change-password` — Municipal dashboard authentication (default password: `admin123`).

---

### C. Frontend & Live GPS Tracking (`frontend/src/`)

- **Continuous Live Tracking (`App.jsx` & `ReportHazard.jsx`):**
  - Uses `navigator.geolocation.watchPosition` (`enableHighAccuracy: true`, with low-accuracy fallback in `App.jsx`) so the blue **"Your Live Location"** marker on `LiveRiskMap.jsx` moves automatically in real time without refreshing the page.
  - `MapUpdater` smoothly re-centers the map (`map.flyTo`) whenever you move more than **200 m** from the map center.
  - Polls `/api/reports` every **5 seconds** and triggers browser/on-screen danger-zone alerts when you enter within **500 m** of an active `Red` or `Yellow` hazard.

- **Photo Location & Strict 500 m Proximity Check (`ReportHazard.jsx`):**
  1. When a photo is selected, `exifr.gps(file)` attempts to read embedded **EXIF GPS** metadata (`✓ GPS Authenticated`).
  2. If the mobile browser/photo picker stripped EXIF GPS, it falls back to the **device's live GPS** (`✓ Live Device GPS Used`).
  3. On submit, **live device GPS (`deviceLat`, `deviceLng`) is always required**, and the Haversine distance between the device and the hazard location must be **`<= 500 m` (`0.5 km`)**; otherwise submission is blocked (`PROXIMITY CHECK FAILED`).
  4. The Submit button is disabled if AI scanning is in progress, the AI Engine is offline (`aiScanError`), or the AI rejected the photo (`is_road_damage === false`).

---

## 4. How to Run the Project

### On Your Laptop
```powershell
cd e:\SafeRoadAI
.\start.bat
```
This starts:
- AI Engine on `http://0.0.0.0:8000`
- Backend on `http://0.0.0.0:5000`
- Frontend on `http://localhost:5173`

### On Your Android Phone in a Moving Car (Recommended — Uses Phone's Real GPS)
Most laptops (including Intel i5-1335U consumer laptops without a WWAN/GNSS modem) lack a hardware GPS chip and rely on Wi-Fi/IP positioning, which lags or gets stuck in a moving car. Running the UI on your phone over **USB `adb reverse`** gives true moving GPS **without needing shared Wi-Fi**:

1. Turn on **Mobile Data**, **Location / GPS**, and **Developer options → USB debugging** on your Android phone.
2. Connect the phone to your laptop via **USB cable** *(and optionally enable **USB Tethering** so the laptop also has internet for MongoDB Atlas)*.
3. Start the project on your laptop:
   ```powershell
   cd e:\SafeRoadAI
   .\start.bat
   ```
4. In a **second PowerShell window**, forward ports `5173` and `5000`:
   ```powershell
   $adb = "$env:LOCALAPPDATA\Microsoft\WinGet\Packages\Google.PlatformTools_Microsoft.Winget.Source_8wekyb3d8bbwe\platform-tools\adb.exe"
   & $adb devices
   & $adb reverse tcp:5173 tcp:5173
   & $adb reverse tcp:5000 tcp:5000
   ```
5. Open **Chrome** on your phone to **`http://localhost:5173`** and tap **Allow** for Location permission.
