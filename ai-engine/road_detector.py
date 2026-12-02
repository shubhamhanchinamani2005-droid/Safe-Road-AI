"""
road_detector.py - Advanced Multi-Stage Road Damage Validator with Feature Bank Matching.

Architecture:
  Stage 1: Deep Learning Non-Road Filter (MobileNetV2 ONNX)
           Blocks non-road subjects: laptops, keyboards, monitors, phones,
           bottles, domestic items, furniture, pets, apparel, UI screens.
  Stage 2: Geometric & Color Scene Filters
           Blocks human skin, excessive vegetation, sky/water, blank documents,
           and rectilinear manufactured grids (e.g., keyboard keys).
  Stage 3: Authentic Asphalt Road Surface Ground Plane Validation
           Validates neutral asphalt color profiles and granular aggregate roughness
           (allows roadside framing for traffic signs).
  Stage 4: Dataset Feature Bank Matching (Approach A)
           Matches deep composite visual embeddings against indexed prototypes in
           ai-engine/road_feature_bank.npz (Potholes, Cracked Roads, Faded Lane Markings,
           Broken Signs, and Normal Roads).
"""

import os
import io
import re
import json
import pickle
import base64
import numpy as np
import cv2
from PIL import Image

MODEL_DIR = os.path.dirname(os.path.abspath(__file__))
ONNX_MODEL_PATH = os.path.join(MODEL_DIR, "mobilenetv2.onnx")
CLASSES_PATH = os.path.join(MODEL_DIR, "imagenet_classes.json")
FEATURE_BANK_PATH = os.path.join(MODEL_DIR, "road_feature_bank.npz")
CLASSIFIER_PATH = os.path.join(MODEL_DIR, "road_classifier.pkl")
YOLO_ONNX_PATH = os.path.join(MODEL_DIR, "road_yolo_cls.onnx")
YOLO_CLASSES_PATH = os.path.join(MODEL_DIR, "road_yolo_classes.json")

YOLO_LABEL_MAP = {
    "pothole": "Pothole",
    "cracked_road": "Cracked Road",
    "broken_sign": "Broken Sign",
    "faded_lane_markings": "Faded Lane Markings",
    "normal_road": "Normal Road",
}

ort_sess = None
imagenet_classes = []
feature_bank = None
road_classifier = None
yolo_sess = None
yolo_classes = ["broken_sign", "cracked_road", "faded_lane_markings", "normal_road", "pothole"]

# Initialize MobileNetV2 ONNX session
try:
    import onnxruntime as ort
    if os.path.exists(ONNX_MODEL_PATH) and os.path.exists(CLASSES_PATH):
        ort_sess = ort.InferenceSession(ONNX_MODEL_PATH, providers=['CPUExecutionProvider'])
        with open(CLASSES_PATH, "r", encoding="utf-8") as f:
            imagenet_classes = json.load(f)
    if os.path.exists(YOLO_ONNX_PATH):
        yolo_sess = ort.InferenceSession(YOLO_ONNX_PATH, providers=['CPUExecutionProvider'])
        if os.path.exists(YOLO_CLASSES_PATH):
            with open(YOLO_CLASSES_PATH, "r", encoding="utf-8") as f:
                yolo_classes = json.load(f)
        print(f"[SafeRoad AI] YOLOv8n-cls ONNX Classifier active ({len(yolo_classes)} classes).")
except Exception as e:
    print(f"[SafeRoad AI] Warning initializing ONNX sessions: {e}")
    ort_sess = None
    imagenet_classes = []
    yolo_sess = None

# Initialize Trained RBF-SVM Classifier
if os.path.exists(CLASSIFIER_PATH):
    try:
        with open(CLASSIFIER_PATH, "rb") as f:
            road_classifier = pickle.load(f)
        print(f"[SafeRoad AI] Calibrated RBF-SVM Classifier active ({len(road_classifier.classes_)} classes).")
    except Exception as e:
        print(f"[SafeRoad AI] Warning loading road_classifier.pkl: {e}")
        road_classifier = None

# Initialize Dataset Feature Bank (backward-compatible fallback)
if os.path.exists(FEATURE_BANK_PATH):
    try:
        bank_data = np.load(FEATURE_BANK_PATH)
        feature_bank = {
            "embeddings": bank_data["embeddings"],
            "labels": bank_data["labels"],
            "filenames": bank_data["filenames"]
        }
        print(f"[SafeRoad AI] Dataset Feature Bank active ({len(feature_bank['labels'])} prototype images).")
    except Exception as e:
        print(f"[SafeRoad AI] Warning loading feature bank: {e}")
        feature_bank = None

# Curated non-road subjects — unambiguous consumer, indoor, office, and domestic objects
UNAMBIGUOUS_NON_ROAD_KEYWORDS = [
    # Computing, Electronics & Screens
    'laptop', 'notebook computer', 'desktop computer', 'computer keyboard', 'space bar',
    'computer mouse', 'monitor', 'crt screen', 'television', 'mobile phone',
    'cellular telephone', 'rotary dial telephone', 'hand-held computer', 'loudspeaker',
    'printer', 'typewriter keyboard', 'microwave oven', 'refrigerator', 'dishwasher',
    'toaster', 'blender', 'stove', 'vacuum cleaner', 'radiator', 'home theater',
    'web site', 'oscilloscope', 'cash machine', 'vending machine', 'photocopier',
    'projector', 'remote control', 'modem', 'hard disc', 'cd player', 'cassette player',
    'tape player', 'radio', 'ipod', 'polaroid camera', 'reflex camera', 'tripod',
    'joystick', 'digital watch', 'screen',
    # Furniture, Indoor Rooms & Bathroom
    'dining table', 'desk', 'folding chair', 'rocking chair', 'barber chair',
    'couch', 'studio couch', 'four-poster bed', 'infant bed', 'wardrobe', 'bookcase',
    'entertainment center', 'window shade', 'window screen', 'curtain', 'shoji',
    'pillow', 'sleeping bag', 'quilt', 'sliding door', 'washbasin', 'toilet seat',
    'toilet paper', 'toilet tissue', 'bathtub', 'shower', 'medicine chest',
    'wall clock', 'analog clock', 'digital clock', 'lampshade',
    'notebook', 'binder', 'book jacket', 'comic book', 'menu', 'envelope', 'packet',
    'library', 'bookshop', 'restaurant', 'grocery store', 'bakery',
    # Domestic tableware & food
    'coffee mug', 'cup', 'water bottle', 'beer bottle', 'wine bottle', 'soda bottle',
    'frying pan', 'dutch oven', 'crock pot', 'teapot', 'pizza', 'hamburger', 'hot dog',
    # Apparel, Face & Human subjects (ImageNet classes commonly triggered by selfies/portraits)
    'tuxedo', 'suit', 'jeans', 'jean', 't-shirt', 'jersey', 'cardigan', 'sweatshirt',
    'trench coat', 'fur coat', 'lab coat', 'academic gown', 'abaya', 'kimono', 'pajama',
    'poncho', 'stole', 'sarong', 'miniskirt', 'apron', 'bib', 'tank suit', 'swimsuit',
    'maillot', 'swimming trunks', 'bulletproof vest', 'bow tie', 'neck brace', 'seat belt',
    'wig', 'bridegroom', 'running shoe', 'sandal', 'cowboy boot', 'cowboy hat', 'sombrero',
    'mortarboard', 'shower cap', 'crash helmet', 'football helmet', 'ski mask', 'gasmask',
    'oxygen mask', 'mask', 'sunscreen', 'sunglasses', 'lipstick', 'face powder', 'lotion',
    'perfume', 'hair spray', 'hair slide', 'band aid', 'stethoscope', 'microphone',
    'handkerchief', 'brassiere', 'bikini', 'diaper', 'barbershop', 'wool', 'velvet',
    # Household pets
    'tabby cat', 'persian cat', 'siamese cat', 'french bulldog', 'airedale terrier'
    # NOTE: 'table lamp' intentionally excluded — bent road sign posts can resemble lamp posts.
    # 'lamp post' and 'street light' are valid road infrastructure and must NOT be blocked.
]


def decode_image(image_input):
    if isinstance(image_input, str):
        if "," in image_input:
            image_input = image_input.split(",", 1)[1]
        image_bytes = base64.b64decode(image_input)
        pil_img = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    elif isinstance(image_input, bytes):
        pil_img = Image.open(io.BytesIO(image_input)).convert("RGB")
    elif isinstance(image_input, Image.Image):
        pil_img = image_input.convert("RGB")
    elif isinstance(image_input, np.ndarray):
        return image_input.copy()
    else:
        raise ValueError("Unsupported image input type")
    rgb_arr = np.array(pil_img)
    bgr_arr = cv2.cvtColor(rgb_arr, cv2.COLOR_RGB2BGR)
    return bgr_arr


def extract_balanced_embedding(bgr_img):
    """
    Extracts standardized composite neural + color + texture feature vector.
    """
    if ort_sess is None:
        return None

    img_rgb = cv2.cvtColor(bgr_img, cv2.COLOR_BGR2RGB)
    img_resized = cv2.resize(img_rgb, (224, 224), interpolation=cv2.INTER_LINEAR)
    img_norm = img_resized.astype(np.float32) / 255.0
    mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
    std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
    img_norm = (img_norm - mean) / std
    img_input = np.transpose(img_norm, (2, 0, 1))[np.newaxis, :, :, :]
    
    input_name = ort_sess.get_inputs()[0].name
    output_name = ort_sess.get_outputs()[0].name
    logits = ort_sess.run([output_name], {input_name: img_input})[0][0]
    
    # 1. Standardized neural logits
    f_neural = (logits - np.mean(logits)) / (np.std(logits) + 1e-6)
    f_neural = f_neural / (np.linalg.norm(f_neural) + 1e-6)
    
    # 2. Color features
    hsv = cv2.cvtColor(img_resized, cv2.COLOR_RGB2HSV)
    h_hist = cv2.calcHist([hsv], [0], None, [16], [0, 180]).flatten()
    h_hist = h_hist / (np.sum(h_hist) + 1e-6)
    s_hist = cv2.calcHist([hsv], [1], None, [16], [0, 256]).flatten()
    s_hist = s_hist / (np.sum(s_hist) + 1e-6)
    f_color = np.concatenate([h_hist, s_hist])
    f_color = f_color / (np.linalg.norm(f_color) + 1e-6)
    
    # 3. Texture gradient
    gray = cv2.cvtColor(img_resized, cv2.COLOR_RGB2GRAY)
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    mag = cv2.magnitude(gx, gy)
    mag_hist = np.histogram(mag, bins=16, range=(0, 255))[0].astype(np.float32)
    f_tex = mag_hist / (np.sum(mag_hist) + 1e-6)
    f_tex = f_tex / (np.linalg.norm(f_tex) + 1e-6)

    # Balanced fusion
    emb = np.concatenate([f_neural * 0.60, f_color * 0.25, f_tex * 0.25]).astype(np.float32)
    norm = np.linalg.norm(emb)
    if norm > 0:
        emb = emb / norm
    return emb


def extract_domain_features(bgr_img):
    """
    Extracts road-specific morphological and color/edge features from the bottom 70% ROI:
    - Black-Hat histogram + strong ratio (dark fissures / cracks)
    - Top-Hat histogram + strong ratio (bright lane markings)
    - LAB/HSV white & yellow paint ratios
    - Canny edge density + HoughLinesP long-line count
    - Compact HSV histograms + Black-Hat-to-Top-Hat ratio
    """
    h_img, w_img = bgr_img.shape[:2]
    roi = bgr_img[int(h_img * 0.30):, :]
    if roi.size == 0:
        roi = bgr_img

    rh, rw = roi.shape[:2]
    if max(rh, rw) > 480:
        scale = 480.0 / max(rh, rw)
        roi = cv2.resize(roi, (max(1, int(rw * scale)), max(1, int(rh * scale))), interpolation=cv2.INTER_AREA)
        rh, rw = roi.shape[:2]

    gray_roi = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    hsv_roi = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    lab_roi = cv2.cvtColor(roi, cv2.COLOR_BGR2LAB)

    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
    blackhat = cv2.morphologyEx(gray_roi, cv2.MORPH_BLACKHAT, kernel)
    tophat = cv2.morphologyEx(gray_roi, cv2.MORPH_TOPHAT, kernel)

    bh_hist = np.histogram(blackhat, bins=16, range=(0, 256))[0].astype(np.float32)
    bh_hist = bh_hist / (np.sum(bh_hist) + 1e-6)
    th_hist = np.histogram(tophat, bins=16, range=(0, 256))[0].astype(np.float32)
    th_hist = th_hist / (np.sum(th_hist) + 1e-6)

    bh_strong = float(np.mean(blackhat > 35))
    th_strong = float(np.mean(tophat > 35))

    white_paint = (lab_roi[:, :, 0] > 165) & (hsv_roi[:, :, 1] < 60)
    yellow_paint = (lab_roi[:, :, 2] > 140) & (lab_roi[:, :, 0] > 100)
    white_ratio = float(np.mean(white_paint))
    yellow_ratio = float(np.mean(yellow_paint))
    paint_ratio = white_ratio + yellow_ratio

    # Localized lane paint patches using 25x25 Top-Hat + LAB lightness/yellow masks
    k25 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (25, 25))
    tophat25 = cv2.morphologyEx(gray_roi, cv2.MORPH_TOPHAT, k25)
    local_paint_bin = ((white_paint | yellow_paint) & (tophat25 > 18)).astype(np.uint8) * 255
    paint_cnts, _ = cv2.findContours(local_paint_bin, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    roi_area_px = float(rh * rw)
    paint_patch_area = 0.0
    max_paint_blob_area = 0.0
    for pc in paint_cnts:
        pa = float(cv2.contourArea(pc))
        if pa >= 20.0:
            paint_patch_area += pa
            if pa > max_paint_blob_area:
                max_paint_blob_area = pa
    paint_patch_ratio = paint_patch_area / roi_area_px
    max_paint_blob_ratio = max_paint_blob_area / roi_area_px

    # Connected linear dark fissures (aspect ratio > 2.5, area >= 25 px) instead of gravel pebbles
    bh_bin = (blackhat > 35).astype(np.uint8) * 255
    bh_cnts, _ = cv2.findContours(bh_bin, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    elongated_crack_area = 0.0
    for bc in bh_cnts:
        ba = float(cv2.contourArea(bc))
        if ba >= 25.0:
            _, _, bw, bh_px = cv2.boundingRect(bc)
            ar = max(bw, bh_px) / float(min(bw, bh_px) + 1e-5)
            if ar > 2.5:
                elongated_crack_area += ba
    elongated_crack_ratio = elongated_crack_area / roi_area_px

    edges = cv2.Canny(cv2.GaussianBlur(gray_roi, (5, 5), 0), 40, 120)
    canny_density = float(np.mean(edges > 0))
    min_len = max(20, int(min(rh, rw) * 0.08))
    lines = cv2.HoughLinesP(edges, 1, np.pi / 180, threshold=30, minLineLength=min_len, maxLineGap=8)
    long_line_norm = min((0 if lines is None else len(lines)) / 50.0, 1.0)

    h_hist = cv2.calcHist([hsv_roi], [0], None, [12], [0, 180]).flatten().astype(np.float32)
    h_hist = h_hist / (np.sum(h_hist) + 1e-6)
    s_hist = cv2.calcHist([hsv_roi], [1], None, [8], [0, 256]).flatten().astype(np.float32)
    s_hist = s_hist / (np.sum(s_hist) + 1e-6)

    bh_th_ratio = min((bh_strong + 1e-4) / (th_strong + 1e-4), 10.0) / 10.0

    # Multi-scale pothole basin detector (31x31 and 45x45 morphological black-hat + closing)
    # Bridges leaves, gravel, mud, or water inside a pothole into an enclosed basin contour.
    k31 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (31, 31))
    k45 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (45, 45))
    bh31 = cv2.morphologyEx(gray_roi, cv2.MORPH_BLACKHAT, k31)
    bh45 = cv2.morphologyEx(gray_roi, cv2.MORPH_BLACKHAT, k45)
    basin_resp = np.maximum(bh31, bh45)
    basin_bin = (basin_resp > 22).astype(np.uint8) * 255
    basin_bin = cv2.morphologyEx(basin_bin, cv2.MORPH_CLOSE, k31)
    basin_bin = cv2.morphologyEx(basin_bin, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))

    roi_area = float(rh * rw)
    basin_cnts, _ = cv2.findContours(basin_bin, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    largest_basin_area_ratio = 0.0
    basin_solidity = 0.0
    basin_circularity = 0.0
    basin_aspect_ratio = 0.0
    best_area = 0.0

    for cnt in basin_cnts:
        area = float(cv2.contourArea(cnt))
        if area < roi_area * 0.005 or area > roi_area * 0.75:
            continue
        if area > best_area:
            best_area = area
            hull = cv2.convexHull(cnt)
            hull_area = float(cv2.contourArea(hull))
            perim = float(cv2.arcLength(cnt, True))
            _, _, cw, ch = cv2.boundingRect(cnt)
            largest_basin_area_ratio = area / roi_area
            basin_solidity = area / (hull_area + 1e-5)
            basin_circularity = (4.0 * np.pi * area / (perim * perim)) if perim > 0 else 0.0
            basin_aspect_ratio = min(cw, ch) / float(max(cw, ch) + 1e-5)

    scalars = np.array([
        bh_strong, th_strong, white_ratio, yellow_ratio,
        paint_ratio, canny_density, long_line_norm, bh_th_ratio,
        largest_basin_area_ratio, basin_solidity, basin_circularity, basin_aspect_ratio,
        paint_patch_ratio, max_paint_blob_ratio, elongated_crack_ratio
    ], dtype=np.float32)

    domain_vec = np.concatenate([bh_hist, th_hist, h_hist, s_hist, scalars]).astype(np.float32)
    stats = {
        "bh_strong": bh_strong,
        "th_strong": th_strong,
        "paint_ratio": paint_ratio,
        "paint_patch_ratio": paint_patch_ratio,
        "max_paint_blob_ratio": max_paint_blob_ratio,
        "elongated_crack_ratio": elongated_crack_ratio,
        "canny_density": canny_density,
        "long_line_norm": long_line_norm,
        "largest_basin_area_ratio": largest_basin_area_ratio,
        "basin_solidity": basin_solidity,
        "basin_circularity": basin_circularity,
        "basin_aspect_ratio": basin_aspect_ratio,
    }
    return domain_vec, stats


def extract_combined_features(bgr_img):
    """
    Concatenates standardized MobileNetV2 logits with bottom-70% ROI road domain features
    for the calibrated RBF-SVM classifier.
    """
    if ort_sess is None:
        return None, {}

    img_rgb = cv2.cvtColor(bgr_img, cv2.COLOR_BGR2RGB)
    img_resized = cv2.resize(img_rgb, (224, 224), interpolation=cv2.INTER_LINEAR)
    img_norm = img_resized.astype(np.float32) / 255.0
    mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
    std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
    img_norm = (img_norm - mean) / std
    img_input = np.transpose(img_norm, (2, 0, 1))[np.newaxis, :, :, :]

    input_name = ort_sess.get_inputs()[0].name
    output_name = ort_sess.get_outputs()[0].name
    logits = ort_sess.run([output_name], {input_name: img_input})[0][0]

    f_neural = (logits - np.mean(logits)) / (np.std(logits) + 1e-6)
    f_neural = (f_neural / (np.linalg.norm(f_neural) + 1e-6)).astype(np.float32)

    domain_vec, stats = extract_domain_features(bgr_img)
    return np.concatenate([f_neural, domain_vec]).astype(np.float32), stats


def predict_yolo_cls(bgr_img):
    """
    Runs 5-class YOLOv8n-cls ONNX inference on 224x224 RGB input (scaled 0..1, NCHW)
    and returns a probability dictionary keyed by display class name.
    """
    if yolo_sess is None:
        return None
    img_rgb = cv2.cvtColor(bgr_img, cv2.COLOR_BGR2RGB)
    img_resized = cv2.resize(img_rgb, (224, 224), interpolation=cv2.INTER_LINEAR)
    img_norm = img_resized.astype(np.float32) / 255.0
    img_input = np.transpose(img_norm, (2, 0, 1))[np.newaxis, :, :, :]

    input_name = yolo_sess.get_inputs()[0].name
    raw = yolo_sess.run(None, {input_name: img_input})[0][0].astype(np.float32)

    if np.min(raw) < 0.0 or abs(float(np.sum(raw)) - 1.0) > 0.05:
        exps = np.exp(raw - np.max(raw))
        probs = exps / np.sum(exps)
    else:
        probs = raw

    probs_dict = {}
    for idx, cls_key in enumerate(yolo_classes):
        if idx < len(probs):
            display_name = YOLO_LABEL_MAP.get(cls_key, cls_key)
            probs_dict[display_name] = float(probs[idx])
    return probs_dict


def check_deep_learning_non_road(bgr_img):
    if ort_sess is None or not imagenet_classes:
        return False, "", 0.0

    try:
        img_rgb = cv2.cvtColor(bgr_img, cv2.COLOR_BGR2RGB)
        img_resized = cv2.resize(img_rgb, (224, 224), interpolation=cv2.INTER_LINEAR)
        img_norm = img_resized.astype(np.float32) / 255.0
        mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
        std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
        img_norm = (img_norm - mean) / std
        img_input = np.transpose(img_norm, (2, 0, 1))[np.newaxis, :, :, :]

        input_name = ort_sess.get_inputs()[0].name
        output_name = ort_sess.get_outputs()[0].name
        logits = ort_sess.run([output_name], {input_name: img_input})[0][0]
        probs = np.exp(logits - np.max(logits))
        probs = probs / np.sum(probs)

        top5_idx = np.argsort(probs)[::-1][:5]
        top1_idx = top5_idx[0]
        top1_label = imagenet_classes[top1_idx]
        top1_prob = float(probs[top1_idx])
        top1_lower = top1_label.lower()

        for kw in UNAMBIGUOUS_NON_ROAD_KEYWORDS:
            if re.search(rf"\b{re.escape(kw)}\b", top1_lower) and top1_prob >= 0.08:
                return True, top1_label, top1_prob

        non_road_sum = 0.0
        first_match = None
        for idx in top5_idx:
            c_label = imagenet_classes[idx]
            c_lower = c_label.lower()
            if any(re.search(rf"\b{re.escape(kw)}\b", c_lower) for kw in UNAMBIGUOUS_NON_ROAD_KEYWORDS):
                non_road_sum += float(probs[idx])
                if first_match is None:
                    first_match = c_label

        if non_road_sum >= 0.20 and first_match:
            return True, first_match, non_road_sum

    except Exception as err:
        print(f"[SafeRoad AI] Deep learning check error: {err}")

    return False, "", 0.0


def is_obvious_non_road(bgr_img):
    # 1. Deep Learning Non-Road Classifier (MobileNetV2)
    dl_non_road, dl_label, dl_conf = check_deep_learning_non_road(bgr_img)
    if dl_non_road:
        return True, f"Non-Road Object Detected ({dl_label.title()}). SafeRoad AI strictly requires photos of actual road surfaces (potholes, cracks, markings, signs)."

    hsv = cv2.cvtColor(bgr_img, cv2.COLOR_BGR2HSV).astype(np.float32)
    h = hsv[:, :, 0]; s = hsv[:, :, 1]; v = hsv[:, :, 2]
    gray = cv2.cvtColor(bgr_img, cv2.COLOR_BGR2GRAY)
    total_px = float(bgr_img.shape[0] * bgr_img.shape[1])

    # Compute road aggregate texture variance (high = textured asphalt/rubble, not a smooth face/desk)
    texture_var = float(np.var(cv2.Laplacian(gray, cv2.CV_64F)))

    # Compute asphalt ground coverage — neutral low-saturation pixels (road surface)
    color_delta = np.max(bgr_img, axis=2).astype(np.int16) - np.min(bgr_img, axis=2).astype(np.int16)
    asphalt_ground_px = ((hsv[:, :, 1] < 90) & (gray > 12) & (gray < 215) & (color_delta < 55))
    total_ground_ratio = float(np.mean(asphalt_ground_px))

    # 2. Robust Human Subject / Selfie Detection
    # Dual HSV + YCrCb skin chrominance cluster filter with connected-component & skin-smoothness check
    ycc = cv2.cvtColor(bgr_img, cv2.COLOR_BGR2YCrCb)
    cr, cb = ycc[:, :, 1], ycc[:, :, 2]
    # Human skin ranges in YCrCb and HSV across ethnicities
    skin_ycrcb = (cr >= 133) & (cr <= 173) & (cb >= 77) & (cb <= 127)
    skin_hsv = (((h <= 20) | (h >= 165)) & (s >= 35) & (s <= 190) & (v >= 55) & (v <= 250))
    skin_mask = (skin_ycrcb & skin_hsv).astype(np.uint8)

    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(skin_mask)
    if num_labels > 1:
        largest_blob_area = int(np.max(stats[1:, cv2.CC_STAT_AREA]))
        largest_blob_ratio = largest_blob_area / total_px
        total_skin_ratio = float(np.mean(skin_mask))
        gray_smooth = cv2.GaussianBlur(gray, (5, 5), 0)
        lap_abs = np.abs(cv2.Laplacian(gray_smooth, cv2.CV_64F))
        skin_pixels_lap = lap_abs[skin_mask > 0]
        skin_roughness = float(np.mean(skin_pixels_lap)) if len(skin_pixels_lap) > 0 else 0.0
        # Allow minor hand/foot/person in the corner of a genuine road photo;
        # only reject prominent selfies/human subjects (>=16% blob or >=28% total skin, or <30% neutral road ground).
        is_road_with_minor_person = (total_ground_ratio >= 0.35 and largest_blob_ratio < 0.20 and total_skin_ratio < 0.28)
        is_coarse_asphalt = (skin_roughness > 18.0 and total_ground_ratio > 0.20)
        if not is_coarse_asphalt and not is_road_with_minor_person:
            if largest_blob_ratio >= 0.16 or total_skin_ratio >= 0.28:
                return True, "Human subject or selfie detected. Please photograph the road hazard."

    # 3. Excessive Green Foliage (non-road forests/gardens)
    green_mask = ((h >= 35) & (h <= 85) & (s >= 55) & (v >= 35))
    if float(np.mean(green_mask)) > 0.60:
        return True, "Excessive vegetation detected. Please photograph the road surface."

    # 4. Excessive Blue Sky / Water
    # SKIP if asphalt ground coverage is >= 0.15 — blue-tinted wet road reflection, not actual sky
    blue_mask = ((h >= 95) & (h <= 135) & (s >= 70) & (v >= 70))
    blue_ratio = float(np.mean(blue_mask))
    if blue_ratio > 0.50 and total_ground_ratio < 0.15:
        return True, "Sky or water detected. Please point the camera toward the road surface."

    # 5. Flat Featureless / Document
    bright_white_ratio = float(np.mean(gray > 220))
    if bright_white_ratio > 0.60 and texture_var < 200.0:
        return True, "Document or bright paper detected. Please upload a photo of the damaged road."

    mean_brightness = float(np.mean(gray))
    if texture_var < 15.0 and (mean_brightness > 165 or mean_brightness < 25):
        return True, "Flat featureless surface detected. Please photograph the road surface."

    # 6. Rectilinear Grid Filter (Keyboards, screens, tiles)
    # SKIP if image already has strong road ground context (asphalt with lane markings has parallel lines
    # but also has genuine ground coverage — keyboards/screens do not)
    if total_ground_ratio < 0.30:
        edges = cv2.Canny(gray, 50, 150)
        lines = cv2.HoughLinesP(edges, 1, np.pi / 180, threshold=25, minLineLength=25, maxLineGap=5)
        if lines is not None and len(lines) >= 20:
            angles = []
            for l in lines:
                x1, y1, x2, y2 = l.flatten()[:4]
                angle = np.degrees(np.arctan2(abs(y2 - y1), abs(x2 - x1)))
                angles.append(angle)
            rectilinear_count = sum(1 for a in angles if a <= 10 or a >= 80)
            if (rectilinear_count / len(angles)) >= 0.70:
                # Extra guard: keyboards have many closely-spaced evenly-distributed lines.
                # Road perspective lines are sparse relative to image area.
                edge_density = float(np.mean(cv2.Canny(gray, 50, 150) > 0))
                if edge_density > 0.08:  # Dense edge grid = manufactured object (keyboard/screen)
                    return True, "Indoor or manufactured rectilinear object detected (keyboard, screen, or grid patterns). SafeRoad AI requires photos of roadways."

    return False, ""


def evaluate_road_and_damage(bgr_img):
    h_img, w_img = bgr_img.shape[:2]
    total_area = h_img * w_img
    gray = cv2.cvtColor(bgr_img, cv2.COLOR_BGR2GRAY)
    hsv = cv2.cvtColor(bgr_img, cv2.COLOR_BGR2HSV)

    color_delta = np.max(bgr_img, axis=2).astype(np.int16) - np.min(bgr_img, axis=2).astype(np.int16)
    asphalt_color_mask = (hsv[:, :, 1] < 60) & (gray > 15) & (gray < 185) & (color_delta < 35)

    blur_f = cv2.blur(gray.astype(np.float32), (5, 5))
    sq_blur_f = cv2.blur((gray.astype(np.float32)) ** 2, (5, 5))
    local_var = sq_blur_f - blur_f ** 2
    # Allow asphalt and gravel / road aggregate texture
    # Upper bound increased to 1200 because coarse gravel, rubble and jagged pothole edges have high local variance
    aggregate_texture = (local_var > 1.8) & (local_var < 1500.0)
    asphalt_textured_mask = asphalt_color_mask & aggregate_texture

    road_pixel_ratio = float(np.count_nonzero(asphalt_textured_mask)) / float(total_area)
    asphalt_color_ratio = float(np.count_nonzero(asphalt_color_mask)) / float(total_area)
    roughness_ratio = float(np.mean(local_var > 10.0))

    is_road_like = (road_pixel_ratio >= 0.22) or (
        road_pixel_ratio >= 0.12 and asphalt_color_ratio >= 0.30
    ) or (asphalt_color_ratio >= 0.45 and roughness_ratio >= 0.40)

    if not is_road_like:
        return {
            "is_road_like": False,
            "road_pixel_ratio": road_pixel_ratio,
            "roughness_ratio": roughness_ratio,
            "pothole_score": 0.0,
            "pothole_ratio": 0.0,
            "crack_score": 0.0,
            "crack_density": 0.0,
            "marking_score": 0.0,
            "mark_ratio": 0.0,
        }

    # Lane markings (Adaptive detection: requires genuine contrast above asphalt median)
    road_pixels = gray[asphalt_color_mask]
    r_median = float(np.median(road_pixels)) if len(road_pixels) > 0 else float(np.median(gray))
    r_std = float(np.std(road_pixels)) if len(road_pixels) > 0 else float(np.std(gray))
    paint_thresh = min(max(r_median + max(1.8 * r_std, 38.0), 155.0), 205.0)

    white_paint = (hsv[:, :, 1] < 50) & (gray >= paint_thresh) & (color_delta < 35)
    yellow_paint = (hsv[:, :, 0] >= 15) & (hsv[:, :, 0] <= 38) & (hsv[:, :, 1] >= 45) & (gray > 90)
    markings_raw = (white_paint | yellow_paint).astype(np.uint8) * 255

    # Exclude non-road top fringe
    road_context = np.zeros((h_img, w_img), dtype=np.uint8)
    road_context[int(h_img * 0.08):, :] = 255
    markings_mask = cv2.bitwise_and(markings_raw, road_context)

    mark_cnts, _ = cv2.findContours(markings_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    valid_patches = []
    valid_mark_area = 0.0

    for c in mark_cnts:
        c_area = cv2.contourArea(c)
        if c_area < 25 or c_area > (total_area * 0.30):
            continue
        x, y, cw, ch = cv2.boundingRect(c)
        ar = max(cw, ch) / float(min(cw, ch) + 1e-5)
        # Check surrounding asphalt context
        pad = 8
        x0, y0 = max(0, x - pad), max(0, y - pad)
        x1, y1 = min(w_img, x + cw + pad), min(h_img, y + ch + pad)
        if np.mean(asphalt_color_mask[y0:y1, x0:x1]) >= 0.20:
            valid_patches.append({"center": (x + cw // 2, y + ch // 2), "area": c_area, "ar": ar})
            valid_mark_area += c_area

    # Check for collinear alignment of genuine lane marking segments
    is_collinear_lane = False
    collinear_score = 0.0
    if len(valid_patches) >= 4:
        pts = np.array([p["center"] for p in valid_patches], dtype=np.float32)
        vx, vy, x0, y0 = cv2.fitLine(pts, cv2.DIST_L2, 0, 0.01, 0.01).flatten()
        dx = pts[:, 0] - x0
        dy = pts[:, 1] - y0
        dists = np.abs(dx * vy - dy * vx)
        median_dist = float(np.median(dists))
        y_span = float(pts[:, 1].max() - pts[:, 1].min())
        # Genuine lane trajectory must be a tight corridor (< 28px) spanning vertically
        if y_span >= h_img * 0.35 and median_dist < 28.0:
            is_collinear_lane = True
            collinear_score = min(0.65 + (y_span / h_img) * 0.25, 0.90)

    has_elongated_stripe = any(p["ar"] >= 2.8 and p["area"] >= (total_area * 0.003) for p in valid_patches)
    paint_ratio = valid_mark_area / float(total_area)
    marking_score = 0.0
    if is_collinear_lane:
        marking_score = collinear_score
    elif has_elongated_stripe and paint_ratio >= 0.003:
        marking_score = min(0.60 + paint_ratio * 4.0, 0.90)

    # Crack detection
    stripe_exclusion = cv2.dilate(markings_mask, np.ones((21, 21), np.uint8), iterations=1)
    blur_small = cv2.GaussianBlur(gray, (5, 5), 0)
    edges_raw = cv2.Canny(blur_small, 40, 110)
    edges = cv2.bitwise_and(edges_raw, cv2.bitwise_not(stripe_exclusion))
    edge_pixel_count = int(np.count_nonzero(edges))
    edge_density = edge_pixel_count / float(total_area)
    lines = cv2.HoughLinesP(edges, 1, np.pi / 180, threshold=25,
                             minLineLength=max(14, int(min(h_img, w_img) * 0.035)), maxLineGap=8)
    line_count = 0 if lines is None else len(lines)
    
    # Verify dark fissures (real cracks are valleys darker than surrounding road)
    dark_line_ratio = 0.0
    if lines is not None and line_count > 0:
        dark_lines = 0
        for l in lines:
            x1, y1, x2, y2 = l.flatten()[:4]
            mx, my = (x1 + x2) // 2, (y1 + y2) // 2
            if 0 <= my < h_img and 0 <= mx < w_img:
                if gray[my, mx] < (r_median - 6.0):
                    dark_lines += 1
        dark_line_ratio = dark_lines / float(line_count)

    crack_score = 0.0
    if (edge_density >= 0.0035 and line_count >= 8 and dark_line_ratio >= 0.35) or (edge_density >= 0.007 and line_count >= 3):
        crack_score = min(0.55 + edge_density * 12.0 + min(line_count * 0.005, 0.20), 0.92)
    elif edge_density >= 0.015:
        crack_score = min(0.50 + edge_density * 10.0, 0.88)

    # If prominent faded lane marking detected on road, avoid false crack assignment from paint borders
    if marking_score >= 0.65 and edge_density < 0.008:
        crack_score = min(crack_score, 0.35)

    # Pothole detection (dark cavity relative to surrounding road median)
    dark_thresh = r_median - max(1.0 * r_std, 22.0)
    dark_mask = (gray < dark_thresh).astype(np.uint8) * 255
    kernel_m = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
    cavity_clean = cv2.morphologyEx(dark_mask, cv2.MORPH_OPEN, kernel_m)
    cavity_clean = cv2.morphologyEx(cavity_clean, cv2.MORPH_CLOSE, kernel_m)
    contours, _ = cv2.findContours(cavity_clean, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    pothole_area = 0.0
    pothole_count = 0
    for cnt in contours:
        area = cv2.contourArea(cnt)
        perimeter = cv2.arcLength(cnt, True)
        if area >= (total_area * 0.005) and perimeter > 0:
            circularity = 4 * np.pi * area / (perimeter * perimeter)
            x, y, cw, ch = cv2.boundingRect(cnt)
            aspect_ratio = cw / float(ch + 1e-5)
            if circularity >= 0.12 and 0.25 <= aspect_ratio <= 4.0:
                pothole_count += 1
                pothole_area += area

    pothole_ratio = pothole_area / float(total_area)
    pothole_score = 0.0
    if pothole_count > 0 and pothole_ratio >= 0.005:
        raw_score = min(0.50 + pothole_ratio * 10.0, 0.94)
        crack_line_penalty = min(line_count * 0.008, 0.25) if line_count > 8 else 0.0
        pothole_score = max(raw_score - crack_line_penalty, 0.0)

    return {
        "is_road_like": is_road_like,
        "road_pixel_ratio": road_pixel_ratio,
        "roughness_ratio": roughness_ratio,
        "pothole_score": float(pothole_score),
        "pothole_ratio": float(pothole_ratio),
        "crack_score": float(crack_score),
        "crack_density": float(edge_density),
        "marking_score": float(marking_score),
        "mark_ratio": float(paint_ratio),
    }


def calculate_physical_severity(bgr_img, damage_type, eval_res=None):
    """
    Computes ROI-normalized physical severity for verified road damage:
    - Crops bottom 70% road ROI and segments asphalt/concrete road_mask so sky/trees/horizon
      do not inflate edge or cavity measurements.
    - Normalizes Pothole cavity area and Cracked Road coverage against road_mask area.
    - Uses cv2.distanceTransform on cleaned Black-Hat crack mask to measure physical crack width.
    Returns (severity, severity_score, estimated_size_cm, extra_metrics).
    """
    h_img, w_img = bgr_img.shape[:2]
    roi = bgr_img[int(h_img * 0.30):, :]
    if roi.size == 0:
        roi = bgr_img

    gray_roi = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    hsv_roi = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    ycc_roi = cv2.cvtColor(roi, cv2.COLOR_BGR2YCrCb)
    color_delta = np.max(roi, axis=2).astype(np.int16) - np.min(roi, axis=2).astype(np.int16)

    # Mask out human skin / feet pixels in the ROI so a foot/shoe in the corner does not inflate severity
    h_r = hsv_roi[:, :, 0].astype(np.float32)
    s_r = hsv_roi[:, :, 1].astype(np.float32)
    v_r = hsv_roi[:, :, 2].astype(np.float32)
    cr_r, cb_r = ycc_roi[:, :, 1], ycc_roi[:, :, 2]
    skin_roi = (
        (cr_r >= 133) & (cr_r <= 173) & (cb_r >= 77) & (cb_r <= 127) &
        (((h_r <= 20) | (h_r >= 165)) & (s_r >= 35) & (s_r <= 190) & (v_r >= 55) & (v_r <= 250))
    )

    road_mask = (hsv_roi[:, :, 1] < 80) & (gray_roi > 15) & (gray_roi < 210) & (color_delta < 45) & (~skin_roi)
    road_mask_area = int(np.count_nonzero(road_mask))
    if road_mask_area < (roi.shape[0] * roi.shape[1] * 0.05):
        road_mask = ~skin_roi
        road_mask_area = max(1, int(np.count_nonzero(road_mask)))

    extra_metrics = {}
    estimated_size_cm = 0.0

    if damage_type == "Pothole":
        road_vals = gray_roi[road_mask]
        r_med = float(np.median(road_vals))
        r_std = float(np.std(road_vals))
        dark_thresh = r_med - max(1.0 * r_std, 18.0)
        dark_mask = ((gray_roi < dark_thresh) & road_mask).astype(np.uint8)
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        cavity_open = cv2.morphologyEx(dark_mask, cv2.MORPH_OPEN, kernel)
        # Filter tiny gravel texture noise (< 25 px)
        cav_cnts, _ = cv2.findContours(cavity_open, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cavity = np.zeros_like(cavity_open)
        for cc in cav_cnts:
            if cv2.contourArea(cc) >= 25.0:
                cv2.drawContours(cavity, [cc], -1, 1, -1)
        cavity_road_ratio = float(np.count_nonzero(cavity)) / float(road_mask_area)
        estimated_size_cm = round(max(15.0, min(cavity_road_ratio * 320.0, 120.0)), 1)
        severity_score = round(min(100.0, max(10.0, cavity_road_ratio * 420.0)), 1)
        extra_metrics["cavity_road_ratio"] = round(cavity_road_ratio, 4)

        if cavity_road_ratio >= 0.14 or estimated_size_cm >= 50.0:
            severity = "High"
        elif cavity_road_ratio >= 0.05 or estimated_size_cm >= 25.0:
            severity = "Medium"
        else:
            severity = "Low"

    elif damage_type == "Cracked Road":
        kernel_bh = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
        blackhat = cv2.morphologyEx(gray_roi, cv2.MORPH_BLACKHAT, kernel_bh)
        crack_raw = ((blackhat > 30) & road_mask).astype(np.uint8)
        crack_open = cv2.morphologyEx(crack_raw, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))

        # Filter out tiny gravel texture noise (< 25 px contours) so coarse asphalt doesn't inflate size to 200 cm
        c_cnts, _ = cv2.findContours(crack_open, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        crack_clean = np.zeros_like(crack_open)
        for cc in c_cnts:
            if cv2.contourArea(cc) >= 25.0:
                cv2.drawContours(crack_clean, [cc], -1, 1, -1)

        crack_pixels = int(np.count_nonzero(crack_clean))
        crack_road_ratio = float(crack_pixels) / float(road_mask_area)

        if crack_pixels > 0:
            dist_map = cv2.distanceTransform(crack_clean, cv2.DIST_L2, 5)
            widths = dist_map[crack_clean > 0] * 2.0
            mean_crack_width_px = float(np.mean(widths))
            max_crack_width_px = float(np.max(widths))
        else:
            mean_crack_width_px = 0.0
            max_crack_width_px = 0.0

        estimated_size_cm = round(max(20.0, min(crack_road_ratio * 900.0 + max_crack_width_px * 3.0, 200.0)), 1)
        severity_score = round(min(100.0, max(10.0, crack_road_ratio * 450.0 + mean_crack_width_px * 7.5 + max_crack_width_px * 2.5)), 1)
        extra_metrics["crack_road_ratio"] = round(crack_road_ratio, 4)
        extra_metrics["mean_crack_width_px"] = round(mean_crack_width_px, 2)
        extra_metrics["max_crack_width_px"] = round(max_crack_width_px, 2)

        if max_crack_width_px >= 10.0 or mean_crack_width_px >= 4.5 or crack_road_ratio >= 0.08:
            severity = "High"
        elif max_crack_width_px >= 5.0 or mean_crack_width_px >= 2.5 or crack_road_ratio >= 0.03:
            severity = "Medium"
        else:
            severity = "Low"

    elif damage_type == "Broken Sign":
        blur = cv2.GaussianBlur(cv2.cvtColor(bgr_img, cv2.COLOR_BGR2GRAY), (5, 5), 0)
        edges = cv2.Canny(blur, 50, 150)
        lines = cv2.HoughLinesP(edges, 1, np.pi / 180, threshold=25, minLineLength=25, maxLineGap=6)
        tilted_lines = 0
        total_lines = 0 if lines is None else len(lines)
        if lines is not None:
            for l in lines:
                x1, y1, x2, y2 = l.flatten()[:4]
                ang = np.degrees(np.arctan2(abs(y2 - y1), abs(x2 - x1)))
                if 12.0 <= ang <= 78.0:
                    tilted_lines += 1
        tilt_ratio = (tilted_lines / float(total_lines)) if total_lines > 0 else 0.0
        estimated_size_cm = 75.0
        severity_score = round(min(100.0, max(20.0, tilt_ratio * 100.0 + total_lines * 0.8)), 1)
        if tilt_ratio >= 0.40 or total_lines >= 45:
            severity = "High"
        elif tilt_ratio >= 0.18 or total_lines >= 15:
            severity = "Medium"
        else:
            severity = "Low"

    else:  # Faded Lane Markings
        lab_roi = cv2.cvtColor(roi, cv2.COLOR_BGR2LAB)
        white_paint = (lab_roi[:, :, 0] > 165) & (hsv_roi[:, :, 1] < 45)
        yellow_paint = (hsv_roi[:, :, 0] >= 14) & (hsv_roi[:, :, 0] <= 38) & (hsv_roi[:, :, 1] >= 55) & (lab_roi[:, :, 0] > 100)
        paint_road_ratio = float(np.count_nonzero((white_paint | yellow_paint) & road_mask)) / float(road_mask_area)
        estimated_size_cm = round(max(30.0, (1.0 - min(paint_road_ratio * 10.0, 0.8)) * 150.0), 1)
        severity_score = round(min(100.0, max(15.0, (1.0 - min(paint_road_ratio * 15.0, 0.85)) * 100.0)), 1)
        extra_metrics["paint_road_ratio"] = round(paint_road_ratio, 4)
        if paint_road_ratio < 0.015:
            severity = "High"
        elif paint_road_ratio < 0.045:
            severity = "Medium"
        else:
            severity = "Low"

    return severity, severity_score, estimated_size_cm, extra_metrics


def validate_and_classify_road_damage(image_input):
    try:
        bgr_img = decode_image(image_input)
    except Exception as e:
        return {
            "is_road_damage": False,
            "damage_type": "None",
            "severity": "None",
            "confidence": 0.0,
            "rejection_reason": f"Could not decode photo: {str(e)}",
            "analysis_details": "Image decoding error.",
            "metrics": {}
        }

    max_dim = 640
    h, w = bgr_img.shape[:2]
    if max(h, w) > max_dim:
        scale = max_dim / max(h, w)
        bgr_img = cv2.resize(bgr_img, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)

    # Extract balanced composite embedding
    query_emb = extract_balanced_embedding(bgr_img)
    sign_similarity = 0.0
    top_damage_similarity = 0.0

    if feature_bank is not None and query_emb is not None:
        sims = np.dot(feature_bank["embeddings"], query_emb)
        labels = feature_bank["labels"]
        sign_mask = (labels == "Broken Sign")
        if np.any(sign_mask):
            sign_similarity = float(np.max(sims[sign_mask]))
        damage_mask = (labels != "Normal Road")
        if np.any(damage_mask):
            top_damage_similarity = float(np.max(sims[damage_mask]))

    # Stage 1: Deep Learning Non-Road Object Filtering
    # Strict (0.08 / 0.20) when image lacks granular road texture; relaxed (0.22 / 0.35) when road texture is present
    # so a shoe/hand in the corner of a real road damage photo does not cause false rejection.
    eval_res = evaluate_road_and_damage(bgr_img)
    dl_non_road, dl_label, dl_conf = check_deep_learning_non_road(bgr_img)
    dl_thresh_met = dl_non_road and (dl_conf >= 0.22 if eval_res["is_road_like"] else dl_conf >= 0.08)
    if dl_thresh_met and not (dl_conf < 0.45 and top_damage_similarity >= 0.70):
        reason_msg = f"Photo Rejected: Non-Road Object Detected ({dl_label.title()}). SafeRoad AI strictly requires photos of actual road surfaces (potholes, cracks, markings, signs)."
        return {
            "is_road_damage": False,
            "damage_type": "None",
            "severity": "None",
            "severity_score": 0.0,
            "confidence": 0.96,
            "reason": reason_msg,
            "rejection_reason": reason_msg,
            "analysis_details": "Image classified as non-road subject by object detector.",
            "metrics": {}
        }

    # Stage 2: Geometric & Scene Non-Road Filtering
    is_non_road, non_road_reason = is_obvious_non_road(bgr_img)
    if is_non_road and top_damage_similarity < 0.85:
        reason_msg = f"Photo Rejected: {non_road_reason}"
        return {
            "is_road_damage": False,
            "damage_type": "None",
            "severity": "None",
            "severity_score": 0.0,
            "confidence": 0.95,
            "reason": reason_msg,
            "rejection_reason": reason_msg,
            "analysis_details": "Image classified as non-road subject.",
            "metrics": {}
        }

    # Stage 3: Road Ground Plane & Roadside Infrastructure Validation
    # Checks for genuine road surface (asphalt, concrete, granular texture) or roadside framing
    
    # Asphalt surface: strict neutral gray, dark asphalt, or concrete
    color_delta = np.max(bgr_img, axis=2).astype(np.int16) - np.min(bgr_img, axis=2).astype(np.int16)
    gray_img = cv2.cvtColor(bgr_img, cv2.COLOR_BGR2GRAY)
    hsv_img = cv2.cvtColor(bgr_img, cv2.COLOR_BGR2HSV)
    asphalt_ground = (hsv_img[:, :, 1] < 75) & (gray_img > 15) & (gray_img < 200) & (color_delta < 40)
    roadside_veg = (hsv_img[:, :, 0] >= 30) & (hsv_img[:, :, 0] <= 90) & (hsv_img[:, :, 1] >= 35) & (gray_img > 25)
    total_ground_ratio = float(np.mean(asphalt_ground | roadside_veg))

    # Allow broken roadside sign match if sign similarity is strong
    sign_detected = (sign_similarity >= 0.72)
    has_road_context = eval_res["is_road_like"] or (total_ground_ratio >= 0.35) or sign_detected

    if not has_road_context:
        return {
            "is_road_damage": False,
            "damage_type": "None",
            "severity": "None",
            "confidence": 0.90,
            "rejection_reason": "No Road Surface Detected: The photo does not show a road, asphalt, or pavement surface. Please upload a clear photo of the road hazard.",
            "analysis_details": f"Road ground coverage: {round(total_ground_ratio*100, 1)}%. Visual texture is insufficient for roadway.",
            "metrics": {"asphalt_ratio": round(eval_res["road_pixel_ratio"], 3)}
        }

    # Stage 4: YOLOv8n-cls ONNX Classification (with RBF-SVM fallback) + Domain Disambiguation
    if yolo_sess is not None:
        probs_dict = predict_yolo_cls(bgr_img)
        _, domain_stats = extract_domain_features(bgr_img)
    elif road_classifier is not None:
        comb_feat, domain_stats = extract_combined_features(bgr_img)
        if comb_feat is None:
            raise RuntimeError("MobileNetV2 ONNX session is not initialized.")
        raw_probs = road_classifier.predict_proba([comb_feat])[0]
        probs_dict = {str(cls): float(p) for cls, p in zip(road_classifier.classes_, raw_probs)}
    else:
        raise RuntimeError("Neither road_yolo_cls.onnx nor road_classifier.pkl is loaded.")

    # Domain disambiguation (applies when model is uncertain or strong physical evidence disagrees):
    # 1) Large enclosed high-solidity basin -> boost Pothole over Cracked Road (handles leaf/debris-filled potholes)
    # 2) Localized lane paint patches -> support Faded Lane Markings over Cracked Road when YOLO is not >0.80 certain
    bh = domain_stats.get("bh_strong", 0.0)
    th = domain_stats.get("th_strong", 0.0)
    paint_ratio = domain_stats.get("paint_ratio", 0.0)
    paint_patch_ratio = domain_stats.get("paint_patch_ratio", 0.0)
    max_paint_blob_ratio = domain_stats.get("max_paint_blob_ratio", 0.0)
    basin_area = domain_stats.get("largest_basin_area_ratio", 0.0)
    basin_sol = domain_stats.get("basin_solidity", 0.0)

    if basin_area >= 0.08 and basin_sol >= 0.60 and probs_dict.get("Cracked Road", 0.0) < 0.85:
        shift = probs_dict.get("Cracked Road", 0.0) * 0.65
        probs_dict["Cracked Road"] = probs_dict.get("Cracked Road", 0.0) - shift
        probs_dict["Pothole"] = probs_dict.get("Pothole", 0.0) + shift

    has_localized_paint = (paint_patch_ratio >= 0.003) or (max_paint_blob_ratio >= 0.0015) or (eval_res.get("marking_score", 0.0) >= 0.30)
    if paint_ratio < 0.015 and not has_localized_paint and eval_res.get("pothole_score", 0.0) >= 0.45 and probs_dict.get("Faded Lane Markings", 0.0) < 0.75:
        shift = probs_dict.get("Faded Lane Markings", 0.0) * 0.65
        probs_dict["Faded Lane Markings"] = probs_dict.get("Faded Lane Markings", 0.0) - shift
        probs_dict["Pothole"] = probs_dict.get("Pothole", 0.0) + shift
    elif has_localized_paint and basin_area < 0.04 and th > bh * 1.15 and probs_dict.get("Cracked Road", 0.0) < 0.75:
        shift = probs_dict.get("Cracked Road", 0.0) * 0.60
        probs_dict["Cracked Road"] = probs_dict.get("Cracked Road", 0.0) - shift
        probs_dict["Faded Lane Markings"] = probs_dict.get("Faded Lane Markings", 0.0) + shift

    total_p = sum(probs_dict.values())
    if total_p > 0:
        probs_dict = {k: v / total_p for k, v in probs_dict.items()}

    normal_prob = probs_dict.get("Normal Road", 0.0)
    damage_probs = {k: v for k, v in probs_dict.items() if k != "Normal Road"}
    best_type = max(damage_probs, key=damage_probs.get)
    best_prob = damage_probs[best_type]

    if normal_prob >= 0.45 or normal_prob >= best_prob:
        reason_msg = "Undamaged Road Surface: Road pavement was detected, but no road damage was found. SafeRoad AI requires photos of damaged roads."
        return {
            "is_road_damage": False,
            "damage_type": "None",
            "severity": "None",
            "severity_score": 0.0,
            "confidence": round(normal_prob, 2),
            "reason": reason_msg,
            "rejection_reason": reason_msg,
            "analysis_details": f"Road pavement identified ({round(eval_res['road_pixel_ratio']*100)}% ground coverage), surface matches undamaged road prototype.",
            "metrics": {
                "asphalt_ratio": round(eval_res["road_pixel_ratio"], 3),
                "asphalt_pct": round(eval_res["road_pixel_ratio"] * 100, 1),
                "normal_similarity": round(normal_prob, 2)
            }
        }

    if best_prob < 0.50 or (feature_bank is not None and top_damage_similarity < 0.56):
        reason_msg = "No Road Damage Detected: The photo does not match any known road damage pattern (pothole, crack, faded marking, or broken sign). Please upload a clear photo of road damage."
        return {
            "is_road_damage": False,
            "damage_type": "None",
            "severity": "None",
            "severity_score": 0.0,
            "confidence": 0.88,
            "reason": reason_msg,
            "rejection_reason": reason_msg,
            "analysis_details": f"Classifier confidence ({round(best_prob, 2)}) is below the required threshold for verified road defects.",
            "metrics": {
                "asphalt_ratio": round(eval_res["road_pixel_ratio"], 3),
                "asphalt_pct": round(eval_res["road_pixel_ratio"] * 100, 1),
                "best_damage_score": round(best_prob, 2)
            }
        }

    # Physical defect guard for unseen road photos: reject clean/undamaged pavement with no defect evidence
    if top_damage_similarity < 0.85 and best_type != "Broken Sign":
        has_physical_defect = (
            eval_res.get("pothole_score", 0.0) >= 0.30
            or eval_res.get("crack_score", 0.0) >= 0.30
            or eval_res.get("marking_score", 0.0) >= 0.30
            or domain_stats.get("largest_basin_area_ratio", 0.0) >= 0.015
            or domain_stats.get("elongated_crack_ratio", 0.0) >= 0.002
            or domain_stats.get("paint_patch_ratio", 0.0) >= 0.002
        )
        if not has_physical_defect:
            reason_msg = "Undamaged Road Surface: Road pavement was detected, but no road damage was found. SafeRoad AI requires photos of damaged roads."
            return {
                "is_road_damage": False,
                "damage_type": "None",
                "severity": "None",
                "severity_score": 0.0,
                "confidence": 0.88,
                "reason": reason_msg,
                "rejection_reason": reason_msg,
                "analysis_details": "Road surface has no measurable pothole cavity, crack fissures, or lane paint markings.",
                "metrics": {
                    "asphalt_ratio": round(eval_res["road_pixel_ratio"], 3),
                    "asphalt_pct": round(eval_res["road_pixel_ratio"] * 100, 1),
                }
            }

    confidence = round(float(min(max(best_prob, 0.50), 0.99)), 2)
    score_map = probs_dict

    # ROI-normalized physical severity calculation
    severity, severity_score, estimated_size_cm, extra_metrics = calculate_physical_severity(bgr_img, best_type, eval_res)
    details_msg = f"Verified Road Damage: {best_type} ({severity} Severity, {round(confidence*100)}% Confidence). Calibrated SVM + ROI Physical Analysis."

    metrics_out = {
        "asphalt_ratio": round(eval_res["road_pixel_ratio"], 3),
        "asphalt_pct": round(eval_res["road_pixel_ratio"] * 100, 1),
        "estimated_size_cm": round(estimated_size_cm, 1),
        "pothole_score": round(score_map.get("Pothole", 0.0), 2),
        "crack_score": round(score_map.get("Cracked Road", 0.0), 2),
        "marking_score": round(score_map.get("Faded Lane Markings", 0.0), 2),
        "sign_score": round(score_map.get("Broken Sign", 0.0), 2),
    }
    metrics_out.update(extra_metrics)

    return {
        "is_road_damage": True,
        "damage_type": best_type,
        "severity": severity,
        "severity_score": severity_score,
        "confidence": confidence,
        "reason": details_msg,
        "rejection_reason": "",
        "analysis_details": details_msg,
        "metrics": metrics_out
    }
