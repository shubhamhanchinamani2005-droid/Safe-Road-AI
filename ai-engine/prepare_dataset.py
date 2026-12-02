r"""
prepare_dataset.py - Auto-sorts downloaded road datasets (Pascal VOC XML / Kaggle folders),
deduplicates via MD5, caps classes at 250 images, and generates offline augmentations
until every class folder in ai-engine/dataset/ has at least 150 images.

Usage:
    .\venv\Scripts\python.exe prepare_dataset.py
"""

import os
import shutil
import hashlib
import zipfile
import random
import xml.etree.ElementTree as ET
import cv2
import numpy as np

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATASET_DIR = os.path.join(BASE_DIR, "dataset")
RAW_DOWNLOADS_DIR = os.path.abspath(os.path.join(BASE_DIR, "..", "raw_downloads"))

TARGET_CLASSES = [
    "pothole",
    "cracked_road",
    "broken_sign",
    "faded_lane_markings",
    "normal_road",
]

MAX_PER_CLASS = 250
MIN_PER_CLASS = 150
VALID_EXTS = {".jpg", ".jpeg", ".png"}

FOLDER_LABEL_MAP = {
    "crack": "cracked_road",
    "cracks": "cracked_road",
    "cracked": "cracked_road",
    "cracked_road": "cracked_road",
    "pothole": "pothole",
    "potholes": "pothole",
    "sign": "broken_sign",
    "signs": "broken_sign",
    "broken_sign": "broken_sign",
    "damaged_sign": "broken_sign",
    "lane": "faded_lane_markings",
    "lanes": "faded_lane_markings",
    "faded_lane": "faded_lane_markings",
    "faded_lane_markings": "faded_lane_markings",
    "lane_marking": "faded_lane_markings",
    "lane_markings": "faded_lane_markings",
    "normal": "normal_road",
    "normal_road": "normal_road",
    "good_road": "normal_road",
    "undamaged": "normal_road",
}


def md5_file(path):
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def ensure_dirs():
    for cls in TARGET_CLASSES:
        os.makedirs(os.path.join(DATASET_DIR, cls), exist_ok=True)


def list_class_images(cls):
    folder = os.path.join(DATASET_DIR, cls)
    return [
        f for f in sorted(os.listdir(folder))
        if os.path.splitext(f)[1].lower() in VALID_EXTS
    ]


def collect_existing_hashes():
    seen = set()
    counts = {}
    for cls in TARGET_CLASSES:
        imgs = list_class_images(cls)
        counts[cls] = len(imgs)
        for fname in imgs:
            fpath = os.path.join(DATASET_DIR, cls, fname)
            seen.add(md5_file(fpath))
    return seen, counts


def extract_zips(raw_dir):
    for root, _, files in os.walk(raw_dir):
        for fname in files:
            if fname.lower().endswith(".zip"):
                zpath = os.path.join(root, fname)
                extract_to = os.path.join(root, "_extracted_" + os.path.splitext(fname)[0])
                if not os.path.exists(extract_to):
                    print(f"[Zip] Extracting {zpath} -> {extract_to}")
                    try:
                        with zipfile.ZipFile(zpath, "r") as zf:
                            zf.extractall(extract_to)
                    except Exception as e:
                        print(f"  [Warning] Failed to extract {zpath}: {e}")


def find_voc_image(xml_path, root_elem):
    xml_dir = os.path.dirname(xml_path)
    stem = os.path.splitext(os.path.basename(xml_path))[0]
    candidates = []

    fn_tag = root_elem.find("filename")
    if fn_tag is not None and fn_tag.text:
        fn = fn_tag.text.strip()
        candidates.append(os.path.join(xml_dir, fn))
        candidates.append(os.path.join(os.path.dirname(xml_dir), "JPEGImages", fn))
        candidates.append(os.path.join(os.path.dirname(xml_dir), "images", fn))

    for ext in (".jpg", ".jpeg", ".png"):
        candidates.append(os.path.join(xml_dir, stem + ext))
        candidates.append(os.path.join(os.path.dirname(xml_dir), "JPEGImages", stem + ext))
        candidates.append(os.path.join(os.path.dirname(xml_dir), "images", stem + ext))

    for c in candidates:
        if os.path.isfile(c) and os.path.splitext(c)[1].lower() in VALID_EXTS:
            return c
    return None


def try_copy_image(src_path, target_cls, seen_hashes, counts, prefix="raw"):
    if counts[target_cls] >= MAX_PER_CLASS:
        return False
    file_hash = md5_file(src_path)
    if file_hash in seen_hashes:
        return False
    # Verify readable image
    img = cv2.imread(src_path)
    if img is None:
        return False

    ext = os.path.splitext(src_path)[1].lower()
    base = os.path.splitext(os.path.basename(src_path))[0]
    dest_name = f"{prefix}_{file_hash[:8]}_{base}{ext}"
    dest_path = os.path.join(DATASET_DIR, target_cls, dest_name)
    shutil.copy2(src_path, dest_path)

    seen_hashes.add(file_hash)
    counts[target_cls] += 1
    return True


def auto_sort_raw_downloads(seen_hashes, counts):
    if not os.path.exists(RAW_DOWNLOADS_DIR):
        print(f"[Info] '{RAW_DOWNLOADS_DIR}' not found — skipping raw download import.")
        return 0

    extract_zips(RAW_DOWNLOADS_DIR)
    imported = 0

    # 1. Pascal VOC XML annotations (e.g., RDD2022 India)
    for root, _, files in os.walk(RAW_DOWNLOADS_DIR):
        for fname in sorted(files):
            if not fname.lower().endswith(".xml"):
                continue
            xml_path = os.path.join(root, fname)
            try:
                tree = ET.parse(xml_path)
                xml_root = tree.getroot()
            except Exception:
                continue

            labels = {
                obj.find("name").text.strip()
                for obj in xml_root.findall("object")
                if obj.find("name") is not None and obj.find("name").text
            }
            if not labels:
                continue

            if labels.issubset({"D00", "D10", "D20"}):
                target_cls = "cracked_road"
            elif labels == {"D40"}:
                target_cls = "pothole"
            else:
                continue  # Skip mixed-damage or unrelated VOC classes

            img_path = find_voc_image(xml_path, xml_root)
            if img_path and try_copy_image(img_path, target_cls, seen_hashes, counts, prefix="voc"):
                imported += 1

    # 2. Pre-labeled Kaggle / class folders
    for root, _, files in os.walk(RAW_DOWNLOADS_DIR):
        folder_name = os.path.basename(root).strip().lower()
        target_cls = FOLDER_LABEL_MAP.get(folder_name)
        if not target_cls:
            continue
        for fname in sorted(files):
            if os.path.splitext(fname)[1].lower() not in VALID_EXTS:
                continue
            src_path = os.path.join(root, fname)
            if try_copy_image(src_path, target_cls, seen_hashes, counts, prefix="raw"):
                imported += 1

    print(f"[Import] Added {imported} unique images from raw_downloads.")
    return imported


def augment_image(img, rng):
    h, w = img.shape[:2]

    # 1. Brightness & contrast jitter (Indian sunlight / shadow variation)
    alpha = rng.uniform(0.82, 1.18)
    beta = rng.uniform(-20.0, 20.0)
    aug = np.clip(img.astype(np.float32) * alpha + beta, 0, 255).astype(np.uint8)

    # 2. Slight rotation (+/- 8 degrees)
    angle = rng.uniform(-8.0, 8.0)
    M = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), angle, 1.0)
    aug = cv2.warpAffine(aug, M, (w, h), borderMode=cv2.BORDER_REFLECT_101)

    # 3. Random crop / zoom (85% - 96% crop resized back)
    crop_scale = rng.uniform(0.85, 0.96)
    ch = max(16, int(h * crop_scale))
    cw = max(16, int(w * crop_scale))
    y0 = rng.randint(0, max(0, h - ch))
    x0 = rng.randint(0, max(0, w - cw))
    cropped = aug[y0:y0 + ch, x0:x0 + cw]
    aug = cv2.resize(cropped, (w, h), interpolation=cv2.INTER_LINEAR)

    return aug


def balance_underrepresented_classes(counts):
    rng = random.Random(42)
    generated_total = 0

    for cls in TARGET_CLASSES:
        if counts[cls] >= MIN_PER_CLASS:
            continue

        folder = os.path.join(DATASET_DIR, cls)
        all_imgs = list_class_images(cls)
        # Prefer original (non-_aug_) images as augmentation sources
        sources = [f for f in all_imgs if not f.startswith("_aug_")]
        if not sources:
            sources = all_imgs
        if not sources:
            print(f"  [Warning] No source images in {cls} to augment!")
            continue

        needed = MIN_PER_CLASS - counts[cls]
        aug_idx = 1
        created = 0
        while created < needed:
            src_name = sources[(aug_idx - 1) % len(sources)]
            src_path = os.path.join(folder, src_name)
            img = cv2.imread(src_path)
            if img is None:
                aug_idx += 1
                continue

            aug_img = augment_image(img, rng)
            stem = os.path.splitext(src_name)[0]
            out_name = f"_aug_{aug_idx:03d}_{stem}.jpg"
            out_path = os.path.join(folder, out_name)
            while os.path.exists(out_path):
                aug_idx += 1
                out_name = f"_aug_{aug_idx:03d}_{stem}.jpg"
                out_path = os.path.join(folder, out_name)

            cv2.imwrite(out_path, aug_img, [cv2.IMWRITE_JPEG_QUALITY, 92])
            counts[cls] += 1
            created += 1
            generated_total += 1
            aug_idx += 1

        print(f"[Augment] {cls:<22}: generated {created} augmented images -> {counts[cls]} total.")

    return generated_total


def main():
    ensure_dirs()
    seen_hashes, counts = collect_existing_hashes()
    auto_sort_raw_downloads(seen_hashes, counts)
    balance_underrepresented_classes(counts)

    print("\n==================================================")
    print("         DATASET PREPARATION & BALANCING          ")
    print("==================================================")
    print(f"{'Class Folder':<25} | {'Final Image Count':>17}")
    print("--------------------------------------------------")
    total = 0
    for cls in TARGET_CLASSES:
        cnt = len(list_class_images(cls))
        total += cnt
        print(f"{cls:<25} | {cnt:>17}")
    print("--------------------------------------------------")
    print(f"{'Total':<25} | {total:>17}")
    print("==================================================\n")


if __name__ == "__main__":
    main()
