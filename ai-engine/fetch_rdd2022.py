r"""
fetch_rdd2022.py - Downloads (or scans) the RDD2022 India subset from Figshare
and sorts clean single-class road images into ai-engine/dataset/.

Targets:
  - No <object> tags                        -> dataset/normal_road/ (up to 200)
  - <name> strictly in {"D00","D10","D20"}  -> dataset/cracked_road/ (up to 200)
  - <name> strictly {"D40"}                 -> dataset/pothole/ (up to 200)
"""

import os
import json
import hashlib
import shutil
import zipfile
import urllib.request
import xml.etree.ElementTree as ET
import cv2

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATASET_DIR = os.path.join(BASE_DIR, "dataset")
RAW_DIR = os.path.abspath(os.path.join(BASE_DIR, "..", "raw_downloads"))

FIGSHARE_DIRECT_URL = "https://figshare.com/ndownloader/files/38030910"
FIGSHARE_ARTICLE_API = "https://api.figshare.com/v2/articles/21431547"

CLASSES = ["pothole", "cracked_road", "broken_sign", "faded_lane_markings", "normal_road"]
MAX_IMPORT_PER_TARGET = 200
VALID_EXTS = {".jpg", ".jpeg", ".png"}


def md5_file(path):
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def collect_existing_hashes():
    seen = set()
    for cls in CLASSES:
        folder = os.path.join(DATASET_DIR, cls)
        os.makedirs(folder, exist_ok=True)
        for fname in os.listdir(folder):
            if os.path.splitext(fname)[1].lower() in VALID_EXTS:
                seen.add(md5_file(os.path.join(folder, fname)))
    return seen


def download_india_zip():
    os.makedirs(RAW_DIR, exist_ok=True)
    dest_zip = os.path.join(RAW_DIR, "India.zip")
    if os.path.exists(dest_zip) and os.path.getsize(dest_zip) > 1024 * 1024:
        print(f"[Download] Using existing {dest_zip}")
        return dest_zip

    # Try Figshare article API first to find exact India.zip file URL
    url_to_try = FIGSHARE_DIRECT_URL
    try:
        req = urllib.request.Request(FIGSHARE_ARTICLE_API, headers={"User-Agent": "SafeRoadAI/1.0"})
        with urllib.request.urlopen(req, timeout=15) as resp:
            meta = json.loads(resp.read().decode("utf-8"))
            for f_info in meta.get("files", []):
                name = f_info.get("name", "").lower()
                if "india" in name and name.endswith(".zip"):
                    url_to_try = f_info.get("download_url", url_to_try)
                    print(f"[Figshare] Found India archive: {f_info.get('name')} ({url_to_try})")
                    break
    except Exception as e:
        print(f"[Figshare] Article lookup skipped ({e}); trying direct URL {url_to_try}")

    try:
        print(f"[Download] Fetching {url_to_try} -> {dest_zip} ...")
        req = urllib.request.Request(url_to_try, headers={"User-Agent": "SafeRoadAI/1.0"})
        with urllib.request.urlopen(req, timeout=60) as resp, open(dest_zip, "wb") as out:
            shutil.copyfileobj(resp, out, length=1024 * 256)
        print(f"[Download] Saved {dest_zip} ({os.path.getsize(dest_zip)} bytes)")
        return dest_zip
    except Exception as e:
        print(f"[Warning] Network download failed or blocked: {e}")
        if os.path.exists(dest_zip) and os.path.getsize(dest_zip) < 1024:
            os.remove(dest_zip)
        return None


def extract_all_zips():
    for root, _, files in os.walk(RAW_DIR):
        for fname in files:
            if fname.lower().endswith(".zip"):
                zpath = os.path.join(root, fname)
                out_dir = os.path.join(root, "_extracted_" + os.path.splitext(fname)[0])
                if not os.path.exists(out_dir):
                    print(f"[Extract] {zpath} -> {out_dir}")
                    try:
                        with zipfile.ZipFile(zpath, "r") as zf:
                            zf.extractall(out_dir)
                    except Exception as e:
                        print(f"  [Warning] Could not extract {zpath}: {e}")


def find_voc_image(xml_path, xml_root):
    xml_dir = os.path.dirname(xml_path)
    stem = os.path.splitext(os.path.basename(xml_path))[0]
    candidates = []
    fn_tag = xml_root.find("filename")
    if fn_tag is not None and fn_tag.text:
        fn = fn_tag.text.strip()
        candidates.extend([
            os.path.join(xml_dir, fn),
            os.path.join(os.path.dirname(xml_dir), "images", fn),
            os.path.join(os.path.dirname(xml_dir), "JPEGImages", fn),
        ])
    for ext in (".jpg", ".jpeg", ".png"):
        candidates.extend([
            os.path.join(xml_dir, stem + ext),
            os.path.join(os.path.dirname(xml_dir), "images", stem + ext),
            os.path.join(os.path.dirname(xml_dir), "JPEGImages", stem + ext),
        ])
    for c in candidates:
        if os.path.isfile(c) and os.path.splitext(c)[1].lower() in VALID_EXTS:
            return c
    return None


def parse_and_sort_voc(seen_hashes):
    added = {"normal_road": 0, "cracked_road": 0, "pothole": 0}
    for root, _, files in os.walk(RAW_DIR):
        for fname in sorted(files):
            if not fname.lower().endswith(".xml"):
                continue
            if all(v >= MAX_IMPORT_PER_TARGET for v in added.values()):
                break
            xml_path = os.path.join(root, fname)
            try:
                xml_root = ET.parse(xml_path).getroot()
            except Exception:
                continue

            labels = {
                obj.find("name").text.strip()
                for obj in xml_root.findall("object")
                if obj.find("name") is not None and obj.find("name").text
            }

            if len(labels) == 0:
                target = "normal_road"
            elif labels.issubset({"D00", "D10", "D20"}):
                target = "cracked_road"
            elif labels == {"D40"}:
                target = "pothole"
            else:
                continue

            if added[target] >= MAX_IMPORT_PER_TARGET:
                continue

            img_path = find_voc_image(xml_path, xml_root)
            if not img_path:
                continue
            file_hash = md5_file(img_path)
            if file_hash in seen_hashes:
                continue
            if cv2.imread(img_path) is None:
                continue

            ext = os.path.splitext(img_path)[1].lower()
            dest_name = f"rdd_{file_hash[:8]}_{os.path.splitext(os.path.basename(img_path))[0]}{ext}"
            shutil.copy2(img_path, os.path.join(DATASET_DIR, target, dest_name))
            seen_hashes.add(file_hash)
            added[target] += 1

    print(f"[Sort] Imported from RDD2022 XMLs: {added}")


def print_dataset_summary():
    print("\n==================================================")
    print("            FINAL DATASET IMAGE COUNTS            ")
    print("==================================================")
    total = 0
    for cls in CLASSES:
        folder = os.path.join(DATASET_DIR, cls)
        cnt = len([f for f in os.listdir(folder) if os.path.splitext(f)[1].lower() in VALID_EXTS])
        total += cnt
        print(f"  * {cls:<22} : {cnt} images")
    print("--------------------------------------------------")
    print(f"  Total                    : {total} images")
    print("==================================================\n")


if __name__ == "__main__":
    os.makedirs(RAW_DIR, exist_ok=True)
    seen = collect_existing_hashes()
    download_india_zip()
    extract_all_zips()
    parse_and_sort_voc(seen)
    print_dataset_summary()
