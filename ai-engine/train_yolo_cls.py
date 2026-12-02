r"""
train_yolo_cls.py - Fine-tunes YOLOv8n-cls on e:\SafeRoadAI\ai-engine\dataset\
and exports the best checkpoint to e:\SafeRoadAI\ai-engine\road_yolo_cls.onnx.

Usage:
    .\venv\Scripts\python.exe train_yolo_cls.py
"""

import os
import json
import shutil
import random
from ultralytics import YOLO

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATASET_DIR = os.path.join(BASE_DIR, "dataset")
SPLIT_DIR = os.path.join(BASE_DIR, "_yolo_split")
OUTPUT_ONNX = os.path.join(BASE_DIR, "road_yolo_cls.onnx")
OUTPUT_CLASSES = os.path.join(BASE_DIR, "road_yolo_classes.json")

CLASSES = sorted([
    "pothole",
    "cracked_road",
    "broken_sign",
    "faded_lane_markings",
    "normal_road",
])
VALID_EXTS = {".jpg", ".jpeg", ".png", ".webp"}


def prepare_yolo_split(val_ratio=0.15, seed=42):
    if os.path.exists(SPLIT_DIR):
        shutil.rmtree(SPLIT_DIR)
    rng = random.Random(seed)

    for split in ("train", "val"):
        for cls in CLASSES:
            os.makedirs(os.path.join(SPLIT_DIR, split, cls), exist_ok=True)

    counts = {"train": 0, "val": 0}
    for cls in CLASSES:
        src_folder = os.path.join(DATASET_DIR, cls)
        if not os.path.isdir(src_folder):
            continue
        files = [
            f for f in sorted(os.listdir(src_folder))
            if os.path.splitext(f)[1].lower() in VALID_EXTS
        ]
        rng.shuffle(files)
        n_val = max(1, int(len(files) * val_ratio))
        val_files = set(files[:n_val])

        for fname in files:
            split = "val" if fname in val_files else "train"
            shutil.copy2(
                os.path.join(src_folder, fname),
                os.path.join(SPLIT_DIR, split, cls, fname),
            )
            counts[split] += 1

    print(f"[Split] Prepared YOLOv8-cls dataset: train={counts['train']}, val={counts['val']}")


def train_and_export():
    prepare_yolo_split()

    model = YOLO("yolov8n-cls.pt")
    results = model.train(
        data=SPLIT_DIR,
        epochs=30,
        imgsz=224,
        batch=16,
        project=os.path.join(BASE_DIR, "runs_yolo"),
        name="road_cls",
        exist_ok=True,
        verbose=True,
    )

    best_pt = os.path.join(BASE_DIR, "runs_yolo", "road_cls", "weights", "best.pt")
    if not os.path.exists(best_pt):
        best_pt = os.path.join(BASE_DIR, "runs_yolo", "road_cls", "weights", "last.pt")

    best_model = YOLO(best_pt)
    exported_path = best_model.export(format="onnx", imgsz=224)
    shutil.copy2(str(exported_path), OUTPUT_ONNX)

    # Save exact class index order from the trained model
    names_dict = best_model.names
    class_list = [names_dict[i] for i in sorted(names_dict.keys())]
    with open(OUTPUT_CLASSES, "w", encoding="utf-8") as f:
        json.dump(class_list, f, indent=2)

    if os.path.exists(SPLIT_DIR):
        shutil.rmtree(SPLIT_DIR)

    print("\n==================================================")
    print("      YOLOv8n-cls TRAINING & EXPORT COMPLETE      ")
    print("==================================================")
    print(f"Best Checkpoint : {best_pt}")
    print(f"Exported ONNX   : {OUTPUT_ONNX}")
    print(f"Class Order     : {class_list}")
    print("==================================================\n")


if __name__ == "__main__":
    train_and_export()
