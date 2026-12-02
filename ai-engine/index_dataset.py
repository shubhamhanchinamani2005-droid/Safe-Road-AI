r"""
index_dataset.py - Trains a calibrated RBF-SVM classifier (StandardScaler + SVC)
and builds a backward-compatible feature bank from all images in ai-engine/dataset/.

Uses horizontal-flip augmentation to double the effective dataset size and
extracts combined MobileNetV2 + bottom-70% ROI Black-Hat/Top-Hat domain features.

Run this script anytime you add new road damage photos to ai-engine/dataset/:
    .\venv\Scripts\python.exe index_dataset.py
r"""

import os
import pickle
import cv2
import numpy as np
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.model_selection import StratifiedKFold, cross_val_score

import road_detector

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATASET_DIR = os.path.join(BASE_DIR, "dataset")
OUTPUT_NPZ_PATH = os.path.join(BASE_DIR, "road_feature_bank.npz")
OUTPUT_PKL_PATH = os.path.join(BASE_DIR, "road_classifier.pkl")

CATEGORY_MAPPING = {
    "pothole": "Pothole",
    "cracked_road": "Cracked Road",
    "faded_lane_markings": "Faded Lane Markings",
    "broken_sign": "Broken Sign",
    "normal_road": "Normal Road"
}


def build_classifier_and_bank():
    if road_detector.ort_sess is None:
        raise RuntimeError("MobileNetV2 ONNX session failed to initialize.")

    all_svm_features = []
    all_svm_labels = []
    all_embeddings = []
    all_labels = []
    all_filenames = []
    category_counts = {}

    valid_exts = {".jpg", ".jpeg", ".png", ".webp"}

    for folder_name, label in CATEGORY_MAPPING.items():
        folder_path = os.path.join(DATASET_DIR, folder_name)
        if not os.path.exists(folder_path):
            continue

        count = 0
        for fname in sorted(os.listdir(folder_path)):
            ext = os.path.splitext(fname)[1].lower()
            if ext not in valid_exts:
                continue

            fpath = os.path.join(folder_path, fname)
            img = cv2.imread(fpath)
            if img is None:
                print(f"  [Warning] Could not read image: {fpath}")
                continue

            # Original image
            comb_orig, _ = road_detector.extract_combined_features(img)
            emb_orig = road_detector.extract_balanced_embedding(img)
            if comb_orig is None or emb_orig is None:
                continue

            all_svm_features.append(comb_orig)
            all_svm_labels.append(label)
            all_embeddings.append(emb_orig)
            all_labels.append(label)
            all_filenames.append(os.path.join(folder_name, fname))

            # Horizontal-flip augmentation to double effective dataset size
            flipped = cv2.flip(img, 1)
            comb_flip, _ = road_detector.extract_combined_features(flipped)
            if comb_flip is not None:
                all_svm_features.append(comb_flip)
                all_svm_labels.append(label)

            count += 1

        category_counts[label] = count

    if not all_svm_features:
        print("Error: No images found to index in dataset directory!")
        return

    X = np.array(all_svm_features, dtype=np.float32)
    y = np.array(all_svm_labels)

    pipeline = Pipeline([
        ("scaler", StandardScaler()),
        ("svc", SVC(
            kernel="rbf",
            C=3.0,
            gamma="scale",
            probability=True,
            class_weight="balanced",
            random_state=42
        ))
    ])

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    cv_scores = cross_val_score(pipeline, X, y, cv=skf, scoring="accuracy")

    pipeline.fit(X, y)
    with open(OUTPUT_PKL_PATH, "wb") as f:
        pickle.dump(pipeline, f)

    # Save backward-compatible feature bank
    embeddings_arr = np.array(all_embeddings, dtype=np.float32)
    labels_arr = np.array(all_labels)
    filenames_arr = np.array(all_filenames)
    np.savez_compressed(
        OUTPUT_NPZ_PATH,
        embeddings=embeddings_arr,
        labels=labels_arr,
        filenames=filenames_arr
    )

    print("\n==================================================")
    print("   ROAD DAMAGE CLASSIFIER & INDEXING COMPLETE     ")
    print("==================================================")
    print(f"Original Images      : {len(all_embeddings)}")
    print(f"Augmented Samples    : {len(X)} (2x with horizontal flip)")
    print(f"SVM Feature Dim      : {X.shape[1]}")
    print(f"5-Fold CV Accuracy   : {cv_scores.mean() * 100:.2f}% (+/- {cv_scores.std() * 100:.2f}%)")
    print(f"Saved Classifier     : {OUTPUT_PKL_PATH}")
    print(f"Saved Feature Bank   : {OUTPUT_NPZ_PATH}")
    print("--------------------------------------------------")
    print("Class Breakdown (original images):")
    for cat, cnt in category_counts.items():
        print(f"  * {cat:<22} : {cnt} images ({cnt * 2} augmented)")
    print("==================================================\n")


if __name__ == "__main__":
    build_classifier_and_bank()
