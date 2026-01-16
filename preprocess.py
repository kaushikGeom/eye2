import os
from pathlib import Path

import cv2
import numpy as np

# ------------------------
# CONFIG
# ------------------------
BASE_DIR = Path(r"C:\Users\Sumit\Desktop\eye2\data")

TRAIN_IMG_DIR = BASE_DIR / "train" / "images"
TEST_IMG_DIR  = BASE_DIR / "test"  / "images"

# where to save normalized images
TRAIN_OUT_DIR = BASE_DIR / "train" / "images_norm"
TEST_OUT_DIR  = BASE_DIR / "test"  / "images_norm"

# allowed extensions
EXTS = [".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"]

# ------------------------
# Functions
# ------------------------

def apply_clahe_bgr(img_bgr):
    """
    Apply CLAHE to the L channel in LAB space.
    img_bgr: uint8 BGR image (OpenCV default)
    """
    lab = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2LAB)
    L, A, B = cv2.split(lab)

    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    L_clahe = clahe.apply(L)

    lab_clahe = cv2.merge((L_clahe, A, B))
    bgr_clahe = cv2.cvtColor(lab_clahe, cv2.COLOR_LAB2BGR)
    return bgr_clahe


def normalize_per_image_mean_std(img_bgr):
    """
    img_bgr: uint8 BGR, shape [H,W,3]
    1) convert to float [0,1]
    2) subtract mean, divide std
    3) rescale to [0,1] using min-max
    4) return uint8 [0,255]
    """
    img = img_bgr.astype(np.float32) / 255.0

    mean = img.mean()
    std  = img.std()

    # avoid division by zero
    img_norm = (img - mean) / (std + 1e-8)

    # rescale to [0,1] using min-max after normalization
    min_val = img_norm.min()
    max_val = img_norm.max()
    img_rescaled = (img_norm - min_val) / (max_val - min_val + 1e-8)

    img_uint8 = (img_rescaled * 255.0).clip(0, 255).astype(np.uint8)
    return img_uint8


def process_folder(src_dir: Path, dst_dir: Path):
    dst_dir.mkdir(parents=True, exist_ok=True)

    img_paths = [p for p in src_dir.iterdir() if p.suffix.lower() in EXTS]
    img_paths = sorted(img_paths)

    print(f"\nProcessing folder: {src_dir}")
    print(f"Found {len(img_paths)} images")

    for i, img_path in enumerate(img_paths, 1):
        img = cv2.imread(str(img_path), cv2.IMREAD_COLOR)
        if img is None:
            print(f"[WARN] Could not read image: {img_path}")
            continue

        # 1) CLAHE
        img_clahe = apply_clahe_bgr(img)

        # 2) Per-image mean/std normalization
        img_out = normalize_per_image_mean_std(img_clahe)

        # keep same filename & extension
        out_path = dst_dir / img_path.name
        cv2.imwrite(str(out_path), img_out)

        print(f"[{i}/{len(img_paths)}] Saved: {out_path}")

    print(f"Done folder: {src_dir} -> {dst_dir}")


def main():
    process_folder(TRAIN_IMG_DIR, TRAIN_OUT_DIR)
    process_folder(TEST_IMG_DIR,  TEST_OUT_DIR)


if __name__ == "__main__":
    main()
