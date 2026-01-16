import os
from glob import glob

import cv2
import numpy as np

# -------------------
# CONFIG
# -------------------
# Source folder with original RGB images
SRC_DIR = r"C:\Users\Sumit\Desktop\eye2\data2\train\images"

# Destination folder for hybrid images
DST_DIR = r"C:\Users\Sumit\Desktop\eye2\data2\train\images_hybrid"

os.makedirs(DST_DIR, exist_ok=True)

# File extensions to process
EXTS = ("*.png", "*.jpg", "*.jpeg", "*.bmp", "*.tif", "*.tiff")


def list_images(folder):
    paths = []
    for ext in EXTS:
        paths.extend(glob(os.path.join(folder, ext)))
    return sorted(paths)


def make_hybrid_from_rgb(img_bgr):
    """
    Input:  img_bgr – uint8, shape [H,W,3], BGR (from cv2.imread)
    Output: hybrid_rgb – uint8, shape [H,W,3], RGB
        ch0 = green
        ch1 = CLAHE(green)
        ch2 = vessel-enhanced green (top-hat)
    Background is forced to black using a simple mask.
    """
    # BGR -> RGB
    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)

    # float [0,1]
    img_f = img_rgb.astype(np.float32) / 255.0

    # --- Green channel ---
    green = img_f[..., 1]  # [H,W] in [0,1]
    g_u8 = (green * 255).astype(np.uint8)

    # --- Foreground mask to keep background black ---
    # anything very dark in green is treated as background
    fg_mask = (g_u8 > 5).astype(np.float32)  # [H,W], {0,1}

    # --- CLAHE on green ---
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    green_clahe_u8 = clahe.apply(g_u8)
    green_clahe = green_clahe_u8.astype(np.float32) / 255.0

    # --- Vessel enhancement: top-hat on green ---
    # You can tweak kernel size; larger picks thicker structures
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
    tophat = cv2.morphologyEx(g_u8, cv2.MORPH_TOPHAT, kernel)
    # normalize to [0,1]
    tophat_norm = cv2.normalize(tophat, None, 0, 255, cv2.NORM_MINMAX)
    vessel = tophat_norm.astype(np.float32) / 255.0

    # --- Apply foreground mask to keep background dark ---
    green       = green       * fg_mask
    green_clahe = green_clahe * fg_mask
    vessel      = vessel      * fg_mask

    # --- Stack into 3-channel hybrid (RGB order) ---
    hybrid = np.stack([green, green_clahe, vessel], axis=-1)  # [H,W,3]
    hybrid = np.clip(hybrid, 0.0, 1.0)
    hybrid_u8 = (hybrid * 255).astype(np.uint8)

    return hybrid_u8  # RGB


def main():
    img_paths = list_images(SRC_DIR)
    if not img_paths:
        raise FileNotFoundError(f"No images found in {SRC_DIR}")

    print(f"Found {len(img_paths)} images in {SRC_DIR}")
    print(f"Saving hybrid images to {DST_DIR}")

    for i, src_path in enumerate(img_paths):
        try:
            img_bgr = cv2.imread(src_path, cv2.IMREAD_COLOR)
            if img_bgr is None:
                print(f"[WARN] Could not read image: {src_path}")
                continue

            hybrid_rgb = make_hybrid_from_rgb(img_bgr)

            # Save with same filename in DST_DIR
            fname = os.path.basename(src_path)
            dst_path = os.path.join(DST_DIR, fname)

            # Convert back to BGR for cv2.imwrite
            hybrid_bgr = cv2.cvtColor(hybrid_rgb, cv2.COLOR_RGB2BGR)
            cv2.imwrite(dst_path, hybrid_bgr)

            if (i + 1) % 20 == 0:
                print(f"Processed {i + 1}/{len(img_paths)} images...")

        except Exception as e:
            print(f"[ERROR] Failed on {src_path}: {e}")

    print("Done.")


if __name__ == "__main__":
    main()
