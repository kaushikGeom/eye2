import os
from pathlib import Path

import numpy as np
from PIL import Image
from sklearn.decomposition import PCA

# --------------------
# CONFIG
# --------------------
# <<< CHANGE THIS TO YOUR SOURCE FOLDER >>>
# e.g.
# SRC_DIR = r"C:\Users\Sumit\Desktop\eye2\data2\train\images_norm"
SRC_DIR = r"C:\Users\Sumit\Desktop\eye2\data\train\images_norm"

# New folder where PCA-images will be stored
#DST_DIR = os.path.join(SRC_DIR, "..", "images_pca")
DST_DIR=r"C:\Users\Sumit\Desktop\eye2\data\train\images_pca1"
print(DST_DIR)
# Allowed image extensions
IMG_EXTS = [".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"]


def list_images(folder):
    folder = Path(folder)
    paths = []
    for ext in IMG_EXTS:
        paths.extend(folder.glob(f"*{ext}"))
        paths.extend(folder.glob(f"*{ext.upper()}"))
    return sorted(set(paths))


def pca_rgb_image(img: np.ndarray) -> np.ndarray:
    """
    img: [H, W, 3], uint8 or float
    Returns:
        pca_img: [H, W, 3], uint8, where channel 0/1/2 = PC1/PC2/PC3 (min-max scaled to 0-255)
    """
    h, w, c = img.shape
    assert c == 3, f"Expected 3 channels, got {c}"

    # convert to float64 for stability
    X = img.reshape(-1, 3).astype(np.float64)  # [N,3], N = H*W

    # subtract mean per-channel
    X_mean = X.mean(axis=0, keepdims=True)
    X_centered = X - X_mean

    # PCA on the 3 color channels
    pca = PCA(n_components=3)
    pcs = pca.fit_transform(X_centered)  # [N,3]

    # For visualization, scale each component independently to [0,255]
    pcs_scaled = np.zeros_like(pcs)
    for k in range(3):
        comp = pcs[:, 0]
        comp_min = comp.min()
        comp_max = comp.max()
        if comp_max > comp_min:
            comp_norm = (comp - comp_min) / (comp_max - comp_min)
        else:
            comp_norm = np.zeros_like(comp)
        pcs_scaled[:, k] = comp_norm * 255.0

    pca_img = pcs_scaled.reshape(h, w, 3).astype(np.uint8)
    return pca_img


def process_image(in_path: Path, out_dir: Path):
    # load image
    img = Image.open(in_path).convert("RGB")
    img_np = np.array(img)  # [H,W,3]

    # PCA → 3-channel PCA image
    pca_np = pca_rgb_image(img_np)

    # save
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / (in_path.stem + ".png")
    Image.fromarray(pca_np).save(out_path)

    return out_path


def main():
    src_dir = Path(SRC_DIR)
    dst_dir = Path(DST_DIR)

    print(f"Source dir: {src_dir}")
    print(f"Dest   dir: {dst_dir}")

    img_paths = list_images(src_dir)
    print(f"Found {len(img_paths)} images.")

    if not img_paths:
        print("No images found. Check SRC_DIR and extensions.")
        return

    for i, p in enumerate(img_paths, 1):
        out_p = process_image(p, dst_dir)
        print(f"[{i}/{len(img_paths)}] {p.name} -> {out_p.name}")

    print("\nDone. PCA images saved in:", dst_dir)


if __name__ == "__main__":
    main()
