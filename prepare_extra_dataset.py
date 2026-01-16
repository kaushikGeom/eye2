import os
from pathlib import Path

import numpy as np
from PIL import Image
import matplotlib.pyplot as plt

# --------- CONFIGURE THESE ---------
IMG_DIR = Path(r"C:\Users\Sumit\Desktop\eye2\data2\images_640")
GT_DIR  = Path(r"C:\Users\Sumit\Desktop\eye2\data2\gt_640")
# -----------------------------------


def load_pairs(img_dir: Path, gt_dir: Path):
    """
    Yields (img_path, gt_path) where both share the same stem.
    Only considers .png files.
    """
    img_paths = sorted(img_dir.glob("*.png"))
    gt_map = {p.stem: p for p in gt_dir.glob("*.png")}

    for img_path in img_paths:
        stem = img_path.stem
        gt_path = gt_map.get(stem, None)
        if gt_path is None:
            print(f"[WARN] No GT found for {img_path.name}")
            continue
        yield img_path, gt_path


def overlay_mask_on_image(img_np, mask_np, color=(1.0, 0.0, 0.0), alpha=0.5):
    """
    img_np:  [H,W,3] float in [0,1]
    mask_np: [H,W]   0/1 or 0..255
    """
    img = img_np.copy()
    if mask_np.max() > 1.0:
        mask = mask_np > 127
    else:
        mask = mask_np > 0.5

    for c in range(3):
        img[..., c] = np.where(
            mask,
            img[..., c] * (1 - alpha) + color[c] * alpha,
            img[..., c]
        )
    return np.clip(img, 0.0, 1.0)


def main():
    if not IMG_DIR.is_dir():
        print(f"[ERROR] Image dir not found: {IMG_DIR}")
        return
    if not GT_DIR.is_dir():
        print(f"[ERROR] GT dir not found: {GT_DIR}")
        return

    pairs = list(load_pairs(IMG_DIR, GT_DIR))
    print(f"Found {len(pairs)} image–GT pairs")

    if not pairs:
        return

    for idx, (img_path, gt_path) in enumerate(pairs, start=1):
        print(f"\n[{idx}/{len(pairs)}] {img_path.name}  +  {gt_path.name}")

        # --- load image and mask ---
        img = Image.open(img_path).convert("RGB")
        gt  = Image.open(gt_path).convert("L")

        img_np = np.array(img).astype(np.float32) / 255.0      # [H,W,3] in [0,1]
        gt_np  = np.array(gt).astype(np.float32)               # [H,W]

        overlay = overlay_mask_on_image(img_np, gt_np, color=(1.0, 0.0, 0.0), alpha=0.5)

        # --- plot: image | mask | overlay ---
        fig, axes = plt.subplots(1, 3, figsize=(12, 4))

        axes[0].imshow(img_np)
        axes[0].set_title("Resized image")
        axes[0].axis("off")

        axes[1].imshow(gt_np, cmap="gray")
        axes[1].set_title("Resized mask")
        axes[1].axis("off")

        axes[2].imshow(overlay)
        axes[2].set_title("Image + mask overlay")
        axes[2].axis("off")

        plt.tight_layout()
        plt.show()

        inp = input("Press Enter for next, or 'q' then Enter to quit: ").strip().lower()
        if inp == "q":
            break


if __name__ == "__main__":
    main()
