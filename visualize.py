import os
from glob import glob

import numpy as np
from PIL import Image
import matplotlib.pyplot as plt

# --- paths ---
img_dir          = r"C:\Users\Sumit\Desktop\eye2\data\retcam3"
gt_mars_bin_dir  = r"C:\Users\Sumit\Desktop\eye2\data\gt_mars_bin"
gt_tim_bin_dir   = r"C:\Users\Sumit\Desktop\eye2\data\gt_tim_bin"
gt_common_bin_dir = r"C:\Users\Sumit\Desktop\eye2\data\gt_common_bin"

EXTS = ("*.png", "*.jpg", "*.jpeg", "*.bmp", "*.tif", "*.tiff")


def list_images(folder):
    paths = []
    for ext in EXTS:
        paths.extend(glob(os.path.join(folder, ext)))
    return sorted(paths)


def build_name_map(folder):
    """
    basename -> full_path
    """
    paths = list_images(folder)
    return {os.path.basename(p): p for p in paths}


def main():
    img_paths = list_images(img_dir)
    if not img_paths:
        print(f"No images found in {img_dir}")
        return

    mars_map   = build_name_map(gt_mars_bin_dir)
    tim_map    = build_name_map(gt_tim_bin_dir)
    common_map = build_name_map(gt_common_bin_dir)

    print(f"Found {len(img_paths)} images in retam3.")
    print(f"Mars bin masks:   {len(mars_map)}")
    print(f"Tim bin masks:    {len(tim_map)}")
    print(f"Common bin masks: {len(common_map)}")

    # show a few examples
    num_to_show = 5

    for img_path in img_paths[:num_to_show]:
        name = os.path.basename(img_path)

        if name not in mars_map or name not in tim_map or name not in common_map:
            print(f"Skipping {name}: not present in all 3 mask folders.")
            continue

        # load original image (RGB)
        img = Image.open(img_path).convert("RGB")
        img_np = np.array(img)

        # load masks as grayscale
        mars = Image.open(mars_map[name]).convert("L")
        tim = Image.open(tim_map[name]).convert("L")
        common = Image.open(common_map[name]).convert("L")

        mars_np = np.array(mars)
        tim_np = np.array(tim)
        common_np = np.array(common)

        # plot
        plt.figure(figsize=(12, 6))
        plt.suptitle(name, fontsize=12)

        plt.subplot(2, 2, 1)
        plt.title("Original")
        plt.imshow(img_np)
        plt.axis("off")

        plt.subplot(2, 2, 2)
        plt.title("GT Mars (bin)")
        plt.imshow(mars_np, cmap="gray")
        plt.axis("off")

        plt.subplot(2, 2, 3)
        plt.title("GT Tim (bin)")
        plt.imshow(tim_np, cmap="gray")
        plt.axis("off")

        plt.subplot(2, 2, 4)
        plt.title("GT Common (bin)")
        plt.imshow(common_np, cmap="gray")
        plt.axis("off")

        plt.tight_layout(rect=[0, 0, 1, 0.96])
        plt.show()


if __name__ == "__main__":
    main()
