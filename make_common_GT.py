import os
from glob import glob

import numpy as np
from PIL import Image

# --- paths ---
img_dir       = r"C:\Users\Sumit\Desktop\eye2\data\retam3"      # not used directly (just for context)
gt_mars_dir   = r"C:\Users\Sumit\Desktop\eye2\data\gt_mars"
gt_tim_dir    = r"C:\Users\Sumit\Desktop\eye2\data\gt_tim"
gt_common_dir = r"C:\Users\Sumit\Desktop\eye2\data\gt_common"

os.makedirs(gt_common_dir, exist_ok=True)

# which extensions to look for
EXTS = ("*.png", "*.jpg", "*.jpeg", "*.bmp", "*.tif", "*.tiff")


def list_images(folder):
    paths = []
    for ext in EXTS:
        paths.extend(glob(os.path.join(folder, ext)))
    return sorted(paths)


def build_name_map(folder):
    """
    Returns a dict:
        basename -> full_path
    where basename is e.g. "image1.png"
    """
    paths = list_images(folder)
    name_map = {os.path.basename(p): p for p in paths}
    return name_map


def binarize_mask(arr, thresh: int = 128):
    """
    arr: HxW (uint8 or similar)
    Return binary mask with values 0 (background) or 255 (vessel).

    thresh: intensity threshold in [0,255]
        - pixels >= thresh -> 255 (white, vessel)
        - pixels <  thresh -> 0   (black, background)
    """
    arr = arr.astype(np.uint8)
    mask = (arr >= thresh).astype(np.uint8) * 255
    return mask


def main():
    mars_map = build_name_map(gt_mars_dir)
    tim_map  = build_name_map(gt_tim_dir)

    # use the intersection of filenames present in both GT folders
    common_names = sorted(set(mars_map.keys()) & set(tim_map.keys()))
    print(f"Found {len(common_names)} common mask files.")

    if not common_names:
        print("No matching filenames between gt_mars and gt_tim. Check your folders.")
        return

    for name in common_names:
        path_mars = mars_map[name]
        path_tim  = tim_map[name]

        # load as grayscale
        img_mars = Image.open(path_mars).convert("L")
        img_tim  = Image.open(path_tim).convert("L")

        arr_mars = np.array(img_mars)  # HxW
        arr_tim  = np.array(img_tim)   # HxW

        if arr_mars.shape != arr_tim.shape:
            print(f"WARNING: shape mismatch for {name}: "
                  f"mars {arr_mars.shape}, tim {arr_tim.shape}. Skipping.")
            continue

        # --- binarize both masks with a simple threshold ---
        bin_mars = binarize_mask(arr_mars, thresh=128)  # 0 or 255
        bin_tim  = binarize_mask(arr_tim,  thresh=128)  # 0 or 255

        # --- intersection: pixel is 255 only if both are 255 ---
        common = np.logical_and(bin_mars == 255, bin_tim == 255).astype(np.uint8) * 255

        # save to gt_common_dir with same filename
        out_path = os.path.join(gt_common_dir, name)
        out_img = Image.fromarray(common, mode="L")
        out_img.save(out_path)

        print(f"Saved common mask: {out_path}")

    print("Done.")


if __name__ == "__main__":
    main()
