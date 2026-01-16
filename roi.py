import os
import glob
import cv2
import numpy as np
import matplotlib.pyplot as plt
from tqdm import tqdm

# --------- CONFIG ---------
IMG_DIR = r"C:\Users\Sumit\Desktop\eye2\data\all\images"
OUT_DIR = os.path.join(os.path.dirname(IMG_DIR), "roi_masks")
SHOW_FIRST_N = 10   # set 0 to disable display
# --------------------------

os.makedirs(OUT_DIR, exist_ok=True)

def largest_cc(binary01: np.ndarray) -> np.ndarray:
    """Keep only largest connected component in a binary 0/1 image."""
    num, labels, stats, _ = cv2.connectedComponentsWithStats(binary01.astype(np.uint8), connectivity=8)
    if num <= 1:
        return binary01
    # skip background (label 0)
    areas = stats[1:, cv2.CC_STAT_AREA]
    best = 1 + int(np.argmax(areas))
    return (labels == best).astype(np.uint8)

def fill_holes(binary01: np.ndarray) -> np.ndarray:
    """Fill holes in a binary 0/1 image using flood fill."""
    h, w = binary01.shape
    im = (binary01 * 255).astype(np.uint8)

    # Floodfill from border on inverted mask to find holes
    inv = cv2.bitwise_not(im)
    mask = np.zeros((h + 2, w + 2), np.uint8)
    ff = inv.copy()
    cv2.floodFill(ff, mask, (0, 0), 0)  # fill background
    holes = cv2.bitwise_not(ff)         # remaining are holes
    filled = cv2.bitwise_or(im, holes)
    return (filled > 0).astype(np.uint8)

def compute_roi_mask(img_bgr: np.ndarray) -> np.ndarray:
    """
    Compute a retina FOV/ROI mask from a fundus image.
    Returns uint8 mask in {0,1}.
    """
    # Use green channel (often best contrast for fundus)
    g = img_bgr[:, :, 1]

    # Blur to reduce noise
    g_blur = cv2.GaussianBlur(g, (0, 0), sigmaX=5, sigmaY=5)

    # Otsu threshold: separates dark background from retina region
    # We want retina = 1, background = 0
    _, thr = cv2.threshold(g_blur, 0, 1, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    roi = (thr > 0).astype(np.uint8)

    # Morphology to clean edges
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (21, 21))
    roi = cv2.morphologyEx(roi, cv2.MORPH_OPEN, k)
    roi = cv2.morphologyEx(roi, cv2.MORPH_CLOSE, k)

    # Keep largest connected component (the circular fundus)
    roi = largest_cc(roi)

    # Fill holes (specular highlights / optic disc regions can create holes)
    roi = fill_holes(roi)

    # Optional: slight erosion to be conservative (avoid including border artifacts)
    k2 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
    roi = cv2.erode(roi, k2, iterations=1)

    return roi.astype(np.uint8)

def overlay_mask(img_bgr: np.ndarray, mask01: np.ndarray) -> np.ndarray:
    """Create a simple overlay visualization."""
    img = img_bgr.copy()
    # tint outside-ROI darker for visibility
    outside = (mask01 == 0)
    img[outside] = (img[outside] * 0.25).astype(np.uint8)
    return img

exts = ("*.png", "*.jpg", "*.jpeg", "*.tif", "*.tiff", "*.bmp")
paths = []
for e in exts:
    paths.extend(glob.glob(os.path.join(IMG_DIR, e)))
paths = sorted(paths)

if not paths:
    raise FileNotFoundError(f"No images found in: {IMG_DIR}")

shown = 0
for p in tqdm(paths, desc="Computing ROI masks"):
    img_bgr = cv2.imread(p, cv2.IMREAD_COLOR)
    if img_bgr is None:
        continue

    roi = compute_roi_mask(img_bgr)  # {0,1}

    # Save as PNG (0/255) for easy viewing; still binary.
    base = os.path.splitext(os.path.basename(p))[0]
    out_path = os.path.join(OUT_DIR, base + "_roi.png")
    cv2.imwrite(out_path, (roi * 255).astype(np.uint8))

    if SHOW_FIRST_N > 0 and shown < SHOW_FIRST_N:
        shown += 1
        vis = overlay_mask(img_bgr, roi)

        # Show using matplotlib (RGB)
        img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
        vis_rgb = cv2.cvtColor(vis, cv2.COLOR_BGR2RGB)

        plt.figure(figsize=(12, 4))
        plt.subplot(1, 3, 1)
        plt.title("Original")
        plt.imshow(img_rgb)
        plt.axis("off")

        plt.subplot(1, 3, 2)
        plt.title("ROI mask")
        plt.imshow(roi, cmap="gray")
        plt.axis("off")

        plt.subplot(1, 3, 3)
        plt.title("Overlay (outside darkened)")
        plt.imshow(vis_rgb)
        plt.axis("off")

        plt.tight_layout()
        plt.show()

print(f"\nDone. Masks saved to: {OUT_DIR}")
