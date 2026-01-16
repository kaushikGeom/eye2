import os
from glob import glob
import shutil
import random
import math

# -------------------------
# CONFIG
# -------------------------
BASE_IMG_DIR = r"C:\Users\Sumit\Desktop\eye2\data4_poenix\images"
BASE_GT_DIR  = r"C:\Users\Sumit\Desktop\eye2\data4_poenix\gt_tim"


OUT_ROOT = r"C:\Users\Sumit\Desktop\eye2\data4_poenix\cv4_tim"  # will create fold0..fold3 here
N_FOLDS = 4
TEST_FRAC = 0.10   # 10% test, 90% train

os.makedirs(OUT_ROOT, exist_ok=True)

# -------------------------
# Collect all images
# -------------------------
EXTS = ("*.png", "*.jpg", "*.jpeg", "*.bmp", "*.tif", "*.tiff")

def list_images(folder):
    paths = []
    for ext in EXTS:
        paths.extend(glob(os.path.join(folder, ext)))
    return sorted(paths)

img_paths = list_images(BASE_IMG_DIR)
if not img_paths:
    raise FileNotFoundError(f"No images found in {BASE_IMG_DIR}")

# Assume GT has same filenames as images
def img_to_gt(img_path):
    name = os.path.basename(img_path)
    gt_path = os.path.join(BASE_GT_DIR, name)
    if not os.path.isfile(gt_path):
        raise FileNotFoundError(f"GT not found for image: {img_path} → {gt_path}")
    return gt_path

pairs = [(img_p, img_to_gt(img_p)) for img_p in img_paths]
N = len(pairs)
print(f"Found {N} image/mask pairs.")

# Number of test samples per fold
n_test = max(1, int(round(TEST_FRAC * N)))
print(f"Each fold will have {n_test} test samples and {N - n_test} train samples.")

# -------------------------
# Create 4 independent 90/10 splits
# -------------------------
base_seed = 42

for fold_idx in range(N_FOLDS):
    print(f"\n=== Creating fold {fold_idx} ===")

    # Make deterministic but different shuffles per fold
    rng = random.Random(base_seed + fold_idx)
    indices = list(range(N))
    rng.shuffle(indices)

    test_indices = indices[:n_test]
    train_indices = indices[n_test:]

    test_pairs = [pairs[i] for i in test_indices]
    train_pairs = [pairs[i] for i in train_indices]

    print(f"  Train: {len(train_pairs)}  |  Test: {len(test_pairs)}")

    # Create folder structure
    fold_root      = os.path.join(OUT_ROOT, f"fold{fold_idx}")
    train_img_dir  = os.path.join(fold_root, "train", "images")
    train_gt_dir   = os.path.join(fold_root, "train", "gt")
    test_img_dir   = os.path.join(fold_root, "test", "images")
    test_gt_dir    = os.path.join(fold_root, "test", "gt")

    os.makedirs(train_img_dir, exist_ok=True)
    os.makedirs(train_gt_dir,  exist_ok=True)
    os.makedirs(test_img_dir,  exist_ok=True)
    os.makedirs(test_gt_dir,   exist_ok=True)

    # Copy train files
    for img_p, gt_p in train_pairs:
        name = os.path.basename(img_p)
        shutil.copy2(img_p, os.path.join(train_img_dir, name))
        shutil.copy2(gt_p,  os.path.join(train_gt_dir,  name))

    # Copy test files
    for img_p, gt_p in test_pairs:
        name = os.path.basename(img_p)
        shutil.copy2(img_p, os.path.join(test_img_dir, name))
        shutil.copy2(gt_p,  os.path.join(test_gt_dir,  name))

print("\nDone. 4 independent 90/10 train/test splits created in:", OUT_ROOT)
