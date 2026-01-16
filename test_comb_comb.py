import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
os.environ["CUDA_VISIBLE_DEVICES"] = "0"  # change if needed

import numpy as np
import matplotlib.pyplot as plt
import cv2
from glob import glob

import torch
from torch.utils.data import DataLoader
from torchvision.io import read_image

from utils import (
    RealEyeDataset,
    dice_score,
    UNet2,
    Unet2_e,
    center_crop_batch,   # <-- was missing
)

# -------------------
# Pick dataset
# -------------------
ours = "ours"   # "e:extra", "a:all", "o:0urs"

if ours == "ours":
    IMG_DIR = r"C:\Users\Sumit\Desktop\eye2\data\test\images"
    GT_DIR  = r"C:\Users\Sumit\Desktop\eye2\data\test\gt_tim"
    VISUAL_IMG_DIR = r"C:\Users\Sumit\Desktop\eye2\data\test\images"

elif ours == "public":
    IMG_DIR = r"C:\Users\Sumit\Desktop\eye2\data2\test\images"
    GT_DIR  = r"C:\Users\Sumit\Desktop\eye2\data2\test\gt"
    VISUAL_IMG_DIR = r"C:\Users\Sumit\Desktop\eye2\data2\test\images"

else:  # ours == "e"
    IMG_DIR = r"C:\Users\Sumit\Desktop\eye2\data3\test\images"
    GT_DIR  = r"C:\Users\Sumit\Desktop\eye2\data3\test\gt"
    VISUAL_IMG_DIR = r"C:\Users\Sumit\Desktop\eye2\data3\test\images"


# -------------------
# Model
# -------------------
MODEL_DIR = "models_seg"
MODEL_NAME = "comb_best.pt"   # or "comb_last.pt"
MODEL_PATH = os.path.join(MODEL_DIR, MODEL_NAME)

# Match your training crop for fair comparison.
# If you want NO cropping, set crop_size = None
crop_size =None# (512, 512)

NUM_SHOW = 10  # set 0 to disable visualization

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using device:", device)


# -------------------
# Helper: overlay
# -------------------
def overlay_mask_on_img(img_np, mask_np, color=(0.0, 0.0, 1.0), alpha=0.5):
    out = img_np.copy()
    m = mask_np > 0.5
    for c in range(3):
        out[..., c] = np.where(m, out[..., c] * (1 - alpha) + color[c] * alpha, out[..., c])
    return np.clip(out, 0.0, 1.0)


def _load_model_weights(model, model_path, device):
    ckpt = torch.load(model_path, map_location=device)
    state_dict = ckpt["model_state"] if isinstance(ckpt, dict) and "model_state" in ckpt else ckpt
    model.load_state_dict(state_dict)
    return model


def _list_image_paths(folder):
    exts = ("*.png", "*.jpg", "*.jpeg", "*.bmp", "*.tif", "*.tiff")
    paths = []
    for ext in exts:
        paths.extend(glob(os.path.join(folder, ext)))
    return sorted(paths)


# -------------------
# MAIN
# -------------------
if __name__ == "__main__":
    if not os.path.isdir(IMG_DIR):
        raise FileNotFoundError(f"Missing IMG_DIR: {IMG_DIR}")
    if not os.path.isdir(GT_DIR):
        raise FileNotFoundError(f"Missing GT_DIR: {GT_DIR}")
    if not os.path.isfile(MODEL_PATH):
        raise FileNotFoundError(f"Missing MODEL_PATH: {MODEL_PATH}")

    print("Test images:", IMG_DIR)
    print("Test GT    :", GT_DIR)
    print("Visual dir :", VISUAL_IMG_DIR)
    print("Model path :", MODEL_PATH)

    # ---- Dataset: NO AUG ----
    test_dataset = RealEyeDataset(
        img_dir=IMG_DIR,
        mask_dir=GT_DIR,
        augment=False,
        target_size=(640, 640),
        resize_to_target=True,
        dilation_ks=0,
        erosion_ks=0,
        blur_prob=0.0,
        noise_prob=0.0,
        drive_style_aug=False,
        drive_intensity_bias=False,
    )

    test_loader = DataLoader(test_dataset, batch_size=1, shuffle=False, num_workers=0)

    # For visualization: original file paths
    img_paths = _list_image_paths(VISUAL_IMG_DIR)

    # ---- Model ----
    #model = UNet2(in_channels=3, out_channels=1).to(device)
    model = Unet2_e(in_channels=3, out_channels=1, base_ch=32, bilinear=True, norm="bn").to(device)
  
    model = _load_model_weights(model, MODEL_PATH, device)
    model.eval()

    dices = []

    with torch.inference_mode():
        for i, (img, mask) in enumerate(test_loader):
            img = img.to(device)
            mask = mask.to(device)

            # optional crop (match training)
            if crop_size is not None:
                img, mask = center_crop_batch(img, mask, crop_size=crop_size)

            logits = model(img)
            probs = torch.sigmoid(logits)
            preds = (probs > 0.5).float()

            d = float(dice_score(preds, mask).item())
            dices.append(d)

            # ---- Visualization ----
            if NUM_SHOW > 0 and i < NUM_SHOW:
                # load original RGB for display
                if i < len(img_paths):
                    orig = read_image(img_paths[i]).float() / 255.0  # [C,H,W]
                    if orig.shape[0] == 1:
                        orig = orig.repeat(3, 1, 1)
                    elif orig.shape[0] > 3:
                        orig = orig[:3]
                    orig_np = orig.permute(1, 2, 0).cpu().numpy()
                else:
                    tmp = img[0].detach().cpu().numpy()
                    orig_np = np.transpose(tmp, (1, 2, 0))

                orig_np = np.clip(orig_np, 0.0, 1.0)

                gt_np = mask[0, 0].detach().cpu().numpy()
                pr_np = preds[0, 0].detach().cpu().numpy()

                H, W, _ = orig_np.shape
                if gt_np.shape != (H, W):
                    gt_np = cv2.resize(gt_np.astype(np.float32), (W, H), interpolation=cv2.INTER_NEAREST)
                    pr_np = cv2.resize(pr_np.astype(np.float32), (W, H), interpolation=cv2.INTER_NEAREST)

                gt_overlay = overlay_mask_on_img(orig_np, gt_np, alpha=0.5)
                pr_overlay = overlay_mask_on_img(orig_np, pr_np, alpha=0.5)

                fig, ax = plt.subplots(1, 3, figsize=(12, 4))
                ax[0].imshow(orig_np); ax[0].set_title(f"Original idx {i}"); ax[0].axis("off")
                ax[1].imshow(gt_overlay); ax[1].set_title("GT overlay"); ax[1].axis("off")
                ax[2].imshow(pr_overlay); ax[2].set_title(f"Pred overlay\nDice={d:.3f}"); ax[2].axis("off")
                plt.tight_layout()
                plt.show()

    if len(dices) == 0:
        print("No test samples found.")
    else:
        mean_d = float(np.mean(dices))
        print(f"\nTEST Dice mean: {mean_d:.4f}")
        print(f"TEST Dice min : {float(np.min(dices)):.4f}")
        print(f"TEST Dice max : {float(np.max(dices)):.4f}")
