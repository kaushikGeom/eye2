import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
os.environ["CUDA_VISIBLE_DEVICES"] = "0"   # change if needed

from glob import glob
import numpy as np
import matplotlib.pyplot as plt

import torch
from torch.utils.data import Dataset, DataLoader

from torchvision.io import read_image

from utils import UNet2, dice_score    # uses same UNet + dice_score as training


# -------------------
# Paths  (Windows – TEST SPLIT)
# -------------------

# Children test data (your new split)
IMG_DIR = r"C:\Users\Sumit\Desktop\eye2\data\test\images_hybrid"

# choose ONE GT dir (default: TIM, since finetuning used gt_tim)
GT_DIR  = r"C:\Users\Sumit\Desktop\eye2\data\test\gt_tim"
# If you want Mars instead, comment above and uncomment:
#GT_DIR  = r"C:\Users\Sumit\Desktop\eye2\data\test\gt_mars"

MODEL_DIR = "models_seg"

# three models: finetuned extra, mars, tim
FINETUNED_MODEL_PATH = os.path.join(MODEL_DIR, "finetuned_2extra_atten_hybrid_best_best.pt") # to test running "finetuned_extra_pc1_best.pt"
MARS_MODEL_PATH      = os.path.join(MODEL_DIR, "tim_best.pt")
TIM_MODEL_PATH       = os.path.join(MODEL_DIR, "mars_best.pt")

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using device:", device)


# -------------------
# Simple real dataset for testing (no augmentation)
# -------------------
EXTS = ("*.png", "*.jpg", "*.jpeg", "*.bmp", "*.tif", "*.tiff")


def _list_images(folder):
    paths = []
    for ext in EXTS:
        paths.extend(glob(os.path.join(folder, ext)))
    return sorted(paths)


def _get_mask_paths(mask_dir):
    paths = []
    for ext in EXTS:
        paths.extend(glob(os.path.join(mask_dir, ext)))
    return sorted(paths)


class RealTestDataset(Dataset):
    """
    Returns:
        img:  [3,H,W], float32 in [0,1]
        mask: [1,H,W], float32 in {0,1}
        name: filename (str)
    """

    def __init__(self, img_dir, mask_dir, device="cpu"):
        super().__init__()
        self.device = torch.device(device)

        self.img_paths  = _list_images(img_dir)
        self.mask_paths = _get_mask_paths(mask_dir)

        if not self.img_paths:
            raise FileNotFoundError(f"No images found in {img_dir}")
        if not self.mask_paths:
            raise FileNotFoundError(f"No masks found in {mask_dir}")
        if len(self.img_paths) != len(self.mask_paths):
            print("WARNING: #images != #masks, relying on sorted order matching.")

        n = min(len(self.img_paths), len(self.mask_paths))
        self.img_paths  = self.img_paths[:n]
        self.mask_paths = self.mask_paths[:n]

    def __len__(self):
        return len(self.img_paths)

    def _read_image(self, path: str) -> torch.Tensor:
        img = read_image(path).float() / 255.0  # [C,H,W]
        img=img[1:2,...]
        if img.shape[0] == 1:
            img = img.repeat(3, 1, 1)
        elif img.shape[0] > 3:
            img = img[:3]
        return img.to(self.device)

    def _read_mask(self, path: str) -> torch.Tensor:
        m = read_image(path).float() / 255.0  # [C,H,W]
        if m.shape[0] > 1:
            m = m[0:1]
        else:
            m = m[0:1]
        m = (m > 0.5).float()
        return m.to(self.device)

    def __getitem__(self, idx: int):
        img_path  = self.img_paths[idx]
        mask_path = self.mask_paths[idx]

        img  = self._read_image(img_path)
        mask = self._read_mask(mask_path)

        name = os.path.basename(img_path)
        return img, mask, name


# -------------------
# Overlay helper
# -------------------
def overlay_mask_on_img(img_np, mask_np, color=(1.0, 0.0, 0.0), alpha=0.5):
    """
    img_np:  [H,W,3] in [0,1]
    mask_np: [H,W]   in {0,1}
    """
    img = img_np.copy()
    mask_bool = mask_np > 0.5

    for c in range(3):
        img[..., c] = np.where(
            mask_bool,
            img[..., c] * (1 - alpha) + color[c] * alpha,
            img[..., c],
        )
    return np.clip(img, 0.0, 1.0)


# -------------------
# MAIN
# -------------------
if __name__ == "__main__":
    # Full TEST dataset (all images in data/test/...)
    full_dataset = RealTestDataset(
        img_dir=IMG_DIR,
        mask_dir=GT_DIR,
        device="cpu",   # we move tensors to GPU later
    )

    n_total = len(full_dataset)
    if n_total == 0:
        raise ValueError("No test samples found!")

    test_dataset = full_dataset          # everything is test
    test_loader  = DataLoader(test_dataset, batch_size=1, shuffle=False)

    print(f"Total TEST samples: {len(test_dataset)}")

    # ---- Load models ----
    model_ft   = UNet2(in_channels=3, out_channels=1).to(device)
    model_mars = UNet2(in_channels=3, out_channels=1).to(device)
    model_tim  = UNet2(in_channels=3, out_channels=1).to(device)

    model_ft.load_state_dict(torch.load(FINETUNED_MODEL_PATH, map_location=device))
    model_mars.load_state_dict(torch.load(MARS_MODEL_PATH,      map_location=device))
    model_tim.load_state_dict(torch.load(TIM_MODEL_PATH,        map_location=device))

    model_ft.eval()
    model_mars.eval()
    model_tim.eval()

    print(f"Loaded finetuned model from: {FINETUNED_MODEL_PATH}")
    print(f"Loaded Mars model from:      {MARS_MODEL_PATH}")
    print(f"Loaded Tim  model from:      {TIM_MODEL_PATH}")

    # ---- Evaluate ----
    dice_ft_list   = []
    dice_mars_list = []
    dice_tim_list  = []
    dice_ens_list  = []

    NUM_SHOW = min(5, n_total)  # visualize up to 5

    with torch.no_grad():
        for i, (img, mask, name) in enumerate(test_loader):
            img  = img.to(device)   # [1,3,H,W]
            mask = mask.to(device)  # [1,1,H,W]

            # forward all three models
            logits_ft   = model_ft(img)
            logits_mars = model_mars(img)
            logits_tim  = model_tim(img)

            probs_ft   = torch.sigmoid(logits_ft)
            probs_mars = torch.sigmoid(logits_mars)
            probs_tim  = torch.sigmoid(logits_tim)

            preds_ft   = (probs_ft   > 0.5).float()
            preds_mars = (probs_mars > 0.5).float()
            preds_tim  = (probs_tim  > 0.5).float()

            # ensemble of 3
            #probs_ens = (0.4*probs_ft  + 0.3*preds_mars + 0.3*probs_tim) 
            probs_ens = (probs_ft  + preds_mars + probs_tim)/3
            preds_ens = (probs_ens > 0.5).float()

            # Dice vs chosen GT (here GT_DIR)
            d_ft   = dice_score(preds_ft,   mask)
            d_mars = dice_score(preds_mars, mask)
            d_tim  = dice_score(preds_tim,  mask)
            d_ens  = dice_score(preds_ens,  mask)

            dice_ft_list.append(d_ft.item())
            dice_mars_list.append(d_mars.item())
            dice_tim_list.append(d_tim.item())
            dice_ens_list.append(d_ens.item())

            print(
                f"[{name}] "
                f"Finetuned vs GT: {d_ft:.4f} | "
                f"Mars vs GT: {d_mars:.4f} | "
                f"Tim vs GT: {d_tim:.4f} | "
                f"Ensemble vs GT: {d_ens:.4f}"
            )

            # ---- visualization ----
            if i < NUM_SHOW:
                img_np  = img[0].cpu().numpy()          # [3,H,W]
                img_np  = np.transpose(img_np, (1, 2, 0))  # [H,W,3]

                mask_np     = mask[0, 0].cpu().numpy()
                ft_np       = preds_ft[0, 0].cpu().numpy()
                mars_np_pred= preds_mars[0, 0].cpu().numpy()
                tim_np_pred = preds_tim[0, 0].cpu().numpy()
                ens_np      = preds_ens[0, 0].cpu().numpy()

                gt_overlay    = overlay_mask_on_img(img_np, mask_np,
                                                    color=(0.0, 0.0, 1.0), alpha=0.5)
                ft_overlay    = overlay_mask_on_img(img_np, ft_np,
                                                    color=(0.0, 0.0, 1.0), alpha=0.5)
                mars_overlay  = overlay_mask_on_img(img_np, mars_np_pred,
                                                    color=(0.0, 0.0, 1.0), alpha=0.5)
                tim_overlay   = overlay_mask_on_img(img_np, tim_np_pred,
                                                    color=(0.0, 0.0, 1.0), alpha=0.5)
                ens_overlay   = overlay_mask_on_img(img_np, ens_np,
                                                    color=(0.0, 0.0, 1.0), alpha=0.5)

                fig, axes = plt.subplots(2, 3, figsize=(14, 8))
                axes = axes.ravel()

                axes[0].imshow(img_np)
                axes[0].set_title(f"Original ({name[0]})")
                axes[0].axis("off")

                axes[1].imshow(gt_overlay)
                axes[1].set_title("GT overlay")
                axes[1].axis("off")

                axes[2].imshow(ft_overlay)
                axes[2].set_title(f"Finetuned\nDice: {d_ft.item():.3f}")
                axes[2].axis("off")

                axes[3].imshow(mars_overlay)
                axes[3].set_title(f"Mars\nDice: {d_mars.item():.3f}")
                axes[3].axis("off")

                axes[4].imshow(tim_overlay)
                axes[4].set_title(f"Tim\nDice: {d_tim.item():.3f}")
                axes[4].axis("off")

                axes[5].imshow(ens_overlay)
                axes[5].set_title(f"Ensemble\nDice: {d_ens.item():.3f}")
                axes[5].axis("off")

                plt.tight_layout()
                plt.show()

    # ---- Summary ----
    mean_ft   = np.mean(dice_ft_list)   if dice_ft_list   else 0.0
    mean_mars = np.mean(dice_mars_list) if dice_mars_list else 0.0
    mean_tim  = np.mean(dice_tim_list)  if dice_tim_list  else 0.0
    mean_ens  = np.mean(dice_ens_list)  if dice_ens_list  else 0.0

    print("\n=== Mean Dice over TEST set (vs GT in", GT_DIR, ") ===")
    print(f"Finetuned model : {mean_ft:.4f}")
    print(f"Mars model      : {mean_mars:.4f}")
    print(f"Tim model       : {mean_tim:.4f}")
    print(f"Ensemble (3x)   : {mean_ens:.4f}")
