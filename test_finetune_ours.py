import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
os.environ["CUDA_VISIBLE_DEVICES"] = "0"  # change if needed

from glob import glob
import numpy as np
import matplotlib.pyplot as plt

import torch
from torch.utils.data import Dataset, DataLoader

from torchvision.io import read_image

from utils import UNet, dice_score, UNet2   # uses same UNet + dice_score as training



IMG_DIR = r"C:\Users\Sumit\Desktop\eye2\data2\test\images" ### INPUT DIR FOR MODEL ###
VISUAL_IMG_DIR = r"C:\Users\Sumit\Desktop\eye2\data2\test\images" ### VISUALIZATION DIR ###
GT_DIR  = r"C:\Users\Sumit\Desktop\eye2\data2\test\gt"

#IMG_DIR = r"C:\Users\Sumit\Desktop\eye2\data\test\images" ### INPUT DIR FOR MODEL ###
#VISUAL_IMG_DIR = r"C:\Users\Sumit\Desktop\eye2\data\test\images" ### VISUALIZATION DIR ###
#GT_DIR  = r"C:\Users\Sumit\Desktop\eye2\data\test\gt_tim"

MODEL_DIR  = "models_seg"
#MODEL_NAME = "finetuned_2extra_atten_hybrid_best_best.pt"  # from fine-tuning tim to extra
MODEL_NAME = "2_1000comb_best.pt" 
MODEL_NAME = "2_300comb_best.pt"
MODEL_PATH = os.path.join(MODEL_DIR, MODEL_NAME)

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
        img:  [3,H,W], float32 in [0,1] (the hybrid image)
        mask: [1,H,W], float32 in {0,1} (the ground truth mask)
        name: filename (str)
    """

    def __init__(self, img_dir, mask_dir, device="cpu"):
        super().__init__()
        self.device = torch.device(device)

        # img_dir here refers to the INPUT images (images_hybrid)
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
        # Reads the image used for model input (i.e., from IMG_DIR)
        img = read_image(path).float() / 255.0  # [C,H,W]
        #img=img[1:2,...]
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


# --- NEW HELPER FUNCTION TO LOAD VISUAL IMAGE --- ### MODIFICATION ###
def load_visual_image(filename: str, visual_dir: str) -> np.ndarray:
    """Loads and converts the image from the visualization directory."""
    visual_path = os.path.join(visual_dir, filename)
    
    # Read as PyTorch tensor (C, H, W)
    img = read_image(visual_path).float() / 255.0
    
    # Handle single-channel or extra channels (similar to _read_image)
    if img.shape[0] == 1:
        img = img.repeat(3, 1, 1)
    elif img.shape[0] > 3:
        img = img[:3]

    # Convert to NumPy and transpose for plotting ([H,W,3])
    img_np = img.cpu().numpy() 
    img_np = np.transpose(img_np, (1, 2, 0))
    
    return img_np


# -------------------
# MAIN
# -------------------
if __name__ == "__main__":
    
    # Full TEST dataset (all images in data/test/images_hybrid for model input)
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

    # Model
    model = UNet2(in_channels=3, out_channels=1).to(device)
    state_dict = torch.load(MODEL_PATH, map_location=device)
    model.load_state_dict(state_dict)
    model.eval()
    print(f"Loaded model from: {MODEL_PATH}")

    # Evaluate
    total_dice = 0.0
    n_samples = 0

    NUM_SHOW = min(5, n_total)  # visualize up to 5

    with torch.no_grad():
        for i, (img, mask, name_tuple) in enumerate(test_loader):
            # The 'name' is returned as a tuple by the DataLoader, extract the string
            name = name_tuple[0]
            
            img  = img.to(device)   # [1,3,H,W] (hybrid image for prediction)
            mask = mask.to(device)  # [1,1,H,W] (GT mask)

            logits = model(img)
            probs  = torch.sigmoid(logits)
            preds  = (probs > 0.5).float()

            d = dice_score(preds, mask)
            total_dice += d.item()
            n_samples += 1

            # ---- visualization ----
            if i < NUM_SHOW:
                
                # Load the ORIGINAL image using the new directory ### MODIFICATION ###
                try:
                    visual_img_np = load_visual_image(name, VISUAL_IMG_DIR) # [H,W,3]
                except Exception as e:
                    print(f"Error loading original image {name}: {e}")
                    # If loading fails, fall back to the hybrid image for display
                    visual_img_np = img[0].cpu().numpy() 
                    visual_img_np = np.transpose(visual_img_np, (1, 2, 0))
                
                # Original image is now visual_img_np
                
                mask_np = mask[0, 0].cpu().numpy()
                pred_np = preds[0, 0].cpu().numpy()

                # Apply overlays to the ORIGINAL image (visual_img_np)
                gt_overlay   = overlay_mask_on_img(visual_img_np, mask_np,
                                                     color=(0.0, 0.0, 1.0), alpha=0.5)
                pred_overlay = overlay_mask_on_img(visual_img_np, pred_np,
                                                     color=(0.0, 0.0, 1.0), alpha=0.5) ### CHANGED COLOR TO RED FOR PREDICTION ###

                fig, axes = plt.subplots(1, 3, figsize=(12, 4))
                axes[0].imshow(visual_img_np)
                axes[0].set_title(f"Original ({name})")
                axes[0].axis("off")

                axes[1].imshow(gt_overlay)
                axes[1].set_title("GT overlay")
                axes[1].axis("off")

                axes[2].imshow(pred_overlay)
                axes[2].set_title(f"Prediction overlay\nDice: {d.item():.3f}")
                axes[2].axis("off")

                plt.tight_layout()
                plt.show()

    mean_dice = total_dice / max(n_samples, 1)
    print(f"\nMean Dice on TEST set ({GT_DIR}): {mean_dice:.4f}")