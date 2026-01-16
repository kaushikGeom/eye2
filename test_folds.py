import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
os.environ["CUDA_VISIBLE_DEVICES"] = "0"

import numpy as np
import matplotlib.pyplot as plt
from glob import glob
import cv2

import torch
from torch.utils.data import DataLoader
from torchvision.io import read_image

from utils import RealEyeDataset, dice_score, UNet2, Unet2_e


#BASE_CV_DIR = r"C:\Users\Sumit\Desktop\eye2\data\cv4"
BASE_CV_DIR = r"C:\Users\Sumit\Desktop\eye2\data4_poenix\cv4_tim"
#C:\Users\Sumit\Desktop\eye2\data4_poenix\cv4_tim
FOLD_IDS = [0]
MODEL_DIR = "models_seg"
#MODEL_PATTERN = "2fold{}_tim_best.pt"
#2phoenix_fold0_tim_best
MODEL_PATTERN = "simpleloss_phoenix_fold{}_tim_best.pt"
#MODEL_PATTERN = "comb_best.pt"

NUM_SHOW_PER_FOLD = 5

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using device:", device)

EXTS = ("*.png", "*.jpg", "*.jpeg", "*.bmp", "*.tif", "*.tiff")


def _list_image_paths(folder):
    paths = []
    for ext in EXTS:
        paths.extend(glob(os.path.join(folder, ext)))
    return sorted(paths)


def overlay_mask_on_img(img_np, mask_np, color=(0.0, 0.0, 1.0), alpha=0.5):
    img = img_np.copy()
    mask_bool = mask_np > 0.5
    for c in range(3):
        img[..., c] = np.where(
            mask_bool,
            img[..., c] * (1 - alpha) + color[c] * alpha,
            img[..., c],
        )
    return np.clip(img, 0.0, 1.0)


def _load_model_weights(model, model_path, device):
    ckpt = torch.load(model_path, map_location=device)
    state_dict = ckpt["model_state"] if isinstance(ckpt, dict) and "model_state" in ckpt else ckpt
    model.load_state_dict(state_dict)
    return model


if __name__ == "__main__":
    all_fold_means = []

    for fold_id in FOLD_IDS:
        print(f"\n================ FOLD {fold_id} ================")

        fold_root = os.path.join(BASE_CV_DIR, f"fold{fold_id}")
        IMG_DIR = os.path.join(fold_root, "test", "images")
        GT_DIR  = os.path.join(fold_root, "test", "gt")

        model_name = MODEL_PATTERN.format(fold_id)
        model_path = os.path.join(MODEL_DIR, model_name)

        if not os.path.isdir(IMG_DIR):
            print(f"WARNING: Missing test images: {IMG_DIR}")
            continue
        if not os.path.isdir(GT_DIR):
            print(f"WARNING: Missing test GT: {GT_DIR}")
            continue
        if not os.path.isfile(model_path):
            print(f"WARNING: Missing model file: {model_path}")
            continue

        test_dataset = RealEyeDataset(
            img_dir=IMG_DIR,
            mask_dir=GT_DIR,
            augment=False,              # IMPORTANT: no aug in test
            target_size=(1452, 1452),#(640,640)
            resize_to_target=False,
            drive_style_aug=False, 
            drive_intensity_bias=False    
        )
        test_loader = DataLoader(test_dataset, batch_size=1, shuffle=False)

        img_paths = _list_image_paths(IMG_DIR)

        #model = Unet2_e(in_channels=3, out_channels=1).to(device)
        model = UNet2(in_channels=3, out_channels=1).to(device)
        #model = Unet2_e(in_channels=3, out_channels=1, base_ch=32, bilinear=True, norm="gn").to(device)
    
        model = _load_model_weights(model, model_path, device)
        model.eval()

        fold_dices = []

        with torch.no_grad():
            for i, (img, mask) in enumerate(test_loader):
                img = img.to(device)
                mask = mask.to(device)

                logits = model(img)
                probs = torch.sigmoid(logits)
                preds = (probs > 0.5).float()

                d = dice_score(preds, mask).item()
                fold_dices.append(d)

                if i < NUM_SHOW_PER_FOLD:
                    if i < len(img_paths):
                        orig = read_image(img_paths[i]).float() / 255.0
                        if orig.shape[0] == 1:
                            orig = orig.repeat(3, 1, 1)
                        elif orig.shape[0] > 3:
                            orig = orig[:3]
                        orig_np = np.transpose(orig.numpy(), (1, 2, 0))
                    else:
                        tmp = img[0].detach().cpu().numpy()
                        orig_np = np.transpose(tmp, (1, 2, 0))
                        orig_np = np.clip(orig_np, 0.0, 1.0)

                    H_vis, W_vis, _ = orig_np.shape
                    mask_np = mask[0, 0].detach().cpu().numpy()
                    pred_np = preds[0, 0].detach().cpu().numpy()

                    if mask_np.shape != (H_vis, W_vis):
                        mask_np = cv2.resize(mask_np.astype(np.float32), (W_vis, H_vis), interpolation=cv2.INTER_NEAREST)
                        pred_np = cv2.resize(pred_np.astype(np.float32), (W_vis, H_vis), interpolation=cv2.INTER_NEAREST)

                    gt_overlay = overlay_mask_on_img(orig_np, mask_np)
                    pred_overlay = overlay_mask_on_img(orig_np, pred_np)

                    fig, axes = plt.subplots(1, 3, figsize=(12, 4))
                    axes[0].imshow(orig_np); axes[0].set_title(f"Original (idx {i})"); axes[0].axis("off")
                    axes[1].imshow(gt_overlay); axes[1].set_title("GT overlay"); axes[1].axis("off")
                    axes[2].imshow(pred_overlay); axes[2].set_title(f"Prediction\nDice: {d:.3f}"); axes[2].axis("off")
                    plt.tight_layout()
                    plt.show()

        if fold_dices:
            mean_fold_dice = float(np.mean(fold_dices))
            all_fold_means.append(mean_fold_dice)
            print(f"\nFold {fold_id} mean Dice: {mean_fold_dice:.4f}")
        else:
            print("No Dice computed (empty test set?).")

    if all_fold_means:
        overall_mean = float(np.mean(all_fold_means))
        print("\n========== OVERALL SUMMARY ==========")
        for fid, m in zip(FOLD_IDS, all_fold_means):
            print(f"Fold {fid} mean Dice: {m:.4f}")
        print(f"\nOverall mean Dice across folds: {overall_mean:.4f}")
    else:
        print("\nNo folds were successfully evaluated.")
