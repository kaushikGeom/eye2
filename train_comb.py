if __name__ == "__main__":
    import os
    os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
    os.environ["CUDA_VISIBLE_DEVICES"] = "0"

    from tqdm import tqdm
    import random
    import numpy as np

    import torch
    from torch.utils.data import DataLoader, random_split, Subset
    from tensorboardX import SummaryWriter
    from torch.optim.lr_scheduler import ReduceLROnPlateau

    from utils import (
        RealEyeDataset,
        dice_score,
        dice_loss,
        get_pos_weight,
        UNet2,
        Unet2_e,
        center_crop_batch,
        BinaryFocalLossWithLogits,
    )

    # -------------------
    # Repro
    # -------------------
    seed = 123
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = True

    # -------------------
    # Paths
    # -------------------
    
    TRAIN_IMG_DIR = "/home/sumit/recons2/eye2/data3/train/images"
    TRAIN_GT_DIR  = "/home/sumit/recons2/eye2/data3/train/gt"


    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Using device:", device)

    # -------------------
    # Hyperparams
    # -------------------
    lr = 1e-3
    epochs = 500
    batch_size = 16

    # If you want full image training, set crop_size=(640,640) or crop_size=None
    crop_size = None#(512, 512)

    model_base_name = "comb"
    runs_dir = "runs_seg/"
    model_dir = "models_seg/"
    os.makedirs(runs_dir, exist_ok=True)
    os.makedirs(model_dir, exist_ok=True)

    last_model_path = os.path.join(model_dir, model_base_name + "_last.pt")
    best_model_path = os.path.join(model_dir, model_base_name + "_best.pt")
    writer = SummaryWriter(os.path.join(runs_dir, model_base_name))

    # -------------------
    # Dataset (NEW utils.py API: NO device=)
    # -------------------
    full_dataset = RealEyeDataset(
        img_dir=TRAIN_IMG_DIR,
        mask_dir=TRAIN_GT_DIR,
        augment=True,                 # DRIVE-style aug inside dataset (if enabled in utils)
        target_size=(640, 640),
        resize_to_target=True,        # ensures fixed 640x640

        # optional mask morphology
        dilation_ks=0,
        erosion_ks=0,

        # photometric
        blur_prob=0.05,
        blur_kernel_choices=(3, 5),
        noise_prob=0.05,
        noise_sigma_range=(0.0, 0.03),

        # If you want DRIVE-style aug (flip one-of, 10deg steps, bias)
        drive_style_aug=False,
        drive_rotation_step_deg=60,
        drive_intensity_bias=True,
    )

    n_total = len(full_dataset)
    if n_total < 2:
        raise ValueError(f"Need at least 2 samples, but got {n_total} in train set.")

    val_frac = 0.2
    n_val = max(1, int(n_total * val_frac))
    n_train = n_total - n_val

    gen = torch.Generator().manual_seed(seed)
    train_subset, val_subset = random_split(full_dataset, [n_train, n_val], generator=gen)

    # IMPORTANT: random_split returns Subset objects; they share the same underlying dataset.
    # So for validation, we build a separate dataset instance with augment=False and reuse indices.
    val_dataset_fixed = RealEyeDataset(
        img_dir=TRAIN_IMG_DIR,
        mask_dir=TRAIN_GT_DIR,
        augment=True,               # NO aug in val
        target_size=(640, 640),
        resize_to_target=True,
        dilation_ks=0,
        erosion_ks=0,
        blur_prob=0.0,
        noise_prob=0.0,
        drive_style_aug=True,       # force off for val
        drive_intensity_bias=True,
    )
    val_subset = Subset(val_dataset_fixed, val_subset.indices)

    print(f"Total samples: {n_total}")
    print(f"Train samples: {len(train_subset)}")
    print(f"Val   samples: {len(val_subset)}")

    train_loader = DataLoader(
        train_subset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=0,
        pin_memory=True,
    )
    val_loader = DataLoader(
        val_subset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=0,
        pin_memory=True,
    )

    # -------------------
    # Model / Optim / Scheduler
    # -------------------
    #model = UNet2(in_channels=3, out_channels=1).to(device)
    model = Unet2_e(in_channels=3, out_channels=1, base_ch=32, bilinear=True, norm="bn").to(device)
  
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    scheduler = ReduceLROnPlateau(
        optimizer,
        mode="min",
        factor=0.1,
        patience=10,
        verbose=True,
    )

    best_val_dice = -1.0
    eps = 1e-3

    alpha_mix = 0.7      # 0 -> only focal, 1 -> only dice
    focal_gamma = 5.0
    focal_alpha = None

    # -------------------
    # Training
    # -------------------
    for epoch in range(epochs):
        print(f"\nEpoch: {epoch + 1}/{epochs}")
        print(f"Current LR: {optimizer.param_groups[0]['lr']:.6e}")

        current_pos_w = get_pos_weight(epoch, epochs, w_start=12.0, w_end=1.0)
        pos_weight = torch.tensor([current_pos_w], device=device)
        pos_weight = torch.tensor([1], device=device)


        focal_criterion = BinaryFocalLossWithLogits(
            gamma=focal_gamma,
            alpha=focal_alpha,
            pos_weight=pos_weight,
            reduction="mean",
        )

        # ---- TRAIN ----
        model.train()
        train_loss = 0.0
        train_dice = 0.0
        n_train_batches = 0

        for img_batch, mask_batch in tqdm(train_loader, desc="Train", leave=False):
            img_batch = img_batch.to(device, non_blocking=True)
            mask_batch = mask_batch.to(device, non_blocking=True)

            if crop_size is not None:
                img_batch, mask_batch = center_crop_batch(img_batch, mask_batch, crop_size=crop_size)

            logits = model(img_batch)
            focal = focal_criterion(logits, mask_batch)

            probs = torch.sigmoid(logits)
            dloss = dice_loss(probs, mask_batch)

            loss = (1.0 - alpha_mix) * focal + alpha_mix * dloss

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()

            with torch.no_grad():
                preds = (probs > 0.5).float()
                dice_val = dice_score(preds, mask_batch)

            train_loss += float(loss.item())
            train_dice += float(dice_val.item())
            n_train_batches += 1

        train_loss /= max(1, n_train_batches)
        train_dice /= max(1, n_train_batches)

        writer.add_scalar("Train/Loss", train_loss, epoch + 1)
        writer.add_scalar("Train/Dice", train_dice, epoch + 1)
        writer.add_scalar("Train/pos_weight", float(current_pos_w), epoch + 1)
        print(f"Train loss: {train_loss:.6f} | Train Dice: {train_dice:.6f}")

        # ---- VAL ----
        model.eval()
        val_loss = 0.0
        val_dice = 0.0
        n_val_batches = 0

        with torch.inference_mode():
            for img_batch, mask_batch in tqdm(val_loader, desc="Val", leave=False):
                img_batch = img_batch.to(device, non_blocking=True)
                mask_batch = mask_batch.to(device, non_blocking=True)

                if crop_size is not None:
                    img_batch, mask_batch = center_crop_batch(img_batch, mask_batch, crop_size=crop_size)

                logits = model(img_batch)
                focal = focal_criterion(logits, mask_batch)

                probs = torch.sigmoid(logits)
                dloss = dice_loss(probs, mask_batch)
                loss = (1.0 - alpha_mix) * focal + alpha_mix * dloss

                preds = (probs > 0.5).float()
                dice_val = dice_score(preds, mask_batch)

                val_loss += float(loss.item())
                val_dice += float(dice_val.item())
                n_val_batches += 1

        val_loss /= max(1, n_val_batches)
        val_dice /= max(1, n_val_batches)

        writer.add_scalar("Val/Loss", val_loss, epoch + 1)
        writer.add_scalar("Val/Dice", val_dice, epoch + 1)
        print(f"Val loss: {val_loss:.6f} | Val Dice: {val_dice:.6f} | Best Dice: {best_val_dice:.6f}")

        scheduler.step(val_loss)

        # ---- Save best by VAL dice ----
        if val_dice > best_val_dice + eps:
            best_val_dice = val_dice
            torch.save(
                {
                    "epoch": epoch + 1,
                    "model_state": model.state_dict(),
                    "optimizer_state": optimizer.state_dict(),
                    "best_val_dice": best_val_dice,
                    "val_loss": val_loss,
                },
                best_model_path,
            )
            print(f"  ↳ ✅ New BEST VAL DICE: {best_val_dice:.6f} (saved)")

        # always save last
        torch.save(
            {
                "epoch": epoch + 1,
                "model_state": model.state_dict(),
                "optimizer_state": optimizer.state_dict(),
                "best_val_dice": best_val_dice,
                "val_loss": val_loss,
            },
            last_model_path,
        )

    writer.close()
