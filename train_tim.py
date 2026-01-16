if __name__ == "__main__":
    import os
    os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
    os.environ["CUDA_VISIBLE_DEVICES"] = "2"

    from tqdm import tqdm
    import random
    import numpy as np

    import torch
    import torch.nn as nn
    from torch.utils.data import DataLoader, random_split
    from tensorboardX import SummaryWriter
    from torch.optim.lr_scheduler import ReduceLROnPlateau

    from utils import (
        RealEyeDataset,
        dice_score,
        dice_loss,
        get_pos_weight,
        UNetPlusPlus,
    )

    # -------------------
    # Repro (optional but recommended)
    # -------------------
    seed = 123
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = True  # speed
    # torch.backends.cudnn.deterministic = True  # if you want strict determinism (slower)

    # -------------------
    # Paths
    # -------------------
    TRAIN_IMG_DIR = "/home/sumit/recons2/eye2/data/cv4/fold2/train/images"
    TRAIN_GT_DIR  = "/home/sumit/recons2/eye2/data/cv4/fold2/train/gt"  # make sure this matches your GT folder

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Using device:", device)

    # -------------------
    # Hyperparams
    # -------------------
    lr = 1e-3
    epochs = 2000
    batch_size = 8
    
    
    # fixed number of batches per epoch
    steps_per_epoch = 2
    steps_per_val   = 2

    # cropping settings
    train_crop_size = (512, 512)   # None = no random crop
    val_crop_size   = None         # None = full image or center crop like (512,512)

    model_base_name = "fold2_tim"
    runs_dir = "runs_seg/"
    model_dir = "models_seg/"

    os.makedirs(runs_dir, exist_ok=True)
    os.makedirs(model_dir, exist_ok=True)

    last_model_path = os.path.join(model_dir, model_base_name + "_last.pt")
    best_model_path = os.path.join(model_dir, model_base_name + "_best.pt")
    writer = SummaryWriter(os.path.join(runs_dir, model_base_name))

    # -------------------
    # Dataset & splits
    # -------------------
    full_dataset = RealEyeDataset(
        img_dir=TRAIN_IMG_DIR,
        mask_dir=TRAIN_GT_DIR,
        device=device,          # your dataset returns tensors on this device
        augment=True,
        max_rotation_deg=15.0,
        max_translation_frac=0.05,
        hflip_prob=0.0,
        vflip_prob=0.0,
        max_shear_deg=5.0,
        target_size=(640, 640),
        resize_to_target=False,
        dilation_ks=0,
        erosion_ks=0,
        contrast_range=(0.9, 1.2),
        brightness_range=(0.9, 1.1),
        blur_prob=0.01,
        blur_kernel_choices=(3, 5),
        noise_prob=0.01,
        noise_sigma_range=(0.0, 0.02),
    )

    n_total = len(full_dataset)
    if n_total < 2:
        raise ValueError(f"Need at least 2 samples, but got {n_total} in train set.")

    # 80/20 train/val split
    val_frac = 0.2
    n_val = max(1, int(n_total * val_frac))
    n_train = n_total - n_val

    # reproducible split
    gen = torch.Generator().manual_seed(seed)
    train_dataset, val_dataset = random_split(full_dataset, [n_train, n_val], generator=gen)

    print(f"Total samples: {n_total}")
    print(f"Train samples: {len(train_dataset)}")
    print(f"Val   samples: {len(val_dataset)}")

    # NOTE: since dataset already moves tensors to GPU, keep num_workers=0 (GPU tensors can't be moved across workers).
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=0)
    val_loader   = DataLoader(val_dataset,   batch_size=batch_size, shuffle=False, num_workers=0)

    # -------------------
    # Model, optimizer, scheduler
    # -------------------
    # RGB model:
    model = UNetPlusPlus(in_channels=3, out_channels=1, base_channels=32, deep_supervision=False).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    # Reduce LR when val_loss plateaus
    scheduler = ReduceLROnPlateau(
        optimizer,
        mode="min",
        factor=0.1,
        patience=100,
        verbose=True,
    )

    # We'll save BEST by VAL DICE (not val_loss)
    best_val_dice = -1.0
    eps = 1e-6
    ALPHA_START = 0.1
    ALPHA_END = 0.9
    # -------------------
    # Training loop
    # -------------------
    for epoch in range(epochs):
        print(f"\nEpoch: {epoch + 1}/{epochs}")
        print(f"Current LR: {optimizer.param_groups[0]['lr']:.6e}")

        # dynamic pos_weight (if you want)
        current_pos_w = get_pos_weight(epoch, epochs, w_start=6.0, w_end=1.0)
        pos_weight = torch.tensor([current_pos_w], device=device)

        # IMPORTANT: actually use pos_weight here
        bce_criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
        #bce_criterion = nn.BCEWithLogitsLoss()

        # ---- TRAIN ----
        model.train()
        train_loss = 0.0
        train_dice = 0.0

        train_iter = iter(train_loader)

        for _ in tqdm(range(steps_per_epoch), desc="Train", leave=False):
            try:
                img_batch, mask_batch = next(train_iter)
            except StopIteration:
                train_iter = iter(train_loader)
                img_batch, mask_batch = next(train_iter)

            # your dataset already returns tensors on device, but keep these safe:
            img_batch  = img_batch.to(device)
            mask_batch = mask_batch.to(device)
            #outer_mask= img_batch[ img_batch > img_batch.mean() ]
            # ----- RANDOM CROP (train only) -----
            if train_crop_size is not None:
                ch, cw = train_crop_size
                _, _, H, W = img_batch.shape
                if H > ch and W > cw:
                    top = torch.randint(0, H - ch + 1, (1,), device=img_batch.device).item()
                    left = torch.randint(0, W - cw + 1, (1,), device=img_batch.device).item()
                    img_batch  = img_batch[:, :, top:top+ch, left:left+cw]
                    mask_batch = mask_batch[:, :, top:top+ch, left:left+cw]

            logits = model(img_batch)  # [B,1,H,W]

            bce   = bce_criterion(logits, mask_batch)
            probs = torch.sigmoid(logits)
            dloss = dice_loss(probs, mask_batch)
            alpha = ALPHA_START + (ALPHA_END - ALPHA_START) * \
                            ((epoch - 1) / (epochs - 1))

            
            alpha = 0.7
            loss  = (1 - alpha) * bce + (alpha) * dloss

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()

            with torch.no_grad():
                preds = (probs > 0.5).float()
                dice_val = dice_score(preds, mask_batch)

            train_loss += float(loss.item())
            train_dice += float(dice_val.item())

        train_loss /= steps_per_epoch
        train_dice /= steps_per_epoch

        writer.add_scalar("Train/Loss", train_loss, epoch + 1)
        writer.add_scalar("Train/Dice", train_dice, epoch + 1)
        print(f"Train loss: {train_loss:.6f} | Train Dice: {train_dice:.6f}")

        # ---- VALIDATION ----
        model.eval()
        val_loss = 0.0
        val_dice = 0.0

        val_iter = iter(val_loader)

        with torch.inference_mode():
            for _ in tqdm(range(steps_per_val), desc="Val", leave=False):
                try:
                    img_batch, mask_batch = next(val_iter)
                except StopIteration:
                    val_iter = iter(val_loader)
                    img_batch, mask_batch = next(val_iter)

                img_batch  = img_batch.to(device)
                mask_batch = mask_batch.to(device)

                # ----- CENTER CROP for val (optional) -----
                if val_crop_size is not None:
                    ch, cw = val_crop_size
                    _, _, H, W = img_batch.shape
                    if H > ch and W > cw:
                        top = (H - ch) // 2
                        left = (W - cw) // 2
                        img_batch  = img_batch[:, :, top:top+ch, left:left+cw]
                        mask_batch = mask_batch[:, :, top:top+ch, left:left+cw]

                logits = model(img_batch)

                bce   = bce_criterion(logits, mask_batch)
                probs = torch.sigmoid(logits)
                dloss = dice_loss(probs, mask_batch)

                alpha = 0.7
                loss  = (1 - alpha) * bce + (alpha) * dloss

                preds = (probs > 0.5).float()
                dice_val = dice_score(preds, mask_batch)  # <-- FIXED: compute dice in VAL loop

                val_loss += float(loss.item())
                val_dice += float(dice_val.item())

        val_loss /= steps_per_val
        val_dice /= steps_per_val

        writer.add_scalar("Val/Loss", val_loss, epoch + 1)
        writer.add_scalar("Val/Dice", val_dice, epoch + 1)
        print(f"Val loss: {val_loss:.6f} | Val Dice: {val_dice:.6f} | Best Dice: {best_val_dice:.6f}")

        # ---- Step the LR scheduler with validation loss ----
        scheduler.step(val_loss)

        # ---- Save best model by VAL DICE ----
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
                best_model_path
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
            last_model_path
        )

    writer.close()
