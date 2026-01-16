if __name__ == "__main__":
    import os
    os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
    os.environ["CUDA_VISIBLE_DEVICES"] = "0"

    from tqdm import tqdm
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from torch.utils.data import DataLoader, random_split
    from tensorboardX import SummaryWriter
    from torch.optim.lr_scheduler import ReduceLROnPlateau

    from utils import (
        RealEyeDataset,
        UNet_A,
        dice_score,
        get_pos_weight,
        dice_loss,
        focal_dice_loss,
        UNetPlusPlus,
        get_pos_weight_exp
    )

    # -------------------
    # Paths
    # -------------------
    TRAIN_IMG_DIR = "/home/sumit/recons2/eye2/data/train/images"
    TRAIN_GT_DIR  = "/home/sumit/recons2/eye2/data/train/gt_mars"

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Using device:", device)

    # -------------------
    # Hyperparams
    # -------------------
    lr = 0.001
    epochs = 700
    batch_size = 4

    # fixed number of batches per epoch (you can change if you want)
    steps_per_epoch = 8
    steps_per_val   = 8

    # cropping settings
    train_crop_size = (512, 512)   # None = no random crop
    val_crop_size   = None         # None = full image, or e.g. (384,384) for center crop

    model_base_name = "mars"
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
    device=device,
    augment=True,
    max_rotation_deg=30.0,
    max_translation_frac=0.05,
    hflip_prob=0.0,
    vflip_prob=0.0,
    max_shear_deg=5.0,
    target_size=(640, 640),
    resize_to_target=False,
    dilation_ks=0,
    erosion_ks=0,
    contrast_range=(0.6, 1.2),
    brightness_range=(0.6, 1.1),

    # NEW:
    blur_prob=0.2,
    blur_kernel_choices=(3, 5),      # mild
    noise_prob=0.25,
    noise_sigma_range=(0.0, 0.02),   # assuming image is float in [0,1]
         )

    n_total = len(full_dataset)
    if n_total < 2:
        raise ValueError(f"Need at least 2 samples, but got {n_total} in train set.")

    # 80/20 train/val split
    val_frac = 0.2
    n_val = max(1, int(n_total * val_frac))
    n_train = n_total - n_val

    train_dataset, val_dataset = random_split(full_dataset, [n_train, n_val])

    print(f"Total TRAIN samples: {n_total}")
    print(f"Train samples: {len(train_dataset)}")
    print(f"Val   samples: {len(val_dataset)}")

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader   = DataLoader(val_dataset,   batch_size=batch_size, shuffle=False)

    # -------------------
    # Model, optimizer, scheduler
    # -------------------
    """     model = UNet_A(
        in_channels=3,
        out_channels=1,
        base_channels=32,
        bilinear=True,
        use_patch_attention=True,   # set True if you want the bottleneck attention
        decoder_dropout=0.5,
    ).to(device)
    """
    model= UNetPlusPlus(in_channels=3, out_channels=1, base_channels=32, deep_supervision=False).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    # Reduce LR when val_loss plateaus
    scheduler = ReduceLROnPlateau(
        optimizer,
        mode="min",        # we minimize validation loss
        factor=0.1,        # new_lr = old_lr * 0.1
        patience=30,       # epochs with no improvement before reducing lr
        verbose=True,
    )

    best_val_loss = float("inf")
    min_delta = 1e-5

    # -------------------
    # Training loop
    # -------------------
    for epoch in range(epochs):
        print(f"\nEpoch: {epoch + 1}/{epochs}")
        print(f"Current LR: {optimizer.param_groups[0]['lr']:.6e}")
        current_pos_w = get_pos_weight(epoch, epochs, w_start=6.0, w_end=1.0)
        pos_weight = torch.tensor([current_pos_w], device=device)
        bce_criterion = nn.BCEWithLogitsLoss()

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

            img_batch  = img_batch.to(device)
            mask_batch = mask_batch.to(device)

            # ----- RANDOM CROP (train only) -----
            if train_crop_size is not None:
                ch, cw = train_crop_size
                _, _, H, W = img_batch.shape
                if H > ch and W > cw:
                    top = torch.randint(0, H - ch + 1, (1,)).item()
                    left = torch.randint(0, W - cw + 1, (1,)).item()
                    img_batch  = img_batch[:, :, top:top+ch, left:left+cw]
                    mask_batch = mask_batch[:, :, top:top+ch, left:left+cw]

            logits = model(img_batch)  # [B,1,H,W]

            """ loss = focal_dice_loss(
                logits,
                mask_batch,
                alpha=0.25,
                gamma=2.0,
                lambda_dice=2.0,
            )
             """
            bce   = bce_criterion(logits, mask_batch)
            probs  = torch.sigmoid(logits) 
            dloss = dice_loss(probs, mask_batch)
            alpha=0.3
            loss  = alpha*bce + (1-alpha) * dloss

            
            #loss = alpha * bce + (1 - alpha) * dloss
            
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            with torch.no_grad():
                probs = torch.sigmoid(logits)
                preds = (probs > 0.5).float()
                dice_val = dice_score(preds, mask_batch)

            train_loss += loss.item()
            train_dice += dice_val.item()

        train_loss /= steps_per_epoch
        train_dice /= steps_per_epoch

        writer.add_scalar("Train/Loss", train_loss, epoch + 1)
        writer.add_scalar("Train/Dice", train_dice, epoch + 1)
        print(f"Train loss: {train_loss:.6f} | Train Dice: {train_dice:.4f}")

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

                
                """ loss = focal_dice_loss(
                    logits,
                    mask_batch,
                    alpha=0.25,
                    gamma=2.0,
                    lambda_dice=2.0,
                )
                """
                bce   = bce_criterion(logits, mask_batch)
                probs  = torch.sigmoid(logits) 
                dloss = dice_loss(probs, mask_batch)
                alpha=0.3
                loss  = alpha*bce + (1-alpha) * dloss

                val_loss += loss.item()
                val_dice += dice_val.item()

        val_loss /= steps_per_val
        val_dice /= steps_per_val

        writer.add_scalar("Val/Loss", val_loss, epoch + 1)
        writer.add_scalar("Val/Dice", val_dice, epoch + 1)
        print(f"Val loss: {val_loss:.6f} | Val Dice: {val_dice:.4f}")

        # ---- Step the LR scheduler with validation loss ----
        scheduler.step(val_loss)

        # ---- Save best model ----
        if val_loss + min_delta < best_val_loss:
            best_val_loss = val_loss
            torch.save(model.state_dict(), best_model_path)
            print(f"  ↳ New best val loss: {best_val_loss:.6f} (saved as best .pt)")

        # always save last
        torch.save(model.state_dict(), last_model_path)
