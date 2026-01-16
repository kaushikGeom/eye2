if __name__ == "__main__":
    import os
    os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
    os.environ["CUDA_VISIBLE_DEVICES"] = "3"

    from tqdm import tqdm
    import torch
    import torch.nn as nn
    from torch.utils.data import DataLoader, Subset, random_split
    from tensorboardX import SummaryWriter

    from utils import RealEyeDataset,dice_score, get_pos_weight, UNetPlusPlus

    # -------------------
    # Paths (Linux – fine-tuning on your data)
    # -------------------
    IMG_DIR = "/home/sumit/recons2/eye2/data/train/images_hybrid"

    # CHOOSE ONE:
    # GT_DIR  = "/home/sumit/recons2/eye2/data/train/gt_mars"
    GT_DIR  = "/home/sumit/recons2/eye2/data/train/gt_tim"

    # directories for models & logs
    runs_dir  = "runs_seg/"
    model_dir = "models_seg/"

    os.makedirs(runs_dir, exist_ok=True)
    os.makedirs(model_dir, exist_ok=True)

    # pretrained extra_net (trained on images_640 / gt_640)
    # <- IMPORTANT: now pointing into models_seg
    pretrained_model_path = os.path.join(model_dir, "2extra_atten_hybrid_best.pt")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Using device:", device)

    # -------------------
    # Hyperparams
    # -------------------
    lr = 1e-5          # smaller LR for fine-tuning
    epochs = 300
    batch_size = 16

    # fixed number of batches per epoch (data augmentation cycling)
    steps_per_epoch = 20
    steps_per_val   = 20

    # how much to weight dice loss (loss = BCE + λ * DiceLoss)
    dice_lambda = 1.0

    # model naming for finetuned version
    model_base_name = "extra_best"
    last_model_path  = os.path.join(model_dir, model_base_name + "_last.pt")
    best_model_path  = os.path.join(model_dir, model_base_name + "_best.pt")
    final_model_path = os.path.join(model_dir, model_base_name + ".pt")
    writer = SummaryWriter(os.path.join(runs_dir, model_base_name))

    # -------------------
    # Dataset & splits
    # -------------------
    full_dataset = RealEyeDataset(
        img_dir=IMG_DIR,
        mask_dir=GT_DIR,
        device="cpu",          # dataset returns CPU tensors; moved to GPU later
        augment=True,
        max_rotation_deg=5.0,
        max_translation_frac=0.01,
        hflip_prob=0.5,
        vflip_prob=0.0,
        dilation_ks=0,
        erosion_ks=0,
        max_shear_deg=1.0,     
        contrast_range=(0.8, 1.2),
        brightness_range=(0.9, 1.1),
    )

    n_total = len(full_dataset)
    n_test = 0
    if n_total <= n_test:
        raise ValueError(f"Dataset too small ({n_total}) to reserve {n_test} test samples.")

    # reserve last 5 from train set as a tiny "internal test" for this script
    n_trainval = n_total - n_test
    trainval_indices = list(range(0, n_trainval))
    test_indices     = list(range(n_trainval, n_total))

    trainval_dataset = Subset(full_dataset, trainval_indices)
    test_dataset     = Subset(full_dataset, test_indices)

    # 80/20 split on train+val portion
    val_frac = 0.2
    n_val   = max(1, int(len(trainval_dataset) * val_frac))
    n_train = len(trainval_dataset) - n_val

    train_dataset, val_dataset = random_split(trainval_dataset, [n_train, n_val])

    print(f"Total samples: {n_total}")
    print(f"Train samples: {len(train_dataset)}")
    print(f"Val   samples: {len(val_dataset)}")
    print(f"Test  samples (last {n_test}): {len(test_dataset)}")

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader   = DataLoader(val_dataset,   batch_size=batch_size, shuffle=False)
    test_loader  = DataLoader(test_dataset,  batch_size=1, shuffle=False)

    # -------------------
    # Model, losses, optimizer
    # -------------------
    model= UNetPlusPlus(in_channels=3, 
                        out_channels=1, 
                        base_channels=32, 
                        deep_supervision=False).to(device)

    # load pretrained weights
    if os.path.isfile(pretrained_model_path):
        state_dict = torch.load(pretrained_model_path, map_location=device)
        model.load_state_dict(state_dict)
        print(f"Loaded pretrained weights from: {pretrained_model_path}")
    else:
        raise FileNotFoundError(f"Pretrained model not found: {pretrained_model_path}")

    # BCE (optionally weighted for class imbalance)
    pos_weight = torch.tensor([6.0], device=device)  # adjust or set to None
    bce_criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)

    def soft_dice_loss(probs: torch.Tensor, targets: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
        """
        Soft Dice loss on probabilities in [0,1] and binary targets {0,1}.
        probs, targets: [B,1,H,W]
        returns: scalar (1 - dice)
        """
        probs_flat   = probs.view(probs.size(0), -1)
        targets_flat = targets.view(targets.size(0), -1)

        intersection = (probs_flat * targets_flat).sum(dim=1)
        union = probs_flat.sum(dim=1) + targets_flat.sum(dim=1)

        dice = (2.0 * intersection + eps) / (union + eps)
        return 1.0 - dice.mean()

    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    best_val_loss = float("inf")
    min_delta = 1e-5

    # -------------------
    # Training loop (fixed steps per epoch)
    # -------------------
    for epoch in range(epochs):
        print(f"\nEpoch: {epoch + 1}/{epochs}")
        current_pos_w = get_pos_weight(epoch, epochs, w_start=8.0, w_end=2.0)
        pos_weight = torch.tensor([current_pos_w], device=device)
        bce_criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
        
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

            logits = model(img_batch)                  # [B,1,H,W]
            probs  = torch.sigmoid(logits)             # [B,1,H,W]

            bce   = bce_criterion(logits, mask_batch)  # BCE on logits
            d_loss = soft_dice_loss(probs, mask_batch) # 1 - Dice(probs, mask)

            loss = bce + dice_lambda * d_loss

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            with torch.no_grad():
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

                logits = model(img_batch)
                probs  = torch.sigmoid(logits)

                bce   = bce_criterion(logits, mask_batch)
                d_loss = soft_dice_loss(probs, mask_batch)
                loss  = bce + dice_lambda * d_loss

                preds = (probs > 0.5).float()
                dice_val = dice_score(preds, mask_batch)

                val_loss += loss.item()
                val_dice += dice_val.item()

        val_loss /= steps_per_val
        val_dice /= steps_per_val

        writer.add_scalar("Val/Loss", val_loss, epoch + 1)
        writer.add_scalar("Val/Dice", val_dice, epoch + 1)
        print(f"Val loss: {val_loss:.6f} | Val Dice: {val_dice:.4f}")

        # ---- Save best finetuned model ----
        if val_loss + min_delta < best_val_loss:
            best_val_loss = val_loss
            torch.save(model.state_dict(), best_model_path)
            torch.save(model.state_dict(), final_model_path)  # finetuned_extra.pt
            print(f"  ↳ New best val loss: {best_val_loss:.6f} (saved finetuned model)")

        # always save last epoch
        torch.save(model.state_dict(), last_model_path)
