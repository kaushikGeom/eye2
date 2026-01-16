if __name__ == "__main__":
    import os
    os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
    os.environ["CUDA_VISIBLE_DEVICES"] = "0"

    from tqdm import tqdm
    import torch
    import torch.nn as nn
    from torch.utils.data import DataLoader, Subset, random_split
    from tensorboardX import SummaryWriter

    from utils import RealEyeDataset, UNet, dice_score

    # -------------------
    # Paths (REAL DATA)
    # -------------------
    IMG_DIR = r"C:\Users\Sumit\Desktop\eye2\data\retcam3"
    MASK_DIR = r"C:\Users\Sumit\Desktop\eye2\data\gt_common_bin"  # or mars_bin / tim_bin

    # Linux paths override (comment these out if you run on Windows)
    IMG_DIR  = "/home/sumit/recons2/eye2/data/retcam3"
    MASK_DIR = "/home/sumit/recons2/eye2/data/gt_common_bin"

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Using device:", device)

    # -------------------
    # Hyperparams
    # -------------------
    lr = 0.001
    epochs = 300
    batch_size = 16
    steps_per_epoch = 100
    steps_per_val = 100

    model_name = "bpe100unet_real_fundus_seg_common"
    runs_dir = "runs_seg/"
    model_dir = "models_seg/"

    os.makedirs(runs_dir, exist_ok=True)
    os.makedirs(model_dir, exist_ok=True)

    model_path = os.path.join(model_dir, model_name + ".pt")
    writer = SummaryWriter(os.path.join(runs_dir, model_name))

    # -------------------
    # Dataset
    # -------------------
    full_dataset = RealEyeDataset(
        img_dir=IMG_DIR,
        mask_dir=MASK_DIR,
        device="cpu",
        augment=True,
        max_rotation_deg=15.0,
        max_translation_frac=0.05,
        hflip_prob=0.5,
        vflip_prob=0.0,
    )

    n_total = len(full_dataset)
    n_test = 3
    if n_total <= n_test:
        raise ValueError(f"Dataset too small ({n_total}) to reserve {n_test} test samples.")

    # --- proper split: Train + Val + Test ---
    n_trainval = n_total - n_test

    # indices 0..n_trainval-1 -> train+val pool
    # indices n_trainval..n_total-1 -> test (last 3)
    trainval_indices = list(range(0, n_trainval))
    test_indices     = list(range(n_trainval, n_total))

    trainval_dataset = Subset(full_dataset, trainval_indices)
    test_dataset     = Subset(full_dataset, test_indices)

    # split trainval into train and val, e.g. 80/20
    val_frac = 0.2
    n_val = max(1, int(len(trainval_dataset) * val_frac))
    n_train = len(trainval_dataset) - n_val

    train_dataset, val_dataset = random_split(trainval_dataset, [n_train, n_val])

    print(f"Total samples: {n_total}")
    print(f"Train samples: {len(train_dataset)}")
    print(f"Val   samples: {len(val_dataset)}")
    print(f"Test  samples (last 3): {len(test_dataset)}")

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader   = DataLoader(val_dataset,   batch_size=batch_size, shuffle=False)
    test_loader  = DataLoader(test_dataset,  batch_size=1, shuffle=False)

    # -------------------
    # Model, loss, optimizer
    # -------------------
    model = UNet(in_channels=3, out_channels=1).to(device)
    criterion = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    # -------------------
    # Training loop
    # -------------------
    for epoch in tqdm(range(epochs), desc="Epochs"):
        print(f"\nEpoch: {epoch + 1}/{epochs}")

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

            img_batch = img_batch.to(device)
            mask_batch = mask_batch.to(device)

            logits = model(img_batch)
            loss = criterion(logits, mask_batch)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            with torch.no_grad():
                probs = torch.sigmoid(logits)
                preds = (probs > 0.5).float()
                dice = dice_score(preds, mask_batch)

            train_loss += loss.item()
            train_dice += dice.item()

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

                img_batch = img_batch.to(device)
                mask_batch = mask_batch.to(device)

                logits = model(img_batch)
                loss = criterion(logits, mask_batch)

                probs = torch.sigmoid(logits)
                preds = (probs > 0.5).float()
                dice = dice_score(preds, mask_batch)

                val_loss += loss.item()
                val_dice += dice.item()

        val_loss /= steps_per_val
        val_dice /= steps_per_val

        writer.add_scalar("Val/Loss", val_loss, epoch + 1)
        writer.add_scalar("Val/Dice", val_dice, epoch + 1)
        print(f"Val loss: {val_loss:.6f} | Val Dice: {val_dice:.4f}")

        torch.save(model.state_dict(), model_path)
        # print(f"Model saved to: {model_path}")
