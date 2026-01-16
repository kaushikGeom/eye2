if __name__ == "__main__":
    import os
    os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
    os.environ["CUDA_VISIBLE_DEVICES"] = "1"

    from glob import glob
    from tqdm import tqdm

    import torch
    import torch.nn as nn
    from torch.utils.data import DataLoader, Subset, Dataset, random_split
    from tensorboardX import SummaryWriter

    import numpy as np
    from PIL import Image
    import torchvision.transforms.functional as TF

    from utils import UNet, dice_score, UNet2  # we won't use RealEyeDataset here

    # -------------------
    # Paths (REAL DATA, Linux)
    # -------------------
    IMG_DIR  = "/home/sumit/recons2/eye2/data/retcam3"
    MARS_DIR = "/home/sumit/recons2/eye2/data/gt_mars_bin"
    TIM_DIR  = "/home/sumit/recons2/eye2/data/gt_tim_bin"

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Using device:", device)

    EXTS = ("*.png", "*.jpg", "*.jpeg", "*.bmp", "*.tif", "*.tiff")

    def _list_images(folder):
        paths = []
        for ext in EXTS:
            paths.extend(glob(os.path.join(folder, ext)))
        return sorted(paths)

    def _build_name_map(folder):
        """
        basename -> full_path
        """
        paths = _list_images(folder)
        return {os.path.basename(p): p for p in paths}

    # -------------------
    # Dataset using BOTH GTs (Mars, Tim)
    # -------------------
    class MixedGTDataset(Dataset):
        """
        Returns:
            img:        [3,H,W], float32 in [0,1]
            mars_mask:  [1,H,W], float32 in {0,1}
            tim_mask:   [1,H,W], float32 in {0,1}
        """

        def __init__(self, img_dir, mars_dir, tim_dir, augment=True,
                     max_rotation_deg=5.0,
                     max_translation_frac=0.01,
                     hflip_prob=0.5,
                     vflip_prob=0.0,
                     contrast_range=(0.8, 1.2),
                     brightness_range=(0.9, 1.1),
                     device="cpu"):
            super().__init__()
            self.device = torch.device(device)

            self.img_dir = img_dir
            self.mars_map = _build_name_map(mars_dir)
            self.tim_map  = _build_name_map(tim_dir)

            all_imgs = _list_images(img_dir)

            # keep only images that have BOTH Mars and Tim masks
            self.img_paths = []
            for p in all_imgs:
                name = os.path.basename(p)
                if name in self.mars_map and name in self.tim_map:
                    self.img_paths.append(p)

            if not self.img_paths:
                raise FileNotFoundError("No images with both Mars and Tim masks found.")

            self.augment = augment
            self.max_rotation_deg = max_rotation_deg
            self.max_translation_frac = max_translation_frac
            self.hflip_prob = hflip_prob
            self.vflip_prob = vflip_prob

            # photometric augmentation ranges
            self.contrast_range = contrast_range
            self.brightness_range = brightness_range

        def __len__(self):
            return len(self.img_paths)

        def _load_img(self, path):
            img = Image.open(path).convert("RGB")
            # to tensor [3,H,W], float32 in [0,1]
            img_t = TF.to_tensor(img)
            return img_t

        def _load_mask(self, path):
            m = Image.open(path).convert("L")
            m_t = TF.to_tensor(m)        # [1,H,W], in [0,1]
            m_bin = (m_t > 0.5).float()  # binarize 0/1
            return m_bin

        def _augment(self, img, mars_mask, tim_mask):
            """
            Apply same geometric transforms to image and both masks.
            Then apply photometric (contrast/brightness) only to the image.
            """
            _, H, W = img.shape

            # ---- geometric ----

            # horizontal flip
            if torch.rand(1) < self.hflip_prob:
                img       = torch.flip(img,       dims=[2])
                mars_mask = torch.flip(mars_mask, dims=[2])
                tim_mask  = torch.flip(tim_mask,  dims=[2])

            # vertical flip (usually 0 in your config)
            if torch.rand(1) < self.vflip_prob:
                img       = torch.flip(img,       dims=[1])
                mars_mask = torch.flip(mars_mask, dims=[1])
                tim_mask  = torch.flip(tim_mask,  dims=[1])

            # rotation + translation
            angle = float(((torch.rand(1) * 2 - 1) * self.max_rotation_deg).item())
            max_tx = self.max_translation_frac * W
            max_ty = self.max_translation_frac * H
            tx = float(((torch.rand(1) * 2 - 1) * max_tx).item())
            ty = float(((torch.rand(1) * 2 - 1) * max_ty).item())
            translate = (tx, ty)

            img       = TF.affine(img,       angle=angle, translate=translate,
                                  scale=1.0, shear=[0.0, 0.0])
            mars_mask = TF.affine(mars_mask, angle=angle, translate=translate,
                                  scale=1.0, shear=[0.0, 0.0],
                                  interpolation=TF.InterpolationMode.NEAREST)
            tim_mask  = TF.affine(tim_mask,  angle=angle, translate=translate,
                                  scale=1.0, shear=[0.0, 0.0],
                                  interpolation=TF.InterpolationMode.NEAREST)

            # keep masks binary
            mars_mask = (mars_mask > 0.5).float()
            tim_mask  = (tim_mask > 0.5).float()

            # ---- photometric (image only) ----

            # random contrast
            if self.contrast_range is not None:
                cmin, cmax = self.contrast_range
                c_factor = float(torch.empty(1).uniform_(cmin, cmax).item())
                img = TF.adjust_contrast(img, c_factor)

            # random brightness
            if self.brightness_range is not None:
                bmin, bmax = self.brightness_range
                b_factor = float(torch.empty(1).uniform_(bmin, bmax).item())
                img = TF.adjust_brightness(img, b_factor)

            # clamp to valid range
            img = img.clamp(0.0, 1.0)

            return img, mars_mask, tim_mask

        def __getitem__(self, idx):
            img_path = self.img_paths[idx]
            name = os.path.basename(img_path)

            mars_path = self.mars_map[name]
            tim_path  = self.tim_map[name]

            img  = self._load_img(img_path)
            mars = self._load_mask(mars_path)
            tim  = self._load_mask(tim_path)

            if self.augment:
                img, mars, tim = self._augment(img, mars, tim)

            # move to device
            img  = img.to(self.device)
            mars = mars.to(self.device)
            tim  = tim.to(self.device)

            return img, mars, tim

    # -------------------
    # Hyperparams
    # -------------------
    lr = 0.001
    epochs = 500
    batch_size = 16
    steps_per_epoch = 20
    steps_per_val = 20

    # track best val loss (for saving best model only)
    min_delta = 1e-5
    best_val_loss = float("inf")

    model_name = "3wbce_bpe20_softtarget_mixmodel_unet_real_fundus_seg"
    runs_dir = "runs_seg/"
    model_dir = "models_seg/"

    os.makedirs(runs_dir, exist_ok=True)
    os.makedirs(model_dir, exist_ok=True)

    model_path = os.path.join(model_dir, model_name + ".pt")
    best_model_path = os.path.join(model_dir, model_name + "_best.pt")
    writer = SummaryWriter(os.path.join(runs_dir, model_name))

    # -------------------
    # Dataset & loaders
    # -------------------
    full_dataset = MixedGTDataset(
        img_dir=IMG_DIR,
        mars_dir=MARS_DIR,
        tim_dir=TIM_DIR,
        device="cpu",
        augment=True,
        max_rotation_deg=15.0,      # you changed these
        max_translation_frac=0.05,
        hflip_prob=0.5,
        vflip_prob=0.0,
        contrast_range=(0.8, 1.2),
        brightness_range=(0.9, 1.1),
    )

    n_total = len(full_dataset)
    n_test = 3
    if n_total <= n_test:
        raise ValueError(f"Dataset too small ({n_total}) to reserve {n_test} test samples.")

    # --- proper split: Train + Val + Test ---
    n_trainval = n_total - n_test

    trainval_indices = list(range(0, n_trainval))
    test_indices     = list(range(n_trainval, n_total))

    trainval_dataset = Subset(full_dataset, trainval_indices)
    test_dataset     = Subset(full_dataset, test_indices)

    # split trainval into train and val, e.g. 80/20
    from torch.utils.data import random_split
    val_frac = 0.2
    n_val = max(1, int(len(trainval_dataset) * val_frac))
    n_train = len(trainval_dataset) - n_val

    train_dataset, val_dataset = random_split(trainval_dataset, [n_train, n_val])

    print(f"Total samples with both GTs: {n_total}")
    print(f"Train samples: {len(train_dataset)}")
    print(f"Val   samples: {len(val_dataset)}")
    print(f"Test  samples (last 3): {len(test_dataset)}")

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader   = DataLoader(val_dataset,   batch_size=batch_size, shuffle=False)
    test_loader  = DataLoader(test_dataset,  batch_size=1, shuffle=False)

    # -------------------
    # Model, **WEIGHTED** loss, optimizer
    # -------------------
    model = UNet2(in_channels=3, out_channels=1).to(device)

    # approximate vessel fraction ≈ 0.125 -> pos_weight ≈ 7 (you set 3.0)
    #pos_weight = torch.tensor([2.0], device=device)
    criterion = nn.BCEWithLogitsLoss()

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=lr
    )

    # -------------------
    # Training loop (NO early stopping)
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
                img_batch, mars_batch, tim_batch = next(train_iter)
            except StopIteration:
                train_iter = iter(train_loader)
                img_batch, mars_batch, tim_batch = next(train_iter)

            img_batch  = img_batch.to(device)
            mars_batch = mars_batch.to(device)
            tim_batch  = tim_batch.to(device)

            logits = model(img_batch)

            # soft target = average of Mars & Tim
            soft_target = 0.5 * (mars_batch + tim_batch)  # 0, 0.5, 1
            loss = criterion(logits, soft_target)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            with torch.no_grad():
                probs = torch.sigmoid(logits)
                preds = (probs > 0.5).float()
                dice_mars = dice_score(preds, mars_batch)
                dice_tim  = dice_score(preds, tim_batch)
                dice_avg  = 0.5 * (dice_mars + dice_tim)

            train_loss += loss.item()
            train_dice += dice_avg.item()

        train_loss /= steps_per_epoch
        train_dice /= steps_per_epoch

        writer.add_scalar("Train/Loss", train_loss, epoch + 1)
        writer.add_scalar("Train/Dice_avg", train_dice, epoch + 1)
        print(f"Train loss: {train_loss:.6f} | Train Dice(avg Mars+Tim): {train_dice:.4f}")

        # ---- VALIDATION ----
        model.eval()
        val_loss = 0.0
        val_dice = 0.0

        val_iter = iter(val_loader)
        with torch.inference_mode():
            for _ in tqdm(range(steps_per_val), desc="Val", leave=False):
                try:
                    img_batch, mars_batch, tim_batch = next(val_iter)
                except StopIteration:
                    val_iter = iter(val_loader)
                    img_batch, mars_batch, tim_batch = next(val_iter)

                img_batch  = img_batch.to(device)
                mars_batch = mars_batch.to(device)
                tim_batch  = tim_batch.to(device)

                logits = model(img_batch)

                soft_target = 0.5 * (mars_batch + tim_batch)
                loss = criterion(logits, soft_target)

                probs = torch.sigmoid(logits)
                preds = (probs > 0.5).float()
                dice_mars = dice_score(preds, mars_batch)
                dice_tim  = dice_score(preds, tim_batch)
                dice_avg  = 0.5 * (dice_mars + dice_tim)

                val_loss += loss.item()
                val_dice += dice_avg.item()

        val_loss /= steps_per_val
        val_dice /= steps_per_val

        writer.add_scalar("Val/Loss", val_loss, epoch + 1)
        writer.add_scalar("Val/Dice_avg", val_dice, epoch + 1)
        print(f"Val loss: {val_loss:.6f} | Val Dice(avg Mars+Tim): {val_dice:.4f}")

        # ---- Save best model (no early stopping) ----
        if val_loss + min_delta < best_val_loss:
            best_val_loss = val_loss
            torch.save(model.state_dict(), best_model_path)
            print(f"  ↳ New best val loss: {best_val_loss:.6f} (model saved)")

        # always save last epoch model too
        torch.save(model.state_dict(), model_path)
