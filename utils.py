# utils.py
from __future__ import annotations

import os
from glob import glob
from typing import Optional, Tuple
import random

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset

from torchvision.io import read_image
import torchvision.transforms.functional as TF
from torchvision.transforms import InterpolationMode


# -----------------------------
# Small helpers
# -----------------------------
EXTS = ("*.png", "*.jpg", "*.jpeg", "*.bmp", "*.tif", "*.tiff")


def _get_image_paths(folder: str):
    paths = []
    for ext in EXTS:
        paths.extend(glob(os.path.join(folder, ext)))
    return sorted(paths)


def _get_mask_paths(folder: str):
    paths = []
    for ext in EXTS:
        paths.extend(glob(os.path.join(folder, ext)))
    return sorted(paths)


def center_crop_batch(img_batch, mask_batch, crop_size=(640, 640)):
    ch, cw = crop_size
    _, _, H, W = img_batch.shape
    if H < ch or W < cw:
        return img_batch, mask_batch
    if H == ch and W == cw:
        return img_batch, mask_batch
    top = (H - ch) // 2
    left = (W - cw) // 2
    img_batch = img_batch[:, :, top : top + ch, left : left + cw]
    mask_batch = mask_batch[:, :, top : top + ch, left : left + cw]
    return img_batch, mask_batch


# -----------------------------
# Losses / metrics
# -----------------------------
class BinaryFocalLossWithLogits(nn.Module):
    """
    Binary focal loss operating on logits.
    Targets must be in {0,1} and same shape as logits.
    Supports optional pos_weight (like BCEWithLogitsLoss) and alpha balancing.
    """

    def __init__(self, gamma=3.0, alpha=None, pos_weight=None, reduction="mean", eps=1e-6):
        super().__init__()
        self.gamma = float(gamma)
        self.alpha = alpha
        self.pos_weight = pos_weight
        self.reduction = reduction
        self.eps = eps

    def forward(self, logits, targets):
        targets = targets.type_as(logits)

        bce = F.binary_cross_entropy_with_logits(
            logits, targets, pos_weight=self.pos_weight, reduction="none"
        )

        p = torch.sigmoid(logits)
        p_t = p * targets + (1 - p) * (1 - targets)
        p_t = p_t.clamp(self.eps, 1.0 - self.eps)

        focal_factor = (1.0 - p_t) ** self.gamma

        if self.alpha is not None:
            alpha_t = self.alpha * targets + (1.0 - self.alpha) * (1.0 - targets)
            loss = alpha_t * focal_factor * bce
        else:
            loss = focal_factor * bce

        if self.reduction == "mean":
            return loss.mean()
        if self.reduction == "sum":
            return loss.sum()
        return loss


def dice_score(preds: torch.Tensor, targets: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """
    preds, targets: [B,1,H,W] with values 0/1
    """
    preds_flat = preds.reshape(preds.size(0), -1)
    targets_flat = targets.reshape(targets.size(0), -1)

    intersection = (preds_flat * targets_flat).sum(dim=1)
    union = preds_flat.sum(dim=1) + targets_flat.sum(dim=1)
    dice = (2.0 * intersection + eps) / (union + eps)
    return dice.mean()


def dice_loss(probs: torch.Tensor, targets: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """
    Soft Dice loss (differentiable)
    probs: sigmoid outputs in [0,1]
    targets: {0,1}
    """
    probs_flat = probs.reshape(probs.size(0), -1)
    targets_flat = targets.reshape(targets.size(0), -1)

    intersection = (probs_flat * targets_flat).sum(dim=1)
    union = probs_flat.sum(dim=1) + targets_flat.sum(dim=1)
    dice = (2.0 * intersection + eps) / (union + eps)
    return 1.0 - dice.mean()


def get_pos_weight(epoch: int, total_epochs: int, w_start: float = 6.0, w_end: float = 1.0) -> float:
    """
    Linear schedule from w_start -> w_end over epochs.
    """
    if total_epochs <= 1:
        return w_end
    t = epoch / float(total_epochs - 1)
    return w_start * (1.0 - t) + w_end * t


# -----------------------------
# Dataset (updated with DRIVE-like aug)
# -----------------------------
class RealEyeDataset(Dataset):
    """
    Real fundus RGB images + binary vessel masks.

    - Enforces fixed size using resize+pad to target_size if resize_to_target=True.
    - Augmentation:
        * standard affine (rotate/translate/shear) + optional blur/noise/contrast/brightness
        * optional DRIVE-like augmentation:
            - randomly choose EXACTLY one flip: left-right OR up-down (50/50)
            - rotation in multiples of 10 degrees
            - random intensity bias shift (like DRIVE patch code)
    """

    def __init__(
        self,
        img_dir: str,
        mask_dir: str,
        augment: bool = True,
        target_size: Tuple[int, int] = (640, 640),
        resize_to_target: bool = True,

        # affine params
        max_rotation_deg: float = 30.0,
        max_translation_frac: float = 0.05,
        max_shear_deg: float = 5.0,

        # flips (used if drive_style_aug=False)
        hflip_prob: float = 0.5,
        vflip_prob: float = 0.0,

        # morphology on mask (optional)
        dilation_ks: int = 0,
        erosion_ks: int = 0,

        # photometric (img only)
        contrast_range: Optional[Tuple[float, float]] = (0.9, 1.2),
        brightness_range: Optional[Tuple[float, float]] = (0.9, 1.1),
        blur_prob: float = 0.05,
        blur_kernel_choices: Tuple[int, ...] = (3, 5),
        noise_prob: float = 0.05,
        noise_sigma_range: Tuple[float, float] = (0.0, 0.03),

        # DRIVE-style toggles
        drive_style_aug: bool = True,
        drive_rotation_step_deg: int = 10,  # 10 like DRIVE
        drive_intensity_bias: bool = True,
    ):
        super().__init__()

        self.img_paths = _get_image_paths(img_dir)
        self.mask_paths = _get_mask_paths(mask_dir)

        if not self.img_paths:
            raise FileNotFoundError(f"No images found in {img_dir}")
        if not self.mask_paths:
            raise FileNotFoundError(f"No masks found in {mask_dir}")
        if len(self.img_paths) != len(self.mask_paths):
            print("WARNING: #images != #masks, relying on sorted order matching.")

        self.augment = augment
        self.target_size = target_size
        self.resize_to_target = resize_to_target

        self.max_rotation_deg = max_rotation_deg
        self.max_translation_frac = max_translation_frac
        self.max_shear_deg = max_shear_deg
        self.hflip_prob = hflip_prob
        self.vflip_prob = vflip_prob

        self.dilation_ks = dilation_ks
        self.erosion_ks = erosion_ks

        self.contrast_range = contrast_range
        self.brightness_range = brightness_range
        self.blur_prob = blur_prob
        self.blur_kernel_choices = blur_kernel_choices
        self.noise_prob = noise_prob
        self.noise_sigma_range = noise_sigma_range

        self.drive_style_aug = drive_style_aug
        self.drive_rotation_step_deg = int(drive_rotation_step_deg)
        self.drive_intensity_bias = drive_intensity_bias

    def __len__(self):
        return min(len(self.img_paths), len(self.mask_paths))

    def _read_image(self, path: str) -> torch.Tensor:
        img = read_image(path).float() / 255.0  # [C,H,W]
        img=img[1:2,...]
        if img.shape[0] == 1:
            img = img.repeat(3, 1, 1)
        elif img.shape[0] > 3:
            img = img[:3]
        return img
    """ 
    def _read_mask(self, path: str) -> torch.Tensor:
        m = read_image(path).float() / 255.0
        m = m[0:1]
        m = (m > 0.5).float()
        return m
     """
    
    def _read_mask(self, path: str) -> torch.Tensor:
    
        # read_image gives uint8 tensor [C,H,W] in [0..255]
        m = read_image(path)

        # If mask is RGB (or more channels): foreground = any non-black pixel
        if m.shape[0] >= 3:
            # sum RGB channels → non-zero means foreground
            m_bin = (m[:3].sum(dim=0, keepdim=True) > 0).float()

        else:
            # Single-channel mask: any non-zero is foreground
            m_bin = (m[:1] > 0).float()

        return m_bin

    def _resize_and_pad_pair(self, img: torch.Tensor, mask: torch.Tensor):
        _, H, W = img.shape
        tgt_h, tgt_w = self.target_size

        scale = min(tgt_h / H, tgt_w / W)
        new_h = int(round(H * scale))
        new_w = int(round(W * scale))

        img_resized = TF.resize(img, [new_h, new_w], interpolation=InterpolationMode.BILINEAR)
        mask_resized = TF.resize(mask, [new_h, new_w], interpolation=InterpolationMode.NEAREST)

        pad_top = (tgt_h - new_h) // 2
        pad_bottom = tgt_h - new_h - pad_top
        pad_left = (tgt_w - new_w) // 2
        pad_right = tgt_w - new_w - pad_left

        img_padded = TF.pad(img_resized, [pad_left, pad_top, pad_right, pad_bottom], fill=0.0)
        mask_padded = TF.pad(mask_resized, [pad_left, pad_top, pad_right, pad_bottom], fill=0.0)
        return img_padded, mask_padded

    def _depthwise_avg_blur(self, img: torch.Tensor, k: int) -> torch.Tensor:
        if k <= 1:
            return img
        x = img.unsqueeze(0)  # [1,C,H,W]
        c = x.shape[1]
        w = torch.ones((c, 1, k, k), dtype=img.dtype) / (k * k)
        y = F.conv2d(x, w, padding=k // 2, groups=c)
        return y.squeeze(0)

    def _maybe_blur_and_noise(self, img: torch.Tensor) -> torch.Tensor:
        if self.blur_prob > 0 and torch.rand(()) < self.blur_prob:
            k = int(random.choice(self.blur_kernel_choices))
            img = self._depthwise_avg_blur(img, k)

        if self.noise_prob > 0 and torch.rand(()) < self.noise_prob:
            s0, s1 = self.noise_sigma_range
            sigma = float(torch.empty(()).uniform_(s0, s1).item())
            img = img + torch.randn_like(img) * sigma

        return img

    def _drive_intensity_bias_shift(self, img: torch.Tensor) -> torch.Tensor:
        # DRIVE code adds a bias so values stay in [0,1] after shift.
        # Apply same bias to all channels to keep color consistent.
        rr = float(torch.rand(()).item())
        img_min = float(img.min().item())
        img_max = float(img.max().item())
        bias = rr * (1.0 - img_max) + (1.0 - rr) * (-img_min)
        return (img + bias).clamp(0.0, 1.0)

    def _augment_pair(self, img: torch.Tensor, mask: torch.Tensor):
        _, H, W = mask.shape

        # 1) flips
        if self.drive_style_aug:
            # exactly one of: fliplr or flipud
            if torch.rand(()) > 0.5:
                img = torch.flip(img, dims=[2])
                mask = torch.flip(mask, dims=[2])
            else:
                img = torch.flip(img, dims=[1])
                mask = torch.flip(mask, dims=[1])
        else:
            if torch.rand(()) < self.hflip_prob:
                img = torch.flip(img, dims=[2])
                mask = torch.flip(mask, dims=[2])
            if torch.rand(()) < self.vflip_prob:
                img = torch.flip(img, dims=[1])
                mask = torch.flip(mask, dims=[1])

        # 2) rotation (DRIVE-style: multiples of step degrees)
        if self.drive_style_aug and self.drive_rotation_step_deg > 0:
            step = self.drive_rotation_step_deg
            max_steps = max(0, int(self.max_rotation_deg // step))
            # e.g. max_rotation=90, step=10 => [-9..9]
            s = int(torch.randint(-max_steps, max_steps + 1, ()).item())
            angle = float(s * step)
        else:
            angle = float(((torch.rand(()) * 2 - 1) * self.max_rotation_deg).item())

        # 3) translation + shear
        max_tx = self.max_translation_frac * W
        max_ty = self.max_translation_frac * H
        tx = float(((torch.rand(()) * 2 - 1) * max_tx).item())
        ty = float(((torch.rand(()) * 2 - 1) * max_ty).item())

        shear_x = float(((torch.rand(()) * 2 - 1) * self.max_shear_deg).item())
        shear_y = float(((torch.rand(()) * 2 - 1) * self.max_shear_deg).item())

        img = TF.affine(
            img,
            angle=angle,
            translate=[tx, ty],
            scale=1.0,
            shear=[shear_x, shear_y],
            interpolation=InterpolationMode.BILINEAR,
        )
        mask = TF.affine(
            mask,
            angle=angle,
            translate=[tx, ty],
            scale=1.0,
            shear=[shear_x, shear_y],
            interpolation=InterpolationMode.NEAREST,
        )
        mask = (mask > 0.5).float()

        # 4) mask morphology (optional)
        if self.dilation_ks and self.dilation_ks > 1:
            k = int(self.dilation_ks)
            pad = k // 2
            m4 = mask.unsqueeze(0)  # [1,1,H,W]
            dil = torch.max_pool2d(m4, k, 1, pad)
            mask = (dil.squeeze(0) > 0.5).float()

        if self.erosion_ks and self.erosion_ks > 1:
            k = int(self.erosion_ks)
            pad = k // 2
            m4 = mask.unsqueeze(0)
            er = 1.0 - torch.max_pool2d(1.0 - m4, k, 1, pad)
            mask = (er.squeeze(0) > 0.5).float()

        # 5) photometric (img only)
        if self.contrast_range is not None:
            cmin, cmax = self.contrast_range
            c_factor = float(torch.empty(()).uniform_(cmin, cmax).item())
            img = TF.adjust_contrast(img, c_factor)

        if self.brightness_range is not None:
            bmin, bmax = self.brightness_range
            b_factor = float(torch.empty(()).uniform_(bmin, bmax).item())
            img = TF.adjust_brightness(img, b_factor)

        img = self._maybe_blur_and_noise(img)

        # 6) DRIVE bias shift (img only)
        if self.drive_style_aug and self.drive_intensity_bias:
            img = self._drive_intensity_bias_shift(img)

        return img.clamp(0.0, 1.0), mask

    def __getitem__(self, idx: int):
        img = self._read_image(self.img_paths[idx])
        mask = self._read_mask(self.mask_paths[idx])

        if self.resize_to_target and self.target_size is not None:
            img, mask = self._resize_and_pad_pair(img, mask)

        if self.augment:
            img, mask = self._augment_pair(img, mask)

        return img, mask


# -----------------------------
# Model: UNet2
# -----------------------------
class DoubleConv(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.double_conv = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.double_conv(x)


class Down(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.conv = DoubleConv(in_channels, out_channels)

    def forward(self, x):
        x = F.max_pool2d(x, 2, 2)
        return self.conv(x)


class Up(nn.Module):
    def __init__(self, in_channels, out_channels, bilinear=True):
        super().__init__()
        self.bilinear = bilinear

        if bilinear:
            self.up = nn.Upsample(scale_factor=2, mode="bilinear", align_corners=True)
            self.conv = DoubleConv(in_channels, out_channels)
        else:
            self.up = nn.ConvTranspose2d(in_channels // 2, in_channels // 2, 2, 2)
            self.conv = DoubleConv(in_channels, out_channels)

    def forward(self, x1, x2):
        x1 = self.up(x1)

        diffY = x2.size(2) - x1.size(2)
        diffX = x2.size(3) - x1.size(3)
        x1 = F.pad(
            x1,
            [diffX // 2, diffX - diffX // 2, diffY // 2, diffY - diffY // 2],
        )

        x = torch.cat([x2, x1], dim=1)
        return self.conv(x)


class OutConv(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, 1)

    def forward(self, x):
        return self.conv(x)


class UNet2(nn.Module):
    """
    Deeper U-Net: one extra down/up level compared to standard UNet.
    """

    def __init__(self, in_channels=3, out_channels=1, bilinear=True):
        super().__init__()

        self.inc = DoubleConv(in_channels, 32)
        self.down1 = Down(32, 64)
        self.down2 = Down(64, 128)
        self.down3 = Down(128, 256)
        self.down4 = Down(256, 512)

        factor = 2 if bilinear else 1
        self.down5 = Down(512, 1024 // factor)

        self.up1 = Up(1024, 512 // factor, bilinear)
        self.up2 = Up(512, 256 // factor, bilinear)
        self.up3 = Up(256, 128 // factor, bilinear)
        self.up4 = Up(128, 64 // factor, bilinear)
        self.up5 = Up(64, 32, bilinear)

        self.outc = OutConv(32, out_channels)

    def forward(self, x):
        x1 = self.inc(x)
        x2 = self.down1(x1)
        x3 = self.down2(x2)
        x4 = self.down3(x3)
        x5 = self.down4(x4)
        x6 = self.down5(x5)

        x = self.up1(x6, x5)
        x = self.up2(x, x4)
        x = self.up3(x, x3)
        x = self.up4(x, x2)
        x = self.up5(x, x1)

        return self.outc(x)


# unet2_e.py
import torch
import torch.nn as nn
import torch.nn.functional as F


# ---------------------------
# Building blocks
# ---------------------------

class ResidualDoubleConv(nn.Module):
    """
    2x (3x3 conv + norm + relu) with a residual connection.
    If in_ch != out_ch, uses a 1x1 conv on the skip path.
    """
    def __init__(self, in_ch: int, out_ch: int, norm: str = "bn"):
        super().__init__()

        if norm == "bn":
            Norm = nn.BatchNorm2d
        elif norm == "gn":
            # 8 groups is a common default; adjust if needed
            Norm = lambda c: nn.GroupNorm(num_groups=8, num_channels=c)
        elif norm == "in":
            Norm = nn.InstanceNorm2d
        elif norm is None or norm == "none":
            Norm = lambda c: nn.Identity()
        else:
            raise ValueError(f"Unknown norm='{norm}'. Use 'bn', 'gn', 'in', or 'none'.")

        self.conv1 = nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1, bias=False)
        self.norm1 = Norm(out_ch)
        self.conv2 = nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1, bias=False)
        self.norm2 = Norm(out_ch)

        if in_ch == out_ch:
            self.skip = nn.Identity()
        else:
            self.skip = nn.Sequential(
                nn.Conv2d(in_ch, out_ch, kernel_size=1, bias=False),
                Norm(out_ch),
            )

        self.act = nn.ReLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        identity = self.skip(x)
        x = self.act(self.norm1(self.conv1(x)))
        x = self.norm2(self.conv2(x))
        x = self.act(x + identity)
        return x


class DownBlock(nn.Module):
    """MaxPool(2) -> ResidualDoubleConv"""
    def __init__(self, in_ch: int, out_ch: int, norm: str = "bn"):
        super().__init__()
        self.pool = nn.MaxPool2d(2)
        self.conv = ResidualDoubleConv(in_ch, out_ch, norm=norm)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.pool(x)
        x = self.conv(x)
        return x


class UpBlock(nn.Module):
    """
    Upsample -> concat skip -> ResidualDoubleConv
    in_ch is the number of channels AFTER concatenation.
    """
    def __init__(self, in_ch: int, out_ch: int, bilinear: bool = True, norm: str = "bn"):
        super().__init__()
        self.bilinear = bilinear

        if bilinear:
            self.up = nn.Upsample(scale_factor=2, mode="bilinear", align_corners=True)
        else:
            # If you use ConvTranspose2d, x from decoder should have out_ch channels BEFORE concat.
            # Here we keep it simple: do transposed conv to keep channels the same.
            self.up = nn.ConvTranspose2d(in_ch // 2, in_ch // 2, kernel_size=2, stride=2)

        self.conv = ResidualDoubleConv(in_ch, out_ch, norm=norm)

    def forward(self, x: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        x = self.up(x)

        # Pad to match skip spatial size (handles odd input sizes)
        diff_y = skip.size(2) - x.size(2)
        diff_x = skip.size(3) - x.size(3)
        x = F.pad(
            x,
            [diff_x // 2, diff_x - diff_x // 2,
             diff_y // 2, diff_y - diff_y // 2],
        )

        x = torch.cat([skip, x], dim=1)
        x = self.conv(x)
        return x


class OutConv(nn.Module):
    def __init__(self, in_ch: int, out_ch: int):
        super().__init__()
        self.conv = nn.Conv2d(in_ch, out_ch, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv(x)


# ---------------------------
# Encoder / Decoder separated
# ---------------------------

class UNet2E_Encoder(nn.Module):
    """
    Encoder for a deeper U-Net:
    inc + 6 downs (so 7 feature maps including inc output).
    """
    def __init__(self, in_channels: int = 3, base_ch: int = 32, bilinear: bool = True, norm: str = "bn"):
        super().__init__()
        self.bilinear = bilinear
        factor = 2 if bilinear else 1

        self.inc = ResidualDoubleConv(in_channels, base_ch, norm=norm)

        self.down1 = DownBlock(base_ch, base_ch * 2, norm=norm)           # 32 -> 64
        self.down2 = DownBlock(base_ch * 2, base_ch * 4, norm=norm)       # 64 -> 128
        self.down3 = DownBlock(base_ch * 4, base_ch * 8, norm=norm)       # 128 -> 256
        self.down4 = DownBlock(base_ch * 8, base_ch * 16, norm=norm)      # 256 -> 512
        self.down5 = DownBlock(base_ch * 16, (base_ch * 32) // factor, norm=norm)  # 512 -> 1024//factor
        self.down6 = DownBlock((base_ch * 32) // factor, (base_ch * 64) // factor, norm=norm)  # extra depth

    def forward(self, x: torch.Tensor):
        x1 = self.inc(x)
        x2 = self.down1(x1)
        x3 = self.down2(x2)
        x4 = self.down3(x3)
        x5 = self.down4(x4)
        x6 = self.down5(x5)
        x7 = self.down6(x6)
        # return bottleneck + all skips
        return x7, (x1, x2, x3, x4, x5, x6)


class UNet2E_Decoder(nn.Module):
    """
    Decoder paired with UNet2E_Encoder.
    """
    def __init__(self, out_channels: int = 1, base_ch: int = 32, bilinear: bool = True, norm: str = "bn"):
        super().__init__()
        self.bilinear = bilinear
        factor = 2 if bilinear else 1

        # Channels after concat:
        # up0: (x7 up) + x6  => (base*64//f) + (base*32//f) = base*96//f
        # But our UpBlock expects explicit in_ch; we’ll compute these exactly.
        ch6 = (base_ch * 32) // factor
        ch7 = (base_ch * 64) // factor

        self.up0 = UpBlock(in_ch=ch6 + ch7, out_ch=ch6, bilinear=bilinear, norm=norm)

        self.up1 = UpBlock(in_ch=(base_ch * 16) + ch6, out_ch=(base_ch * 16) // factor, bilinear=bilinear, norm=norm)
        self.up2 = UpBlock(in_ch=(base_ch * 8) + (base_ch * 16) // factor, out_ch=(base_ch * 8) // factor, bilinear=bilinear, norm=norm)
        self.up3 = UpBlock(in_ch=(base_ch * 4) + (base_ch * 8) // factor, out_ch=(base_ch * 4) // factor, bilinear=bilinear, norm=norm)
        self.up4 = UpBlock(in_ch=(base_ch * 2) + (base_ch * 4) // factor, out_ch=(base_ch * 2) // factor, bilinear=bilinear, norm=norm)
        self.up5 = UpBlock(in_ch=(base_ch * 1) + (base_ch * 2) // factor, out_ch=base_ch, bilinear=bilinear, norm=norm)

        self.outc = OutConv(base_ch, out_channels)

    def forward(self, bottleneck: torch.Tensor, skips):
        x1, x2, x3, x4, x5, x6 = skips

        x = self.up0(bottleneck, x6)
        x = self.up1(x, x5)
        x = self.up2(x, x4)
        x = self.up3(x, x3)
        x = self.up4(x, x2)
        x = self.up5(x, x1)
        return self.outc(x)


# ---------------------------
# Full model: Unet2_e
# ---------------------------

class Unet2_e(nn.Module):
    """
    Deeper U-Net with residual conv blocks and separated encoder/decoder.
    """
    def __init__(
        self,
        in_channels: int = 3,
        out_channels: int = 1,
        base_ch: int = 32,
        bilinear: bool = True,
        norm: str = "bn",
    ):
        super().__init__()
        self.encoder = UNet2E_Encoder(in_channels=in_channels, base_ch=base_ch, bilinear=bilinear, norm=norm)
        self.decoder = UNet2E_Decoder(out_channels=out_channels, base_ch=base_ch, bilinear=bilinear, norm=norm)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        bottleneck, skips = self.encoder(x)
        return self.decoder(bottleneck, skips)


