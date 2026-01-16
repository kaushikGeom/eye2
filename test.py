import os
from glob import glob
import torch
from PIL import Image
import numpy as np

"""
Positive fraction (Vessels): 0.074856
Background/positive ratio ≈ 12.3589
Recommended pos_weight: 12
"""
# --- Configuration ---
GT_DIR = r"C:\Users\Sumit\Desktop\eye2\data2\train\gt" # Change if needed
exts = ("*.png", "*.jpg", "*.jpeg", "*.bmp", "*.tif", "*.tiff")

# --- 1. Find all mask paths ---
paths = []
for e in exts:
    paths.extend(glob(os.path.join(GT_DIR, e)))

total_pos = 0
total_pixels = 0

# --- 2. Process each mask ---
for p in paths:
    try:
        # Use PIL to open the image (more robust than torchvision.io)
        with Image.open(p) as img:
            # Convert image to a numpy array (H, W) or (H, W, C)
            m_np = np.array(img, dtype=np.float32)

        # Convert numpy array to a PyTorch tensor
        # Masks are typically grayscale (H, W). We add a channel dimension (1, H, W).
        if m_np.ndim == 2:
            m_torch = torch.from_numpy(m_np[np.newaxis, :, :])
        elif m_np.ndim == 3:
            # Take only the first channel if it's RGB/Multichannel (H, W, C) -> (C, H, W)
            m_torch = torch.from_numpy(m_np.transpose((2, 0, 1)))[0:1] 
        else:
            # Skip if the image format is unexpected
            print(f"Warning: Skipping {p} due to unexpected dimensions.")
            continue
            
        # Normalize and Binarize (Assuming your mask pixels are 0 or 255)
        m_torch = (m_torch / 255.0)
        m_torch = (m_torch > 0.5).float() # Binarize to 0.0 or 1.0

        # --- 3. Accumulate counts ---
        total_pos += m_torch.sum().item()
        total_pixels += m_torch.numel()

    except Exception as e:
        print(f"Error processing {p}: {e}")
        continue

# --- 4. Final Calculation ---
if total_pixels == 0:
    print("Error: No images were successfully processed.")
else:
    frac_pos = total_pos / total_pixels
    # Avoid division by zero if somehow no positive pixels were found
    if total_pos > 0:
        ratio_bg_pos = (total_pixels - total_pos) / total_pos
        print("-" * 30)
        print("✅ Imbalance Calculation Complete")
        print(f"Total Positive Pixels (Vessels): {int(total_pos):,}")
        print(f"Total Pixels Sampled: {int(total_pixels):,}")
        print("-" * 30)
        print(f"Positive fraction (Vessels): {frac_pos:.6f}")
        print(f"Background/positive ratio ≈ {ratio_bg_pos:.4f}")
        print(f"Recommended pos_weight: {round(ratio_bg_pos)}")
    else:
        print("Warning: Found zero positive pixels in all masks.")