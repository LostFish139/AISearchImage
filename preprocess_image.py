import numpy as np
from PIL import Image

def center_crop(img_path, crop_size=224):
    # Step 1: load image
    image = Image.open(img_path).convert("RGB")

    # Step 2: center crop
    w, h = image.size
    left = (w - crop_size) // 2
    top = (h - crop_size) // 2
    right = left + crop_size
    bottom = top + crop_size
    image = image.crop((left, top, right, bottom))  # PIL Image, size (224, 224)

    # Step 3: to_numpy
    image = np.array(image).astype(np.float32) / 255.0  # (H, W, C)

    # Step 4: norm
    mean = np.array([0.485, 0.456, 0.406])
    std  = np.array([0.229, 0.224, 0.225])
    image = (image - mean) / std  # (H, W, C)
    image = image.transpose(2, 0, 1) # (C, H, W)
    return image[None] # (1, C, H, W)

# ************* ToDo, resize short side *************
def resize_short_side(img_path, target_size=224, patch_size = 14):
    image = Image.open(img_path).convert("RGB")
    w, h = image.size
    if w < h:
        new_w = target_size
        new_h = int(h * (target_size / w))
        new_size = max(new_w, new_h)
    else:
        new_h = target_size
        new_w = int(w * (target_size / h))
        new_size = max(new_w, new_h)
    new_w = new_size
    new_h = new_size
    new_w = (new_w // patch_size) * patch_size
    new_h = (new_h // patch_size) * patch_size
    if new_w == 0:
        new_w = patch_size
    if new_h == 0:
        new_h = patch_size
    image = image.resize((new_w, new_h), Image.Resampling.BICUBIC)
    image = np.array(image).astype(np.float32) / 255.0  # (H, W, C)
    mean = np.array([0.485, 0.456, 0.406])
    std = np.array([0.229, 0.224, 0.225])
    image = (image - mean) / std  # (H, W, C)
    image = image.transpose(2, 0, 1)  # (C, H, W)
    return image[None]  # (1, C, H, W)