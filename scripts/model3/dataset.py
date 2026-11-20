"""
Dataset and domain engineering pipeline for Model 3 SegFormer MiT B5.
Synthesizes 3 channel input: raw grayscale, CLAHE local contrast, and Sobel gradient magnitude.
"""
import cv2
import numpy as np
import pandas as pd
from pathlib import Path
import torch
from torch.utils.data import Dataset
import albumentations as A
from albumentations.pytorch import ToTensorV2

clahe_builder = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 8))


def build_engineered_3channel(img_gray):
    ch0 = img_gray
    ch1 = clahe_builder.apply(img_gray)
    grad_x = cv2.Sobel(img_gray, cv2.CV_32F, 1, 0, ksize=3)
    grad_y = cv2.Sobel(img_gray, cv2.CV_32F, 0, 1, ksize=3)
    grad_mag = cv2.magnitude(grad_x, grad_y)
    ch2 = cv2.normalize(grad_mag, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    return np.dstack([ch0, ch1, ch2])


def rle_decode(rle_str, height=128, width=800):
    if not rle_str or pd.isna(rle_str) or str(rle_str).strip() == "":
        return np.zeros((height, width), dtype=np.uint8)
    s = str(rle_str).strip().split()
    starts = [int(float(x)) - 1 for x in s[0::2]]
    lengths = [int(float(x)) for x in s[1::2]]
    img = np.zeros(height * width, dtype=np.uint8)
    for lo, l in zip(starts, lengths):
        img[lo:lo + l] = 1
    return img.reshape((height, width), order="F")


def rle_encode(mask):
    dots = mask.flatten(order="F")
    if not dots.any():
        return " "
    runs = np.where(dots[1:] != dots[:-1])[0] + 2
    runs = np.concatenate([[1] if dots[0] else [], runs, [len(dots) + 1] if dots[-1] else []])
    starts = runs[::2]
    lengths = runs[1::2] - starts
    return " ".join(f"{int(float(s))} {int(float(l))}" for s, l in zip(starts, lengths))


def get_train_transforms(image_h=256, image_w=800):
    return A.Compose([
        A.Resize(height=image_h, width=image_w, interpolation=cv2.INTER_LINEAR),
        A.HorizontalFlip(p=0.5),
        A.VerticalFlip(p=0.5),
        A.ShiftScaleRotate(shift_limit=0.03, scale_limit=0.05, rotate_limit=0, border_mode=cv2.BORDER_REFLECT, p=0.4),
        A.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
        ToTensorV2()
    ])


def get_valid_transforms(image_h=256, image_w=800):
    return A.Compose([
        A.Resize(height=image_h, width=image_w, interpolation=cv2.INTER_LINEAR),
        A.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
        ToTensorV2()
    ])


class UpscaledDefectDataset(Dataset):
    def __init__(self, df, img_dir, class_names, transforms=None):
        self.df = df
        self.img_dir = Path(img_dir)
        self.class_names = class_names
        self.transforms = transforms
        self.image_ids = df["image_id"].values
        self.cls_labels = df[[f"{d}_has" for d in class_names]].values.astype(np.float32)
        self.rle_arrays = [df[f"{d}_rle"].values for d in class_names]

    def __len__(self):
        return len(self.image_ids)

    def __getitem__(self, idx):
        img_id = self.image_ids[idx]
        img_path = str(self.img_dir / f"{img_id}.jpg")
        img_gray = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
        if img_gray is None:
            img_gray = np.zeros((128, 800), dtype=np.uint8)

        img_3ch = build_engineered_3channel(img_gray)

        masks = np.zeros((128, 800, len(self.class_names)), dtype=np.uint8)
        for c_idx in range(len(self.class_names)):
            rle_val = self.rle_arrays[c_idx][idx]
            if pd.notna(rle_val) and str(rle_val).strip():
                masks[:, :, c_idx] = rle_decode(str(rle_val), 128, 800)

        if self.transforms:
            augmented = self.transforms(image=img_3ch, mask=masks)
            img_tensor = augmented["image"]
            mask_tensor = augmented["mask"].permute(2, 0, 1).contiguous().float()
        else:
            img_tensor = torch.from_numpy(img_3ch.transpose(2, 0, 1)).float() / 255.0
            mask_tensor = torch.from_numpy(masks.transpose(2, 0, 1)).contiguous().float()

        label_tensor = torch.tensor(self.cls_labels[idx], dtype=torch.float32)
        return img_tensor, mask_tensor, label_tensor, img_id
