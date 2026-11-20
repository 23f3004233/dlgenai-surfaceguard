"""
Dataset and augmentation pipeline for Model 2 ResNet34 FPN.
Implements CLAHE contrast enhancement and stratified multi label loading.
"""
import cv2
import numpy as np
import pandas as pd
from pathlib import Path
import torch
from torch.utils.data import Dataset
import albumentations as A
from albumentations.pytorch import ToTensorV2


def rle_decode(rle_str, height=128, width=800):
    mask = np.zeros(height * width, dtype=np.uint8)
    if not isinstance(rle_str, str) or not rle_str.strip():
        return mask.reshape((height, width), order="F")
    values = np.fromstring(rle_str, dtype=np.int64, sep=" ")
    starts = values[0::2] - 1
    lengths = values[1::2]
    ends = starts + lengths
    for start, end in zip(starts, ends):
        mask[start:end] = 1
    return mask.reshape((height, width), order="F")


def rle_encode(mask):
    dots = mask.flatten(order="F")
    if not dots.any():
        return " "
    runs = np.where(dots[1:] != dots[:-1])[0] + 2
    runs = np.concatenate([[1] if dots[0] else [], runs, [len(dots) + 1] if dots[-1] else []]).astype(int)
    runs[1::2] -= runs[::2]
    return " ".join(str(x) for x in runs)


def get_train_transforms():
    return A.Compose([
        A.HorizontalFlip(p=0.5),
        A.VerticalFlip(p=0.5),
        A.CLAHE(clip_limit=2.0, tile_grid_size=(8, 8), p=0.5),
        A.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
        ToTensorV2()
    ])


def get_valid_transforms():
    return A.Compose([
        A.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
        ToTensorV2()
    ])


class FPNDataset(Dataset):
    def __init__(self, df, img_dir, class_names, transforms=None):
        self.df = df
        self.img_dir = Path(img_dir)
        self.class_names = class_names
        self.transforms = transforms
        self.image_ids = df["image_id"].values
        self.rle_arrays = [df[f"{d}_rle"].values for d in class_names]
        self.has_arrays = df[[f"{d}_has" for d in class_names]].values.astype(np.float32)

    def __len__(self):
        return len(self.image_ids)

    def __getitem__(self, idx):
        img_id = self.image_ids[idx]
        img_path = str(self.img_dir / f"{img_id}.jpg")
        img = cv2.imread(img_path)
        if img is None:
            img = np.zeros((128, 800, 3), dtype=np.uint8)
        else:
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

        masks = np.zeros((128, 800, len(self.class_names)), dtype=np.uint8)
        for c_idx in range(len(self.class_names)):
            rle_val = self.rle_arrays[c_idx][idx]
            if pd.notna(rle_val) and str(rle_val).strip():
                masks[:, :, c_idx] = rle_decode(str(rle_val), 128, 800)

        if self.transforms:
            augmented = self.transforms(image=img, mask=masks)
            img = augmented["image"]
            masks = augmented["mask"].permute(2, 0, 1).float()
        else:
            img = torch.from_numpy(img.transpose(2, 0, 1)).float() / 255.0
            masks = torch.from_numpy(masks.transpose(2, 0, 1)).float()

        labels = torch.tensor(self.has_arrays[idx], dtype=torch.float32)
        return img, masks, labels
