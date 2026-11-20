"""
Inference pipeline for Model 1 Scratch ResUNet.
Loads saved checkpoint, predicts on test set, applies component filtering, and exports submission.
"""
import cv2
import numpy as np
import pandas as pd
from pathlib import Path
from tqdm.auto import tqdm
from scipy.ndimage import label as scipy_label
import torch
from torch.utils.data import Dataset, DataLoader

from .model import ScratchResUNet
from .dataset import rle_encode, get_valid_transforms


class TestDataset(Dataset):
    def __init__(self, ids, test_dir, transforms=None):
        self.ids = ids
        self.test_dir = Path(test_dir)
        self.transforms = transforms

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, idx):
        img_id = self.ids[idx]
        img_path = str(self.test_dir / f"{img_id}.jpg")
        img = cv2.imread(img_path)
        if img is None:
            img = np.zeros((128, 800, 3), dtype=np.uint8)
        else:
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

        if self.transforms:
            img = self.transforms(image=img)["image"]
        else:
            img = torch.from_numpy(img.transpose(2, 0, 1)).float() / 255.0
        return img, img_id


def run_inference(data_dir="/kaggle/input/competitions/industrial-surface-defect-detection/public", ckpt_path="/kaggle/working/checkpoints/model1_scratch_best.pth", out_path="/kaggle/working/submission.csv"):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data_path = Path(data_dir)
    test_dir = data_path / "test"
    sample_sub_csv = data_path / "sample_submission.csv"

    sample_sub = pd.read_csv(sample_sub_csv)
    test_ids = sample_sub["image_id"].drop_duplicates().values
    class_names = ["defect_a", "defect_b", "defect_c", "defect_d"]
    class_thresholds = [0.45, 0.35, 0.50, 0.45]
    min_component_size = [40, 80, 40, 70]

    test_loader = DataLoader(
        TestDataset(test_ids, test_dir, transforms=get_valid_transforms()),
        batch_size=8,
        shuffle=False,
        num_workers=2
    )

    model = ScratchResUNet(in_channels=3, num_classes=4).to(device)
    model.load_state_dict(torch.load(ckpt_path, map_location=device))
    model.eval()

    preds = {}
    with torch.no_grad():
        for images, ids in tqdm(test_loader, desc="Model 1 Inference"):
            images = images.to(device)
            with torch.amp.autocast(device_type="cuda", enabled=(device.type == "cuda")):
                logits = model(images)
                probs = torch.sigmoid(logits).cpu().numpy()

            for b, img_id in enumerate(ids):
                for c_idx, defect in enumerate(class_names):
                    bin_mask = probs[b, c_idx] >= class_thresholds[c_idx]

                    if bin_mask.any() and min_component_size[c_idx] > 0:
                        labeled, num_features = scipy_label(bin_mask)
                        for f_idx in range(1, num_features + 1):
                            comp = (labeled == f_idx)
                            if comp.sum() < min_component_size[c_idx]:
                                bin_mask[comp] = False

                    preds[(str(img_id), defect)] = rle_encode(bin_mask.astype(np.uint8))

    sub_df = pd.read_csv(sample_sub_csv)
    sub_df["mask_rle"] = [preds.get((str(row.image_id), str(row.defect_type)), " ") for row in sub_df.itertuples()]
    sub_df["mask_rle"] = sub_df["mask_rle"].apply(lambda x: " " if str(x).strip() == "" else str(x).strip())

    out_file = Path(out_path)
    out_file.parent.mkdir(parents=True, exist_ok=True)
    sub_df.to_csv(out_file, index=False)
    print(f"Model 1 submission exported to {out_file}")


if __name__ == "__main__":
    run_inference()
