"""
Inference pipeline for Model 3 SegFormer MiT B5.
Implements 4 pass dihedral group test time augmentation, dual fold ensembling, and submission generation.
"""
import cv2
import numpy as np
import pandas as pd
from pathlib import Path
from tqdm.auto import tqdm
from scipy.ndimage import label as scipy_label
import torch
from torch.utils.data import Dataset, DataLoader

from .model import build_segformer_model
from .dataset import build_engineered_3channel, rle_encode, get_valid_transforms


class UpscaledTestDataset(Dataset):
    def __init__(self, ids, test_dir, transforms):
        self.ids = ids
        self.test_dir = Path(test_dir)
        self.transforms = transforms

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, idx):
        img_id = self.ids[idx]
        img_raw = cv2.imread(str(self.test_dir / f"{img_id}.jpg"), cv2.IMREAD_GRAYSCALE)
        if img_raw is None:
            img_raw = np.zeros((128, 800), dtype=np.uint8)
        img_3ch = build_engineered_3channel(img_raw)
        img_t = self.transforms(image=img_3ch)["image"]
        return img_t, img_id


def predict_tta_4pass(net, x):
    out1 = net(x)
    s1, c1 = (out1[0], out1[1]) if isinstance(out1, tuple) else (out1, torch.zeros((x.size(0), 4), device=x.device))
    p_s1, p_c1 = torch.sigmoid(s1), torch.sigmoid(c1)

    x_h = torch.flip(x, dims=[3])
    out2 = net(x_h)
    s2, c2 = (out2[0], out2[1]) if isinstance(out2, tuple) else (out2, torch.zeros((x.size(0), 4), device=x.device))
    p_s2 = torch.flip(torch.sigmoid(s2), dims=[3])
    p_c2 = torch.sigmoid(c2)

    x_v = torch.flip(x, dims=[2])
    out3 = net(x_v)
    s3, c3 = (out3[0], out3[1]) if isinstance(out3, tuple) else (out3, torch.zeros((x.size(0), 4), device=x.device))
    p_s3 = torch.flip(torch.sigmoid(s3), dims=[2])
    p_c3 = torch.sigmoid(c3)

    x_hv = torch.flip(x, dims=[2, 3])
    out4 = net(x_hv)
    s4, c4 = (out4[0], out4[1]) if isinstance(out4, tuple) else (out4, torch.zeros((x.size(0), 4), device=x.device))
    p_s4 = torch.flip(torch.sigmoid(s4), dims=[2, 3])
    p_c4 = torch.sigmoid(c4)

    p_seg = (p_s1 + p_s2 + p_s3 + p_s4) / 4.0
    p_cls = (p_c1 + p_c2 + p_c3 + p_c4) / 4.0
    return p_seg, p_cls


def run_inference(data_dir="/kaggle/input/competitions/industrial-surface-defect-detection/public", ckpt_a_path="/kaggle/working/checkpoints/model3_segformer_b5_256x800_fold1_best.pth", ckpt_b_path=None, out_path="/kaggle/working/submission.csv"):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data_path = Path(data_dir)
    test_dir = data_path / "test"
    sample_sub_csv = data_path / "sample_submission.csv"

    sample_sub = pd.read_csv(sample_sub_csv)
    test_ids = sample_sub["image_id"].drop_duplicates().values
    class_names = ["defect_a", "defect_b", "defect_c", "defect_d"]
    cls_gates = [0.30, 0.25, 0.25, 0.25]
    seg_th = [0.45, 0.30, 0.50, 0.45]
    min_sz = [40, 80, 40, 70]

    test_loader = DataLoader(
        UpscaledTestDataset(test_ids, test_dir, get_valid_transforms(256, 800)),
        batch_size=4,
        shuffle=False,
        num_workers=2
    )

    model_a = build_segformer_model(encoder_name="mit_b5", num_classes=4, in_channels=3, encoder_weights=None).to(device)
    model_a.load_state_dict(torch.load(ckpt_a_path, map_location=device))
    model_a.eval()

    model_b = None
    if ckpt_b_path and Path(ckpt_b_path).exists():
        model_b = build_segformer_model(encoder_name="mit_b5", num_classes=4, in_channels=3, encoder_weights=None).to(device)
        model_b.load_state_dict(torch.load(ckpt_b_path, map_location=device))
        model_b.eval()
        print(f"Ensemble model B loaded from {ckpt_b_path}")

    predictions = {}
    with torch.no_grad():
        for images, ids in tqdm(test_loader, desc="Generating predictions with test time augmentation"):
            images = images.to(device)
            with torch.amp.autocast(device_type="cuda", enabled=(device.type == "cuda")):
                p_seg_a, p_cls_a = predict_tta_4pass(model_a, images)
                if model_b is not None:
                    p_seg_b, p_cls_b = predict_tta_4pass(model_b, images)
                    p_seg_blend = 0.50 * p_seg_a + 0.50 * p_seg_b
                    p_cls_blend = 0.50 * p_cls_a + 0.50 * p_cls_b
                else:
                    p_seg_blend = p_seg_a
                    p_cls_blend = p_cls_a

            p_seg_np = p_seg_blend.cpu().numpy()
            p_cls_np = p_cls_blend.cpu().numpy()

            for b, img_id in enumerate(ids):
                p_seg_128 = np.zeros((4, 128, 800), dtype=np.float32)
                for c in range(4):
                    p_seg_128[c] = cv2.resize(p_seg_np[b, c], (800, 128), interpolation=cv2.INTER_LINEAR)

                max_prob_channel = np.argmax(p_seg_128, axis=0)

                for c, defect in enumerate(class_names):
                    if p_cls_np[b, c] < cls_gates[c]:
                        predictions[(str(img_id), defect)] = ""
                        continue

                    raw_mask = p_seg_128[c] >= seg_th[c]
                    mask = raw_mask & (max_prob_channel == c)

                    if mask.any() and min_sz[c] > 0:
                        labeled, n = scipy_label(mask)
                        for f_idx in range(1, n + 1):
                            comp = (labeled == f_idx)
                            if comp.sum() < min_sz[c]:
                                mask[comp] = False

                    predictions[(str(img_id), defect)] = rle_encode(mask.astype(np.uint8))

    sub_df = pd.read_csv(sample_sub_csv)
    sub_df["mask_rle"] = [predictions.get((str(row.image_id), str(row.defect_type)), "") for row in sub_df.itertuples()]
    sub_df["mask_rle"] = sub_df["mask_rle"].apply(lambda x: " " if str(x).strip() == "" else str(x).strip())

    out_file = Path(out_path)
    out_file.parent.mkdir(parents=True, exist_ok=True)
    sub_df.to_csv(out_file, index=False)
    print(f"Model 3 submission exported to {out_file}")


if __name__ == "__main__":
    run_inference()
