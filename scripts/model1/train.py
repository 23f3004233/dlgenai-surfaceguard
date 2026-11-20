"""
Training pipeline for Model 1 Scratch ResUNet.
Implements compound BCE plus Soft Dice loss, cosine scheduling, and evaluation.
"""
import time
import numpy as np
import pandas as pd
from pathlib import Path
from tqdm.auto import tqdm
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torch.optim.lr_scheduler import CosineAnnealingWarmRestarts
from sklearn.model_selection import StratifiedKFold

from .model import ScratchResUNet
from .dataset import IndustrialDataset, get_train_transforms, get_valid_transforms

try:
    from kaggle_secrets import UserSecretsClient
    import wandb
    wandb_key = UserSecretsClient().get_secret("WANDB_API_KEY")
    wandb.login(key=wandb_key)
    WANDB_ACTIVE = True
except Exception:
    WANDB_ACTIVE = False


class ClassWeightedCompoundLoss(nn.Module):
    def __init__(self, class_weights=None, smooth=1.0, device="cuda"):
        super().__init__()
        self.smooth = smooth
        weights = class_weights or [1.0, 1.0, 1.0, 1.0]
        self.weights = torch.tensor(weights, dtype=torch.float32).view(1, 4, 1, 1).to(device)
        self.bce = nn.BCEWithLogitsLoss(reduction="none")

    def forward(self, logits, targets):
        bce_loss = (self.bce(logits, targets) * self.weights).mean()

        probs = torch.sigmoid(logits)
        num_classes = probs.size(1)
        probs_f = probs.view(probs.size(0), num_classes, -1)
        targets_f = targets.view(targets.size(0), num_classes, -1)

        inter = (probs_f * targets_f).sum(dim=-1)
        card = probs_f.sum(dim=-1) + targets_f.sum(dim=-1)
        dice = (2.0 * inter + self.smooth) / (card + self.smooth)
        dice_loss = 1.0 - dice.mean()

        return 0.5 * bce_loss + 0.5 * dice_loss


def evaluate_metrics(all_probs, all_targets, class_thresholds=None):
    thresholds = class_thresholds or [0.45, 0.35, 0.50, 0.45]
    fg_dices, clean_specs, empty_accs = [], [], []

    for i in range(len(all_probs)):
        for c in range(4):
            gt = all_targets[i, c] > 0.5
            pred = all_probs[i, c] >= thresholds[c]
            pred_s = pred.sum()
            gt_s = gt.sum()

            if gt_s > 0:
                fg_dices.append((2.0 * np.logical_and(pred, gt).sum()) / (pred_s + gt_s + 1e-8))
            else:
                clean_specs.append(1.0 - (pred_s / float(pred.size)))
                empty_accs.append(1.0 if pred_s == 0 else 0.0)

    m_dice = float(np.mean(fg_dices)) if fg_dices else 0.0
    m_spec = float(np.mean(clean_specs)) if clean_specs else 1.0
    m_empty = float(np.mean(empty_accs)) if empty_accs else 1.0
    score = 0.70 * m_dice + 0.20 * m_spec + 0.10 * m_empty
    return {"foreground_dice": m_dice, "false_positive_score": m_spec, "empty_accuracy": m_empty, "weighted_score": score}


def run_training(data_dir="/kaggle/input/competitions/industrial-surface-defect-detection/public", epochs=10, batch_size=8, lr=3e-4):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data_path = Path(data_dir)
    train_csv = data_path / "train.csv"
    train_dir = data_path / "train"

    raw_df = pd.read_csv(train_csv)
    class_names = ["defect_a", "defect_b", "defect_c", "defect_d"]

    pivoted = []
    for img_id, grp in raw_df.groupby("image_id"):
        row = {"image_id": img_id}
        sig = []
        for d in class_names:
            sub = grp[grp["defect_type"] == d]
            rle = sub["mask_rle"].values[0] if len(sub) > 0 else ""
            has_d = 1 if (pd.notna(rle) and str(rle).strip()) else 0
            row[f"{d}_rle"] = rle
            row[f"{d}_has"] = has_d
            sig.append(str(has_d))
        row["signature"] = "".join(sig)
        pivoted.append(row)

    df_pivoted = pd.DataFrame(pivoted)
    sig_counts = df_pivoted["signature"].value_counts()
    df_pivoted["strat_key"] = df_pivoted["signature"].apply(lambda s: s if sig_counts[s] >= 10 else "rare")

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    train_idx, val_idx = next(skf.split(df_pivoted, df_pivoted["strat_key"]))
    train_df = df_pivoted.iloc[train_idx].reset_index(drop=True)
    val_df = df_pivoted.iloc[val_idx].reset_index(drop=True)

    train_loader = DataLoader(
        IndustrialDataset(train_df, train_dir, class_names, transforms=get_train_transforms()),
        batch_size=batch_size,
        shuffle=True,
        num_workers=2
    )
    val_loader = DataLoader(
        IndustrialDataset(val_df, train_dir, class_names, transforms=get_valid_transforms()),
        batch_size=batch_size,
        shuffle=False,
        num_workers=2
    )

    model = ScratchResUNet(in_channels=3, num_classes=4).to(device)
    criterion = ClassWeightedCompoundLoss(class_weights=[1.5, 3.5, 1.0, 1.5], device=device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = CosineAnnealingWarmRestarts(optimizer, T_0=epochs, eta_min=1e-6)
    scaler = torch.amp.GradScaler(enabled=(device.type == "cuda"))

    ckpt_dir = Path("/kaggle/working/checkpoints")
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    best_ckpt = ckpt_dir / "model1_scratch_best.pth"
    best_score = 0.0

    if WANDB_ACTIVE:
        import wandb
        wandb.init(project="23f3004233-t32026", name="Model1_Scratch_ResUNet_SE", reinit="finish_previous")

    for epoch in range(1, epochs + 1):
        t0 = time.time()
        model.train()
        running_loss = 0.0

        for images, masks, _ in tqdm(train_loader, desc=f"Epoch {epoch:02d}/{epochs:02d}"):
            images, masks = images.to(device), masks.to(device)
            optimizer.zero_grad(set_to_none=True)

            with torch.amp.autocast(device_type="cuda", enabled=(device.type == "cuda")):
                logits = model(images)
                loss = criterion(logits, masks)

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
            scaler.step(optimizer)
            scaler.update()
            running_loss += loss.item() * images.size(0)

        scheduler.step()
        train_loss = running_loss / len(train_loader.dataset)

        model.eval()
        val_probs, val_targets = [], []
        with torch.no_grad():
            for images, masks, _ in val_loader:
                images = images.to(device)
                with torch.amp.autocast(device_type="cuda", enabled=(device.type == "cuda")):
                    logits = model(images)
                val_probs.append(torch.sigmoid(logits).cpu().numpy())
                val_targets.append(masks.numpy())

        val_metrics = evaluate_metrics(np.concatenate(val_probs, axis=0), np.concatenate(val_targets, axis=0))
        elapsed = time.time() - t0

        if WANDB_ACTIVE:
            import wandb
            wandb.log({"epoch": epoch, "train_loss": train_loss, **val_metrics})

        if val_metrics["weighted_score"] > best_score:
            best_score = val_metrics["weighted_score"]
            torch.save(model.state_dict(), best_ckpt)

        print(f"Epoch {epoch:02d}/{epochs:02d} [{elapsed:.1f}s] | Loss: {train_loss:.4f} | "
              f"Dice: {val_metrics['foreground_dice']:.4f} | Score: {val_metrics['weighted_score']:.4f} (Best: {best_score:.4f})")

    if WANDB_ACTIVE:
        import wandb
        wandb.finish()


if __name__ == "__main__":
    run_training()
