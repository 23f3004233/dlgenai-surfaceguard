"""
Training pipeline for Model 2 ResNet34 FPN.
Implements two phase training with backbone freezing and differential learning rates.
"""
import time
import numpy as np
import pandas as pd
from pathlib import Path
from tqdm.auto import tqdm
import torch
from torch.utils.data import DataLoader
from sklearn.model_selection import StratifiedKFold

from .model import build_fpn_model, MultiTaskFocalDiceLoss
from .dataset import FPNDataset, get_train_transforms, get_valid_transforms

try:
    from kaggle_secrets import UserSecretsClient
    import wandb
    wandb_key = UserSecretsClient().get_secret("WANDB_API_KEY")
    wandb.login(key=wandb_key)
    WANDB_ACTIVE = True
except Exception:
    WANDB_ACTIVE = False


def evaluate_fpn(model, loader, device, cls_gate_thresholds=None, class_thresholds=None, min_component_size=None):
    model.eval()
    cls_gates = cls_gate_thresholds or [0.40, 0.30, 0.45, 0.40]
    seg_th = class_thresholds or [0.45, 0.38, 0.50, 0.45]
    min_sz = min_component_size or [40, 80, 40, 70]

    all_seg_probs, all_cls_probs, all_targets = [], [], []
    with torch.no_grad():
        for images, masks, labels in loader:
            images = images.to(device)
            with torch.amp.autocast(device_type="cuda", enabled=(device.type == "cuda")):
                seg_logits, cls_logits = model(images)
            all_seg_probs.append(torch.sigmoid(seg_logits).cpu().numpy())
            all_cls_probs.append(torch.sigmoid(cls_logits).cpu().numpy())
            all_targets.append(masks.numpy())

    seg_p = np.concatenate(all_seg_probs, axis=0)
    cls_p = np.concatenate(all_cls_probs, axis=0)
    gt_p = np.concatenate(all_targets, axis=0)

    fg_dices, clean_specs, empty_accs = [], [], []
    from scipy.ndimage import label as scipy_label

    for i in range(len(seg_p)):
        for c in range(4):
            gt = gt_p[i, c] > 0.5
            if cls_p[i, c] < cls_gates[c]:
                pred = np.zeros_like(gt, dtype=bool)
            else:
                pred = seg_p[i, c] >= seg_th[c]
                if pred.any() and min_sz[c] > 0:
                    labeled, num_f = scipy_label(pred)
                    for f_idx in range(1, num_f + 1):
                        comp = (labeled == f_idx)
                        if comp.sum() < min_sz[c]:
                            pred[comp] = False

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


def run_training(data_dir="/kaggle/input/competitions/industrial-surface-defect-detection/public", epochs_warmup=2, epochs_fine=8, batch_size=8):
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
        FPNDataset(train_df, train_dir, class_names, transforms=get_train_transforms()),
        batch_size=batch_size,
        shuffle=True,
        num_workers=2
    )
    val_loader = DataLoader(
        FPNDataset(val_df, train_dir, class_names, transforms=get_valid_transforms()),
        batch_size=batch_size,
        shuffle=False,
        num_workers=2
    )

    model = build_fpn_model(num_classes=4, in_channels=3, encoder_weights="imagenet").to(device)
    criterion = MultiTaskFocalDiceLoss(cls_weight=0.4)
    scaler = torch.amp.GradScaler(enabled=(device.type == "cuda"))

    ckpt_dir = Path("/kaggle/working/checkpoints")
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    best_ckpt = ckpt_dir / "model2_fpn_best.pth"
    best_score = 0.0

    if WANDB_ACTIVE:
        import wandb
        wandb.init(project="23f3004233-t32026", name="Model2_Pretrained_ResNet34_FPN", reinit="finish_previous")

    # Phase 1: Frozen backbone warmup
    print(f"Phase 1: Warmup for {epochs_warmup} epochs")
    for param in model.encoder.parameters():
        param.requires_grad = False

    warmup_opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=3e-4, weight_decay=1e-4)

    for epoch in range(1, epochs_warmup + 1):
        model.train()
        for images, masks, labels in tqdm(train_loader, desc=f"Warmup {epoch:02d}/{epochs_warmup:02d}"):
            images, masks, labels = images.to(device), masks.to(device), labels.to(device)
            warmup_opt.zero_grad(set_to_none=True)

            with torch.amp.autocast(device_type="cuda", enabled=(device.type == "cuda")):
                seg_logits, cls_logits = model(images)
                loss = criterion(seg_logits, masks, cls_logits, labels)

            scaler.scale(loss).backward()
            scaler.step(warmup_opt)
            scaler.update()

        metrics = evaluate_fpn(model, val_loader, device)
        print(f"Warmup Epoch {epoch:02d} | Score: {metrics['weighted_score']:.4f}")

    # Phase 2: Unfrozen fine tuning
    print(f"Phase 2: Fine tuning for {epochs_fine} epochs")
    for param in model.encoder.parameters():
        param.requires_grad = True

    fine_opt = torch.optim.AdamW([
        {"params": model.encoder.parameters(), "lr": 3e-5},
        {"params": [p for n, p in model.named_parameters() if not n.startswith("encoder.")], "lr": 3e-4}
    ], weight_decay=1e-4)

    for epoch in range(1, epochs_fine + 1):
        t0 = time.time()
        model.train()
        running_loss = 0.0

        for images, masks, labels in tqdm(train_loader, desc=f"Fine {epoch:02d}/{epochs_fine:02d}"):
            images, masks, labels = images.to(device), masks.to(device), labels.to(device)
            fine_opt.zero_grad(set_to_none=True)

            with torch.amp.autocast(device_type="cuda", enabled=(device.type == "cuda")):
                seg_logits, cls_logits = model(images)
                loss = criterion(seg_logits, masks, cls_logits, labels)

            scaler.scale(loss).backward()
            scaler.step(fine_opt)
            scaler.update()
            running_loss += loss.item() * images.size(0)

        metrics = evaluate_fpn(model, val_loader, device)
        elapsed = time.time() - t0

        if WANDB_ACTIVE:
            import wandb
            wandb.log({"epoch": epochs_warmup + epoch, "loss": running_loss / len(train_loader.dataset), **metrics})

        if metrics["weighted_score"] > best_score:
            best_score = metrics["weighted_score"]
            torch.save(model.state_dict(), best_ckpt)

        print(f"Fine Epoch {epoch:02d}/{epochs_fine:02d} [{elapsed:.1f}s] | Score: {metrics['weighted_score']:.4f} (Best: {best_score:.4f})")

    if WANDB_ACTIVE:
        import wandb
        wandb.finish()


if __name__ == "__main__":
    run_training()
