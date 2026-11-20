"""
Training pipeline for Model 3 SegFormer MiT B5.
Implements frozen backbone warmup followed by differential learning rates fine tuning.
"""
import gc
import cv2
import time
import numpy as np
import pandas as pd
from pathlib import Path
from tqdm.auto import tqdm
from scipy.ndimage import label as scipy_label
import torch
from torch.utils.data import DataLoader
from torch.optim.lr_scheduler import CosineAnnealingLR
from sklearn.model_selection import StratifiedKFold

from .model import build_segformer_model, PositiveMaskedFocalTverskyLoss
from .dataset import UpscaledDefectDataset, get_train_transforms, get_valid_transforms

try:
    from kaggle_secrets import UserSecretsClient
    import wandb
    wandb_key = UserSecretsClient().get_secret("WANDB_API_KEY")
    wandb.login(key=wandb_key)
    WANDB_ACTIVE = True
except Exception:
    WANDB_ACTIVE = False


def evaluate_validation_stream(model, loader, device, class_names=None, cls_gate_thresholds=None, class_thresholds=None, min_component_size=None):
    model.eval()
    cls_gates = cls_gate_thresholds or [0.30, 0.25, 0.25, 0.25]
    seg_th = class_thresholds or [0.45, 0.30, 0.50, 0.45]
    min_sz = min_component_size or [40, 80, 40, 70]

    fg_dices, clean_specs, empty_accs = [], [], []

    with torch.no_grad():
        for images, masks, labels, _ in loader:
            images = images.to(device)
            with torch.amp.autocast(device_type="cuda", enabled=(device.type == "cuda")):
                out = model(images)
                if isinstance(out, tuple):
                    seg_logits, cls_logits = out
                else:
                    seg_logits, cls_logits = out, torch.zeros((images.size(0), 4), device=device)

            p_seg = torch.sigmoid(seg_logits).cpu().numpy()
            p_cls = torch.sigmoid(cls_logits).cpu().numpy()
            m_np = masks.numpy()

            for b in range(images.size(0)):
                p_seg_b = np.zeros((4, 128, 800), dtype=np.float32)
                gt_b = np.zeros((4, 128, 800), dtype=bool)
                for c in range(4):
                    p_seg_b[c] = cv2.resize(p_seg[b, c], (800, 128), interpolation=cv2.INTER_LINEAR)
                    gt_b[c] = cv2.resize(m_np[b, c], (800, 128), interpolation=cv2.INTER_NEAREST) > 0.5

                max_prob_channel = np.argmax(p_seg_b, axis=0)
                for c in range(4):
                    gt = gt_b[c]
                    if p_cls[b, c] < cls_gates[c]:
                        pred = np.zeros_like(gt, dtype=bool)
                    else:
                        raw_pred = p_seg_b[c] >= seg_th[c]
                        pred = raw_pred & (max_prob_channel == c)
                        if pred.any() and min_sz[c] > 0:
                            labeled, n = scipy_label(pred)
                            for f_idx in range(1, n + 1):
                                comp = (labeled == f_idx)
                                if comp.sum() < min_sz[c]:
                                    pred[comp] = False

                    gt_s = gt.sum()
                    pred_s = pred.sum()
                    if gt_s > 0:
                        fg_dices.append((2.0 * np.logical_and(pred, gt).sum()) / (pred_s + gt_s + 1e-8))
                    else:
                        clean_specs.append(1.0 - (pred_s / float(pred.size)))
                        empty_accs.append(1.0 if pred_s == 0 else 0.0)

    m_dice = float(np.mean(fg_dices)) if fg_dices else 0.0
    m_spec = float(np.mean(clean_specs)) if clean_specs else 1.0
    m_empty = float(np.mean(empty_accs)) if empty_accs else 1.0
    score = 0.70 * m_dice + 0.20 * m_spec + 0.10 * m_empty
    return score, m_dice, m_spec, m_empty


def run_training(data_dir="/kaggle/input/competitions/industrial-surface-defect-detection/public", fold_index=1, epochs_warmup=2, epochs_fine=26):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data_path = Path(data_dir)
    train_csv = data_path / "train.csv"
    train_dir = data_path / "train"

    raw_df = pd.read_csv(train_csv)
    class_names = ["defect_a", "defect_b", "defect_c", "defect_d"]

    records = []
    for img_id, grp in raw_df.groupby("image_id"):
        row = {"image_id": img_id}
        sig_bits = []
        for d in class_names:
            m = grp[grp["defect_type"] == d]
            rle = m["mask_rle"].values[0] if len(m) > 0 else ""
            has_defect = 1 if (pd.notna(rle) and str(rle).strip() != "") else 0
            row[f"{d}_has"] = has_defect
            row[f"{d}_rle"] = rle if has_defect else ""
            sig_bits.append(str(has_defect))
        row["signature"] = "".join(sig_bits)
        records.append(row)

    df_pivoted = pd.DataFrame(records)
    sig_counts = df_pivoted["signature"].value_counts()
    df_pivoted["strat_key"] = df_pivoted["signature"].apply(lambda s: s if sig_counts[s] >= 10 else "rare")

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    splits = list(skf.split(df_pivoted, df_pivoted["strat_key"]))
    train_idx, val_idx = splits[fold_index]

    train_df = df_pivoted.iloc[train_idx].reset_index(drop=True)
    val_df = df_pivoted.iloc[val_idx].reset_index(drop=True)

    train_loader = DataLoader(
        UpscaledDefectDataset(train_df, train_dir, class_names, transforms=get_train_transforms(256, 800)),
        batch_size=2,
        shuffle=True,
        num_workers=2
    )
    val_loader = DataLoader(
        UpscaledDefectDataset(val_df, train_dir, class_names, transforms=get_valid_transforms(256, 800)),
        batch_size=2,
        shuffle=False,
        num_workers=2
    )

    model = build_segformer_model(encoder_name="mit_b5", num_classes=4, in_channels=3, encoder_weights="imagenet").to(device)
    criterion = PositiveMaskedFocalTverskyLoss(alpha=0.30, beta=0.70, gamma=1.33)
    scaler = torch.amp.GradScaler(enabled=(device.type == "cuda"))

    ckpt_dir = Path("/kaggle/working/checkpoints")
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    best_ckpt = ckpt_dir / f"model3_segformer_b5_256x800_fold{fold_index}_best.pth"
    best_score = 0.0

    if WANDB_ACTIVE:
        import wandb
        wandb.init(project="23f3004233-t32026", name=f"Model3_SegFormer_MiTB5_Fold{fold_index}", reinit="finish_previous")

    # Phase 1: Warmup with frozen encoder
    print(f"Freezing backbone for {epochs_warmup} warmup epochs")
    for param in model.encoder.parameters():
        param.requires_grad = False

    opt_warmup = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=3e-4, weight_decay=1e-4)

    for epoch in range(1, epochs_warmup + 1):
        model.train()
        opt_warmup.zero_grad(set_to_none=True)
        running_loss = 0.0

        for step, (images, masks, labels, _) in enumerate(tqdm(train_loader, desc=f"Warmup {epoch:02d}/{epochs_warmup:02d}")):
            images, masks, labels = images.to(device), masks.to(device), labels.to(device)
            with torch.amp.autocast(device_type="cuda", enabled=(device.type == "cuda")):
                seg, cls = model(images)
                loss, _ = criterion(seg, masks, cls, labels)
                loss_scaled = loss / 8

            scaler.scale(loss_scaled).backward()
            if (step + 1) % 8 == 0 or (step + 1) == len(train_loader):
                scaler.step(opt_warmup)
                scaler.update()
                opt_warmup.zero_grad(set_to_none=True)
            running_loss += loss.item()

        score, dice, spec, empty = evaluate_validation_stream(model, val_loader, device)
        print(f"Warmup Epoch {epoch:02d} | Score: {score:.4f} (Dice: {dice:.4f}, FP: {spec:.4f})")

    # Phase 2: Unfreeze encoder and train with differential learning rates
    print(f"Unfreezing encoder for {epochs_fine} fine epochs")
    for param in model.encoder.parameters():
        param.requires_grad = True

    opt_fine = torch.optim.AdamW([
        {"params": model.encoder.parameters(), "lr": 4e-5},
        {"params": [p for n, p in model.named_parameters() if not n.startswith("encoder.")], "lr": 4e-4}
    ], weight_decay=1e-4)
    sched_fine = CosineAnnealingLR(opt_fine, T_max=epochs_fine, eta_min=1e-6)

    for epoch in range(1, epochs_fine + 1):
        t0 = time.time()
        model.train()
        opt_fine.zero_grad(set_to_none=True)
        train_loss = 0.0

        for step, (images, masks, labels, _) in enumerate(tqdm(train_loader, desc=f"Fine {epoch:02d}/{epochs_fine:02d}")):
            images, masks, labels = images.to(device), masks.to(device), labels.to(device)
            with torch.amp.autocast(device_type="cuda", enabled=(device.type == "cuda")):
                seg, cls = model(images)
                loss, _ = criterion(seg, masks, cls, labels)
                loss_scaled = loss / 8

            scaler.scale(loss_scaled).backward()
            if (step + 1) % 8 == 0 or (step + 1) == len(train_loader):
                scaler.unscale_(opt_fine)
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.5)
                scaler.step(opt_fine)
                scaler.update()
                opt_fine.zero_grad(set_to_none=True)
            train_loss += loss.item()

        sched_fine.step()
        elapsed = time.time() - t0

        score, dice, spec, empty = evaluate_validation_stream(model, val_loader, device)
        is_best = score > best_score
        saved_tag = " [SAVED]" if is_best else ""
        if is_best:
            best_score = score
            torch.save(model.state_dict(), best_ckpt)

        print(f"Fine Epoch {epoch:02d}/{epochs_fine:02d} [{elapsed:.1f}s] | Dice: {dice:.4f} | FP: {spec:.4f} | Score: {score:.4f} (Best: {best_score:.4f}){saved_tag}")

        if WANDB_ACTIVE:
            import wandb
            wandb.log({"epoch": epochs_warmup + epoch, "val_score": score, "val_dice": dice, "val_fp": spec, "val_empty": empty, "best_val_score": best_score})

        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

    if WANDB_ACTIVE:
        import wandb
        wandb.finish()


if __name__ == "__main__":
    run_training()
