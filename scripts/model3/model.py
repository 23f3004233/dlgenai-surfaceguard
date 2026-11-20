"""
Model 3: SegFormer MiT B5 Transformer Architecture and Positive Masked Focal Tversky Loss.
"""
import torch
import torch.nn as nn
import segmentation_models_pytorch as smp


def build_segformer_model(encoder_name="mit_b5", num_classes=4, in_channels=3, encoder_weights="imagenet"):
    segformer_cls = getattr(smp, "Segformer", getattr(smp, "SegFormer", None))
    if segformer_cls is not None:
        model = segformer_cls(
            encoder_name=encoder_name,
            encoder_weights=encoder_weights,
            in_channels=in_channels,
            classes=num_classes,
            aux_params=dict(pooling="avg", dropout=0.3, classes=num_classes)
        )
    else:
        model = smp.Unet(
            encoder_name=encoder_name,
            encoder_weights=encoder_weights,
            in_channels=in_channels,
            classes=num_classes,
            aux_params=dict(pooling="avg", dropout=0.3, classes=num_classes)
        )
    return model


class BinaryFocalLoss(nn.Module):
    def __init__(self, alpha=0.25, gamma=2.0, class_weights=None):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.class_weights = class_weights

    def forward(self, logits, targets):
        bce = nn.functional.binary_cross_entropy_with_logits(logits, targets, reduction="none")
        p = torch.sigmoid(logits)
        pt = p * targets + (1.0 - p) * (1.0 - targets)
        focal_term = (1.0 - pt).pow(self.gamma)
        alpha_term = self.alpha * targets + (1.0 - self.alpha) * (1.0 - targets)
        loss = alpha_term * focal_term * bce
        if self.class_weights is not None:
            w = self.class_weights.to(logits.device).view(1, -1, 1, 1)
            loss = loss * w
        return loss.mean()


class PositiveMaskedFocalTverskyLoss(nn.Module):
    def __init__(self, alpha=0.30, beta=0.70, gamma=1.33, class_weights=None, cls_aux_weight=0.35, smooth=1.0):
        super().__init__()
        self.alpha = alpha
        self.beta = beta
        self.gamma = gamma
        self.cls_aux_weight = cls_aux_weight
        self.smooth = smooth
        weights = class_weights or [1.2, 3.5, 0.8, 2.5]
        self.register_buffer("class_weights", torch.tensor(weights, dtype=torch.float32))
        self.focal_loss = BinaryFocalLoss(alpha=0.25, gamma=2.0, class_weights=self.class_weights)
        self.cls_bce = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([1.5, 4.0, 1.0, 3.0]))

    def forward(self, seg_logits, masks, cls_logits, labels):
        focal_loss = self.focal_loss(seg_logits, masks)
        p = torch.sigmoid(seg_logits)
        g = masks

        b, c, h, w = p.shape
        p_flat = p.reshape(b, c, -1)
        g_flat = g.reshape(b, c, -1)

        tp = (p_flat * g_flat).sum(dim=2)
        fp = (p_flat * (1.0 - g_flat)).sum(dim=2)
        fn = ((1.0 - p_flat) * g_flat).sum(dim=2)

        tversky = (tp + self.smooth) / (tp + self.alpha * fp + self.beta * fn + self.smooth)
        focal_tversky = (1.0 - tversky).pow(self.gamma)

        has_mask = (g_flat.sum(dim=2) > 0).float()
        active_tversky = focal_tversky * has_mask * self.class_weights.view(1, -1)
        tversky_loss = active_tversky.sum() / (has_mask.sum() + 1e-6)

        cls_loss = self.cls_bce(cls_logits, labels) if cls_logits is not None else torch.tensor(0.0, device=seg_logits.device)
        total_loss = 0.40 * focal_loss + 0.60 * tversky_loss + self.cls_aux_weight * cls_loss
        return total_loss, {"loss_total": total_loss.item(), "loss_focal": focal_loss.item(), "loss_tversky": tversky_loss.item()}
