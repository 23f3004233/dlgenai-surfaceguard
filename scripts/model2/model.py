"""
Model 2: Pretrained ResNet34 Feature Pyramid Network (FPN) Architecture.
Uses segmentation_models_pytorch with an auxiliary classification head.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
import segmentation_models_pytorch as smp


def build_fpn_model(num_classes=4, in_channels=3, encoder_weights="imagenet"):
    model = smp.FPN(
        encoder_name="resnet34",
        encoder_weights=encoder_weights,
        in_channels=in_channels,
        classes=num_classes,
        aux_params=dict(pooling="avg", dropout=0.3, classes=num_classes)
    )
    return model


class MultiTaskFocalDiceLoss(nn.Module):
    def __init__(self, cls_weight=0.4, smooth=1.0):
        super().__init__()
        self.cls_weight = cls_weight
        self.smooth = smooth
        self.bce = nn.BCEWithLogitsLoss()

    def forward(self, seg_logits, targets, cls_logits, cls_targets):
        bce = F.binary_cross_entropy_with_logits(seg_logits, targets)
        probs = torch.sigmoid(seg_logits)
        inter = (probs * targets).sum(dim=(2, 3))
        card = probs.sum(dim=(2, 3)) + targets.sum(dim=(2, 3))
        dice_loss = 1.0 - ((2.0 * inter + self.smooth) / (card + self.smooth)).mean()

        cls_loss = self.bce(cls_logits, cls_targets)
        return 0.5 * bce + 0.5 * dice_loss + self.cls_weight * cls_loss
