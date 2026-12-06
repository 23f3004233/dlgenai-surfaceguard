"""Inference, domain engineering, post-processing, and visualization for SurfaceGuard AI."""

from __future__ import annotations

import os
from pathlib import Path
import threading

import cv2
import numpy as np
from scipy.ndimage import label as scipy_label
import torch
import torch.nn.functional as F
import segmentation_models_pytorch as smp
from huggingface_hub import hf_hub_download

# Model and dataset constants
HEIGHT = 128
WIDTH = 800
HEIGHT_M3 = 256
NUM_CLASSES = 4
CLASS_NAMES = ["defect_a", "defect_b", "defect_c", "defect_d"]
CLASS_DESCRIPTIONS = {
    "defect_a": "Pitted surface patches",
    "defect_b": "Hairline longitudinal scratches",
    "defect_c": "Oxide scale clusters",
    "defect_d": "Broad surface gouges",
}
CLASS_COLORS_RGB = {
    "defect_a": (239, 68, 68),    # Red
    "defect_b": (245, 158, 11),   # Orange
    "defect_c": (16, 185, 129),   # Green
    "defect_d": (59, 130, 246),   # Blue
}

# Tuned competition post-processing defaults (Model 3 SegFormer MiT-B5)
DEFAULT_CLS_GATES = [0.30, 0.25, 0.25, 0.25]
DEFAULT_SEG_THS = [0.45, 0.30, 0.50, 0.45]
DEFAULT_MIN_AREAS = [40, 80, 40, 70]

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(3, 1, 1)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(3, 1, 1)

# Hugging Face Model Repo configuration (set MODEL_REPO_ID in Space Variables/Secrets)
MODEL_REPO_ID = os.environ.get("MODEL_REPO_ID", "23F3004233/surfaceguard-segformer-b5")
FOLD0_FILENAME = os.environ.get("FOLD0_FILENAME", "model3_segformer_b5_256x800_best.pth")
FOLD1_FILENAME = os.environ.get("FOLD1_FILENAME", "model3_segformer_b5_256x800_fold1_best.pth")
HF_TOKEN = os.environ.get("HF_TOKEN", None)

_MODEL_CACHE: dict[str, torch.nn.Module] = {}
_CACHE_LOCK = threading.Lock()
_CLAHE = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 8))


def get_device() -> torch.device:
    """Resolve CUDA lazily inside @spaces.GPU calls (required by HF ZeroGPU)."""
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def build_engineered_3channel(img_gray: np.ndarray) -> np.ndarray:
    """Synthesize 3-channel steel input: [Raw Grayscale, CLAHE Contrast, Sobel Gradient]."""
    ch0 = img_gray
    ch1 = _CLAHE.apply(img_gray)
    grad_x = cv2.Sobel(img_gray, cv2.CV_32F, 1, 0, ksize=3)
    grad_y = cv2.Sobel(img_gray, cv2.CV_32F, 0, 1, ksize=3)
    grad_mag = cv2.magnitude(grad_x, grad_y)
    ch2 = cv2.normalize(grad_mag, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    return np.dstack([ch0, ch1, ch2])


def preprocess_for_model3(img_rgb_or_gray: np.ndarray) -> tuple[np.ndarray, torch.Tensor]:
    """Convert any uploaded image into (128x800 grayscale, 1x3x256x800 normalized tensor)."""
    if img_rgb_or_gray.ndim == 3:
        img_gray = cv2.cvtColor(img_rgb_or_gray, cv2.COLOR_RGB2GRAY)
    else:
        img_gray = img_rgb_or_gray.copy()

    if img_gray.dtype != np.uint8:
        img_gray = cv2.normalize(img_gray, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)

    # Standardize display strip to competition resolution (128x800)
    gray_128 = cv2.resize(img_gray, (WIDTH, HEIGHT), interpolation=cv2.INTER_AREA if img_gray.shape[0] > HEIGHT else cv2.INTER_LINEAR)

    # Build 3-channel engineered input and upscale vertically to 256x800 for MiT-B5
    img_3ch = build_engineered_3channel(gray_128)
    img_256 = cv2.resize(img_3ch, (WIDTH, HEIGHT_M3), interpolation=cv2.INTER_LINEAR)

    # Normalize with ImageNet stats and convert to (1, 3, 256, 800) float32 tensor
    arr = img_256.astype(np.float32).transpose(2, 0, 1) / 255.0
    arr = (arr - IMAGENET_MEAN) / IMAGENET_STD
    tensor = torch.from_numpy(arr).unsqueeze(0)
    return gray_128, tensor


def _resolve_checkpoint(filename: str) -> str:
    """Look for local checkpoint first, otherwise download from Hugging Face Hub."""
    local_candidates = [
        Path(__file__).parent / filename,
        Path(__file__).parent / "checkpoints" / filename,
        Path(__file__).parent.parent / filename,
    ]
    for cand in local_candidates:
        if cand.exists():
            return str(cand)

    return hf_hub_download(
        repo_id=MODEL_REPO_ID,
        filename=filename,
        token=HF_TOKEN,
    )


def load_segformer_model(fold_key: str = "fold0", device: torch.device | None = None) -> torch.nn.Module:
    """Build and cache SegFormer MiT-B5 model for fold0 or fold1 (moved to device on demand)."""
    device = device or get_device()
    with _CACHE_LOCK:
        if fold_key in _MODEL_CACHE:
            return _MODEL_CACHE[fold_key].to(device)

        filename = FOLD0_FILENAME if fold_key == "fold0" else FOLD1_FILENAME
        ckpt_path = _resolve_checkpoint(filename)

        segformer_cls = getattr(smp, "Segformer", getattr(smp, "SegFormer", None))
        model = segformer_cls(
            encoder_name="mit_b5",
            encoder_weights=None,
            in_channels=3,
            classes=NUM_CLASSES,
            aux_params=dict(pooling="avg", dropout=0.3, classes=NUM_CLASSES),
        )
        state = torch.load(ckpt_path, map_location="cpu")
        model.load_state_dict(state)
        model.eval()

        _MODEL_CACHE[fold_key] = model
        return model.to(device)


@torch.no_grad()
def predict_single_model(model: torch.nn.Module, x: torch.Tensor, use_tta: bool = False) -> tuple[np.ndarray, np.ndarray]:
    """Run forward pass (with optional 4-pass Dihedral TTA) and resize probabilities to 128x800."""
    device = next(model.parameters()).device
    x = x.to(device)
    views = [None, [3], [2], [2, 3]] if use_tta else [None]
    seg_sum = None
    cls_sum = None

    for dims in views:
        x_in = torch.flip(x, dims) if dims else x
        out = model(x_in)
        seg_logits, cls_logits = out if isinstance(out, tuple) else (out, None)

        p_seg = torch.sigmoid(seg_logits)
        if dims:
            p_seg = torch.flip(p_seg, dims)
        p_cls = torch.sigmoid(cls_logits) if cls_logits is not None else p_seg.amax(dim=(2, 3))

        seg_sum = p_seg if seg_sum is None else seg_sum + p_seg
        cls_sum = p_cls if cls_sum is None else cls_sum + p_cls

    seg_avg = seg_sum / float(len(views))
    cls_avg = cls_sum / float(len(views))

    if seg_avg.shape[-2:] != (HEIGHT, WIDTH):
        seg_avg = F.interpolate(seg_avg, size=(HEIGHT, WIDTH), mode="bilinear", align_corners=False)

    return seg_avg.squeeze(0).cpu().numpy(), cls_avg.squeeze(0).cpu().numpy()


def rle_encode(mask: np.ndarray) -> str:
    """Encode a 2D binary mask into Kaggle column-major (Fortran) 1-based RLE."""
    dots = mask.flatten(order="F")
    if not dots.any():
        return ""
    padded = np.pad(dots, (1, 1))
    starts = np.where((padded[:-1] == 0) & (padded[1:] == 1))[0] + 1
    ends = np.where((padded[:-1] == 1) & (padded[1:] == 0))[0] + 1
    lengths = ends - starts
    runs = np.empty(len(starts) * 2, dtype=int)
    runs[0::2] = starts
    runs[1::2] = lengths
    return " ".join(map(str, runs))


def post_process_4class(
    prob_maps: np.ndarray,
    cls_probs: np.ndarray,
    sensitivity: float = 0.0,
    area_mult: float = 1.0,
) -> np.ndarray:
    """Two-stage gating + argmax exclusivity + Connected Component Analysis pruning."""
    gate_ths = [float(np.clip(g - sensitivity, 0.05, 0.95)) for g in DEFAULT_CLS_GATES]
    seg_ths = [float(np.clip(t - sensitivity, 0.05, 0.95)) for t in DEFAULT_SEG_THS]
    min_areas = [int(round(a * area_mult)) for a in DEFAULT_MIN_AREAS]

    active_probs = np.zeros_like(prob_maps)
    for c in range(NUM_CLASSES):
        if cls_probs[c] >= gate_ths[c]:
            active_probs[c] = np.where(prob_maps[c] >= seg_ths[c], prob_maps[c], 0.0)

    best_class = np.argmax(active_probs, axis=0)
    max_prob = np.max(active_probs, axis=0)

    final_masks = np.zeros((NUM_CLASSES, HEIGHT, WIDTH), dtype=np.uint8)
    for c in range(NUM_CLASSES):
        binary_mask = ((best_class == c) & (max_prob > 0)).astype(np.uint8)
        if binary_mask.any() and min_areas[c] > 0:
            labeled, num_features = scipy_label(binary_mask)
            for idx in range(1, num_features + 1):
                blob = (labeled == idx)
                if blob.sum() < min_areas[c]:
                    binary_mask[blob] = 0
        final_masks[c] = binary_mask

    return final_masks


def render_overlay(gray_128: np.ndarray, masks: np.ndarray, alpha: float = 0.48) -> np.ndarray:
    """Render semi-transparent color-coded defect overlays with crisp contours."""
    rgb = cv2.cvtColor(gray_128, cv2.COLOR_GRAY2RGB).astype(np.float32)
    for c, name in enumerate(CLASS_NAMES):
        m = masks[c].astype(bool)
        if not m.any():
            continue
        color = np.array(CLASS_COLORS_RGB[name], dtype=np.float32)
        rgb[m] = rgb[m] * (1.0 - alpha) + color * alpha
        contours, _ = cv2.findContours(masks[c], cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(rgb, contours, -1, tuple(float(v) for v in color), 1)
    return np.clip(rgb, 0, 255).astype(np.uint8)


def render_probability_panel(gray_128: np.ndarray, prob_maps: np.ndarray) -> np.ndarray:
    """Stack 4 color-mapped probability heatmaps vertically with class labels."""
    base_rgb = cv2.cvtColor(gray_128, cv2.COLOR_GRAY2RGB)
    panels = []
    for c, name in enumerate(CLASS_NAMES):
        p_u8 = np.round(np.clip(prob_maps[c], 0.0, 1.0) * 255.0).astype(np.uint8)
        heat_bgr = cv2.applyColorMap(p_u8, cv2.COLORMAP_INFERNO)
        heat_rgb = cv2.cvtColor(heat_bgr, cv2.COLOR_BGR2RGB)
        blended = cv2.addWeighted(base_rgb, 0.45, heat_rgb, 0.55, 0)
        # Clean label tag in top-left corner
        cv2.rectangle(blended, (6, 6), (220, 30), (15, 23, 42), -1)
        cv2.putText(
            blended,
            f"{name} (max={prob_maps[c].max():.2f})",
            (12, 23),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.52,
            (255, 255, 255),
            1,
            cv2.LINE_AA,
        )
        panels.append(blended)
    return np.vstack(panels)
