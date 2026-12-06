---
title: SurfaceGuard AI
emoji: 🛡️
colorFrom: blue
colorTo: green
sdk: gradio
sdk_version: 5.23.0
app_file: app.py
pinned: false
---

# SurfaceGuard AI: Industrial Steel Surface Defect Segmentation

**IIT Madras BS in Data Science & Applications | Deep Learning & Generative AI Project (T3-2026)**
**Author:** Devodita Chakravarty (`23f3004233`)
**Champion Model:** SegFormer MiT-B5 (`256 x 800`, 3-Channel CLAHE + Sobel)
**Kaggle Public Leaderboard Score:** `0.70470` (Pass Cutoff: `0.6500`)

### Features
- Pixel-level multi-label segmentation for all 4 industrial steel defect classes (`defect_a`, `defect_b`, `defect_c`, `defect_d`).
- 3-channel domain engineering (`Raw Grayscale + CLAHE Contrast + Sobel Edge Gradient`) at `256 x 800` resolution.
- Two-stage post-processing funnel: Auxiliary Classifier Gate (`tau_gate`) + Per-Class Segmentation Thresholds (`tau_seg`) + Argmax Exclusivity + Connected Component Analysis (`scipy.ndimage.label`).
- Optional Dual-Fold Bagging (Fold 0 + Fold 1) and 4-Pass Dihedral (`D4`) Test-Time Augmentation.
- Competition-compliant column-major (Fortran order) RLE export.
