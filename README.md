# SurfaceGuard AI: Industrial Surface Anomaly Detection & Semantic Segmentation

[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)
[![PyTorch 2.x](https://img.shields.io/badge/PyTorch-2.x-EE4C2C.svg)](https://pytorch.org/)
[![WandB Tracking](https://img.shields.io/badge/Weights%20%26%20Biases-Tracking-FFBE00.svg)](https://wandb.ai/)
[![Kaggle Runtime](https://img.shields.io/badge/Platform-Kaggle%20GPU-20BEFF.svg)](https://www.kaggle.com/)
[![License: Academic](https://img.shields.io/badge/License-Academic-lightgrey.svg)](#license)

**Course:** Deep Learning & Generative AI (Diploma Level, BS in Data Science and Applications)  
**Institution:** Indian Institute of Technology Madras (IIT Madras)  
**Term:** September 2026 (T3-2026)  
**Student Name:** Devodita Chakravarty  
**Student Roll No:** `23f3004233`  
**Weights & Biases Project Entity:** `23f3004233-t32026`  
**Official Kaggle Competition:** Industrial Surface Defect Detection  
**Best Verified Competition Public LB Score:** **0.70470** (Passing Cutoff: 0.6500)  
**Live Interactive Demo (Hugging Face Spaces):** [Try SurfaceGuard AI live](https://huggingface.co/spaces/23F3004233/surfaceguard-ai) (running on ZeroGPU, open for anyone to upload or test steel strips)

---

## 1. Executive Summary & Problem Formulation

In modern manufacturing of cold-rolled steel strips, automated surface inspection systems must simultaneously detect surface anomalies, categorize their defect types, and precisely localize their irregular geometries at the pixel level.

### Key Technical Challenges
1. **Extreme Spatial Aspect Ratio:** Input sheets measure $128 \times 800$ pixels. Standard convolutional downsampling rapidly collapses thin horizontal and vertical micro-scratches into sub-pixel representations at deep feature bottlenecks.
2. **Severe Class Imbalance:** The four target defect classes exhibit extreme distribution skew:
   - `defect_a`: General localized blemishes (~11.2% support).
   - `defect_b`: Elongated fine needle scratches (~2.75% support; most difficult minority class).
   - `defect_c`: Large irregular surface flakes (~35.6% support).
   - `defect_d`: Oxide scale indentations (~24.1% support).
   - Clean background plates constitute 48.42% of test instances.
3. **Multi-Label Co-occurrence:** Single steel plates can exhibit zero, one, or multiple overlapping defect types with discontinuous multi-component morphologies.

### Official Evaluation Metric
Submissions are evaluated on a weighted composite segmentation metric:

$$\text{Final Score} = 0.70 \times \text{Foreground Dice} + 0.20 \times \text{False Positive Score} + 0.10 \times \text{Empty Prediction Accuracy}$$

Where:
- $\text{Foreground Dice} = \frac{2 |X \cap Y|}{|X| + |Y|}$ on image-class slices containing defects.
- $\text{False Positive Score} = 1.0 - \frac{|X|}{\text{Total Pixels}}$ on ground-truth clean plates.
- $\text{Empty Prediction Accuracy} = 1.0$ if an absent defect is predicted completely empty, else $0.0$.

---

## 2. Model Architecture Portfolio

Per course requirements, this repository implements, trains, and benchmarks three distinct model architectures across progressive complexity paradigms:

| Model | Paradigm | Architecture & Backbone | Parameters | Key Innovation | Public LB |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Model 1** | Scratch Built | Multi-Scale ResUNet with Squeeze-and-Excitation | ~7.8M | Custom residual blocks with SE channel attention, no pretraining | 0.48289 |
| **Model 2** | Pretrained CNN | ResNet-34 Feature Pyramid Network (FPN) | ~23.2M | Multi-scale feature pyramids with auxiliary classification head | 0.53000 |
| **Model 3** | SOTA Transformer | SegFormer MiT-B5 ($256 \times 800$) | ~82.0M | Resolution doubling, Positive-Masked Focal Tversky Loss, Dual-Fold Blend | **0.70470** |

### Model 1: Custom Scratch ResUNet-SE
- Built strictly from zero PyTorch primitives without any pretrained weights.
- Employs residual skip connections with embedded Squeeze-and-Excitation (SE) channel recalibration modules ($r=16$) to amplify rare defect features.
- Trained with Class-Weighted Compound Loss (BCE + Soft Dice) heavily weighting minority `defect_b` (3.5x penalty).

### Model 2: Pretrained ResNet-34 FPN
- Integrates ImageNet-pretrained ResNet-34 weights with top-down Feature Pyramid Networks (FPN) to fuse deep semantic contexts with high-resolution low-level edge features.
- Dual-head multi-task architecture: simultaneous dense segmentation mask logits and image-level classification logits.
- Trained using a two-phase protocol (frozen encoder warmup followed by differential learning rates: `3e-5` backbone, `3e-4` decoder).

### Model 3: SOTA SegFormer MiT-B5 (Project Champion: 0.70470 LB)
- **Mix Vision Transformer Backbone (MiT-B5):** 82M parameters with hierarchical multi-level feature representation, free of positional encoding bottlenecks.
- **2x Vertical Resolution Upscaling ($256 \times 800$):** Eliminates the 4-pixel bottleneck by expanding the deep feature map height from 4px to 8px, preserving scratch continuity.
- **3-Channel Domain Engineering:** Transforms raw single-channel steel images into a rich multi-modal tensor:
  - Channel 0: Raw grayscale surface intensity.
  - Channel 1: Contrast Limited Adaptive Histogram Equalization (CLAHE, clipLimit=2.5, grid=8x8).
  - Channel 2: Normalized Sobel edge gradient magnitude ($\sqrt{G_x^2 + G_y^2}$).
- **Positive-Masked Focal Tversky Loss:** $\beta=0.70$ (heavily penalizing false negatives on thin scratches), $\alpha=0.30$, and $\gamma=1.33$.
- **Inference Engine:** 4-Pass Dihedral Group (D4) Test-Time Augmentation (Identity, H-Flip, V-Flip, HV-Flip), Dual-Fold Bagging (Fold 1 + Fold 0), and class-specific calibrated gating.

---

## 3. Experimental Benchmark Dossier

| Iteration | Architecture | Loss Function | Input Size | Val Score | Public LB | Status / Key Finding |
| :---: | :--- | :--- | :---: | :---: | :---: | :--- |
| 01 | Scratch ResUNet-SE | Class-Weighted Compound Loss | $128 \times 800$ | 0.5457 | 0.48289 | **PASSED SCRATCH:** Broke baseline empty collapse |
| 02 | Pretrained ResNet-34 FPN | Multi-Task Focal Dice Loss | $128 \times 800$ | 0.5817 | 0.53000 | **PASSED PRETRAINED:** Pyramids improved large flakes |
| 07 | EfficientNet-B2 U-Net++ | Compound Loss + CoarseDropout | $128 \times 800$ | 0.7038 | 0.64797 | Peak CNN iteration, converged near cutoff |
| 09 | SegFormer MiT-B5 (v24) | Class-Weighted M-Dice + Focal | $128 \times 800$ | 0.7163 | 0.67334 | **OFFICIALLY PASSED 0.6500 CUTOFF** in 18 fine epochs |
| 10 | SegFormer MiT-B5 (v9) | Class-Weighted M-Dice + Focal | $128 \times 800$ | 0.7337 | 0.68388 | 50 Epochs; demonstrated superior attention capability |
| 12 | SegFormer MiT-B5 (v10) | Focal Tversky ($\beta=0.70, \alpha=0.30$) | $128 \times 800$ | 0.7303 | 0.69029 | Broke 0.69 barrier via OOF dynamic threshold search |
| 13 | SegFormer MiT-B5 (v15) | Positive-Masked Focal Tversky | $256 \times 800$ | 0.7433 | 0.70042 | **BROKE 0.70 BARRIER:** Doubled resolution milestone |
| 14 | SegFormer MiT-B5 (Dual-Fold Blend) | Positive-Masked Focal Tversky | $256 \times 800$ | 0.7345 | **0.70470** | **ALL-TIME PROJECT RECORD:** Model 3 Part 1 & Part 2 (Dual-Fold Bagging + D4 TTA) |

---

## 4. Repository Structure

This repository strictly separates modular production scripts, experimental notebooks, and documentation artifacts:

```text
dlgenai-surfaceguard/
├── README.md                                   # Comprehensive project documentation & benchmarks
├── requirements.txt                            # Pinned Python package dependencies
├── data/                                       # Data directory placeholder (CSV annotations)
├── notebooks/                                  # Milestone & end-to-end Kaggle training notebooks
│   ├── milestone1_data_exploration_baseline.ipynb
│   ├── milestone2.ipynb
│   ├── milestone-3_transferlearning_and_augmentation.ipynb
│   ├── milestone4-baseline-and-validation.ipynb
│   └── milestone5-dl-23f3004233-notebook-t32026.ipynb
└── scripts/                                    # Modular Python scripts (per course rubric)
    ├── model1/                                 # Model 1: Scratch ResUNet-SE
    │   ├── __init__.py
    │   ├── dataset.py                          # RLE Fortran codec & Albumentations transforms
    │   ├── model.py                            # Custom ResBlock & SE module definitions
    │   ├── train.py                            # Compound loss training & validation loop
    │   └── inference.py                        # Post-processing, component filter & export
    ├── model2/                                 # Model 2: Pretrained ResNet-34 FPN
    │   ├── __init__.py
    │   ├── dataset.py                          # Stratified multi-label split & CLAHE loader
    │   ├── model.py                            # ResNet-34 FPN with auxiliary classification head
    │   ├── train.py                            # 2-phase differential learning rate training
    │   └── inference.py                        # Dual-task thresholding & submission generator
    └── model3/                                 # Model 3: SOTA SegFormer MiT-B5
        ├── __init__.py
        ├── dataset.py                          # 3-channel domain engineering (Grayscale+CLAHE+Sobel)
        ├── model.py                            # MiT-B5 architecture & Positive-Masked Focal Tversky
        ├── train.py                            # 256x800 resolution training & streaming evaluator
        └── inference.py                        # 4-pass Dihedral TTA & dual-fold ensemble blender
```

---

## 5. Weights & Biases (W&B) Experiment Tracking

All models are tracked under project entity **`23f3004233-t32026`** on Weights & Biases:
- **Tracked Runs:** Over 16 distinct experimental runs logging training loss, step-level focal/tversky components, foreground dice, false positive specificity, empty plate accuracy, and differential learning rates.
- **Metric Comparison:** Validated direct comparisons between Model 1 (Scratch), Model 2 (Pretrained FPN), and Model 3 (SegFormer Transformer), confirming the decisive superiority of Vision Transformers on thin scratch localization.

---

## 6. Installation & Execution Guide

### Local Environment Setup
```bash
# 1. Clone repository
git clone https://github.com/23f3004233/dlgenai-surfaceguard.git
cd dlgenai-surfaceguard

# 2. Create and activate virtual environment
python3 -m venv venv
source venv/bin/activate

# 3. Install dependencies
pip install -r requirements.txt
```

### Running Modular Scripts
Each model folder is independently executable for training and inference:

```bash
# Model 1 (Scratch ResUNet-SE)
python -m scripts.model1.train
python -m scripts.model1.inference

# Model 2 (Pretrained ResNet-34 FPN)
python -m scripts.model2.train
python -m scripts.model2.inference

# Model 3 (SOTA SegFormer MiT-B5)
python -m scripts.model3.train
python -m scripts.model3.inference
```

---

## 7. Submission Artifacts

- **Output File:** `/kaggle/working/submission.csv`
- **Output Schema:** `ID,image_id,defect_type,mask_rle`
- **Row Count:** Exactly 12,000 rows (3,000 test images $\times$ 4 defect classes).
- **Mask Format:** 1-based Fortran column-major run-length encoding; empty masks formatted as `" "`.

---

## 8. Author & Academic Integrity

- **Author:** Devodita Chakravarty
- **Roll Number:** `23f3004233`
- **Program:** BS in Data Science and Applications, IIT Madras
- **Declaration:** All models, loss formulation adaptations, and modular scripts were implemented by the author in adherence to the course honour code.
