"""SurfaceGuard AI - Gradio App for Hugging Face Spaces (Free CPU Basic tier).

IIT Madras BS in Data Science and Applications
Deep Learning & Generative AI Project (T3-2026)
Author: Devodita Chakravarty (Roll No: 23f3004233)
"""

from __future__ import annotations

from pathlib import Path
import time

import gradio as gr
import numpy as np
import pandas as pd
try:
    import spaces
except ImportError:
    class _DummySpaces:
        @staticmethod
        def GPU(*args, **kwargs):
            def decorator(fn):
                return fn
            return decorator
    spaces = _DummySpaces()

import model_utils as mu

EXAMPLES_DIR = Path(__file__).parent / "examples"
EXAMPLE_FILES = sorted(str(p) for p in EXAMPLES_DIR.glob("*.jpg")) if EXAMPLES_DIR.exists() else []


@spaces.GPU(duration=60)
def inspect_steel_strip(
    image: np.ndarray | None,
    use_ensemble: bool,
    use_tta: bool,
    sensitivity: float,
    area_mult: float,
):
    if image is None:
        empty_df = pd.DataFrame(columns=["Defect", "Description", "Detected", "Gate Prob", "Max Pixel Prob", "Area (px)", "Area (%)"])
        return "Upload a steel surface strip or click one of the example images below.", None, None, empty_df, ""

    t0 = time.perf_counter()
    device = mu.get_device()
    gray_128, tensor = mu.preprocess_for_model3(image)

    try:
        model0 = mu.load_segformer_model("fold0", device=device)
        p_seg, p_cls = mu.predict_single_model(model0, tensor, use_tta=use_tta)

        if use_ensemble:
            model1 = mu.load_segformer_model("fold1", device=device)
            p_seg1, p_cls1 = mu.predict_single_model(model1, tensor, use_tta=use_tta)
            p_seg = 0.50 * p_seg + 0.50 * p_seg1
            p_cls = 0.50 * p_cls + 0.50 * p_cls1
    except Exception as exc:
        err_msg = (
            f"### Model Loading Error\n"
            f"Could not load checkpoint from `{mu.MODEL_REPO_ID}`.\n\n"
            f"**Details:** `{type(exc).__name__}: {exc}`\n\n"
            f"Make sure you uploaded the `.pth` checkpoint(s) to your Hugging Face Model Repo "
            f"and set `MODEL_REPO_ID` in your Space Settings -> Variables."
        )
        empty_df = pd.DataFrame(columns=["Defect", "Description", "Detected", "Gate Prob", "Max Pixel Prob", "Area (px)", "Area (%)"])
        return err_msg, None, None, empty_df, ""

    masks = mu.post_process_4class(p_seg, p_cls, sensitivity=sensitivity, area_mult=area_mult)
    overlay_img = mu.render_overlay(gray_128, masks)
    heatmap_img = mu.render_probability_panel(gray_128, p_seg)
    elapsed = time.perf_counter() - t0

    rows = []
    rle_lines = ["defect_type,mask_rle"]
    detected_names = []
    total_pixels = mu.HEIGHT * mu.WIDTH

    for c, name in enumerate(mu.CLASS_NAMES):
        area_px = int(masks[c].sum())
        detected = area_px > 0
        if detected:
            detected_names.append(f"`{name}` ({area_px} px)")
        rle = mu.rle_encode(masks[c]) if detected else ""
        rle_lines.append(f"{name},{rle if rle else ' '}")
        rows.append({
            "Defect": name,
            "Description": mu.CLASS_DESCRIPTIONS[name],
            "Detected": "YES" if detected else "No",
            "Gate Prob": round(float(p_cls[c]), 4),
            "Max Pixel Prob": round(float(p_seg[c].max()), 4),
            "Area (px)": area_px,
            "Area (%)": round(100.0 * area_px / total_pixels, 3),
        })

    mode_str = "Dual-Fold Ensemble (Fold 0 + Fold 1)" if use_ensemble else "Single Model (Fold 0)"
    tta_str = " + 4-Pass D4 TTA" if use_tta else ""

    if detected_names:
        verdict = (
            f"### Defect(s) Detected: {', '.join(detected_names)}\n"
            f"**Mode:** {mode_str}{tta_str} | **Device:** `{device}` | **Inference time:** `{elapsed:.2f}s`"
        )
    else:
        verdict = (
            f"### Clean Steel Surface (No Defects Reported)\n"
            f"**Mode:** {mode_str}{tta_str} | **Device:** `{device}` | **Inference time:** `{elapsed:.2f}s`"
        )

    return verdict, overlay_img, heatmap_img, pd.DataFrame(rows), "\n".join(rle_lines)


PROGRESSION_DF = pd.DataFrame([
    {"Model": "Model 1: Scratch ResUNet-SE", "Resolution": "128 x 800", "Loss": "Class-Weighted BCE + Soft Dice", "Kaggle Public Score": 0.48289},
    {"Model": "Model 2: Pretrained ResNet-34 FPN", "Resolution": "128 x 800", "Loss": "Multi-Task Focal + Dice + Aux BCE", "Kaggle Public Score": 0.53050},
    {"Model": "Model 3: SegFormer MiT-B5 (Fold 0)", "Resolution": "256 x 800", "Loss": "Positive-Masked Focal Tversky + Aux BCE", "Kaggle Public Score": 0.69022},
    {"Model": "Model 3: SegFormer MiT-B5 (Dual-Fold + 4-Pass TTA)", "Resolution": "256 x 800", "Loss": "Positive-Masked Focal Tversky + Aux BCE", "Kaggle Public Score": 0.70470},
])


with gr.Blocks(title="SurfaceGuard AI | Steel Defect Segmentation", theme=gr.themes.Soft()) as demo:
    gr.Markdown(
        """
        # SurfaceGuard AI: Industrial Steel Surface Defect Segmentation
        **IIT Madras BS in Data Science & Applications | Deep Learning & Generative AI Project (T3-2026)**
        **Author:** Devodita Chakravarty (`23f3004233`) | **Champion Model:** SegFormer MiT-B5 (`256x800`, 3-Channel CLAHE + Sobel) | **Kaggle Public LB:** `0.70470`

        **Color Legend:** Red = `defect_a` (Pits) | Orange = `defect_b` (Hairline Scratches) | Green = `defect_c` (Oxide Scale) | Blue = `defect_d` (Broad Gouges)
        """
    )

    with gr.Tabs():
        with gr.Tab("Inspect Steel Strip"):
            with gr.Row():
                with gr.Column(scale=1):
                    input_img = gr.Image(label="Upload Steel Strip Image (800 x 128)", type="numpy")
                    with gr.Accordion("Inference & Post-Processing Controls", open=True):
                        use_ensemble = gr.Checkbox(label="Use Dual-Fold Ensemble (Fold 0 + Fold 1)", value=False)
                        use_tta = gr.Checkbox(label="Enable 4-Pass Dihedral (D4) TTA (slower on CPU)", value=False)
                        sensitivity = gr.Slider(-0.20, 0.20, value=0.0, step=0.02, label="Threshold Sensitivity (+ finds more defects)")
                        area_mult = gr.Slider(0.0, 3.0, value=1.0, step=0.1, label="Minimum Connected-Component Area Multiplier")
                    run_btn = gr.Button("Run Defect Inspection", variant="primary")

                with gr.Column(scale=2):
                    verdict_md = gr.Markdown("Upload an image or click an example strip below to run segmentation.")
                    overlay_out = gr.Image(label="Predicted Defect Overlay (128 x 800)", type="numpy")
                    results_table = gr.Dataframe(label="Per-Class Detection Summary", interactive=False)

            with gr.Accordion("Per-Class Probability Heatmaps & Competition RLE Output", open=False):
                heatmap_out = gr.Image(label="Raw Probability Heatmaps (All 4 Defect Classes)", type="numpy")
                rle_out = gr.Textbox(label="Competition RLE Output (Column-Major Fortran Order)", lines=5, show_copy_button=True)

            if EXAMPLE_FILES:
                gr.Examples(
                    examples=[[f, False, False, 0.0, 1.0] for f in EXAMPLE_FILES],
                    inputs=[input_img, use_ensemble, use_tta, sensitivity, area_mult],
                    label="Built-in Competition Examples (Click to Load)",
                )

            run_btn.click(
                fn=inspect_steel_strip,
                inputs=[input_img, use_ensemble, use_tta, sensitivity, area_mult],
                outputs=[verdict_md, overlay_out, heatmap_out, results_table, rle_out],
            )

        with gr.Tab("Architecture & Benchmarks"):
            gr.Markdown(
                """
                ### End-to-End Pipeline
                1. **Domain-Engineered 3-Channel Input:** Synthesizes `[Raw Grayscale, CLAHE Local Contrast, Sobel Edge Gradient]` and doubles vertical resolution from `128x800` to `256x800` so 11 px thin scratches survive deep encoder downsampling.
                2. **SegFormer MiT-B5 Backbone + All-MLP Decoder:** 82M-parameter hierarchical Vision Transformer with positional-free Mix-FFN (`3x3` depthwise convs) and an auxiliary image-level classification head.
                3. **Positive-Masked Focal Tversky Loss:** Asymmetric penalty (`alpha=0.30, beta=0.70`) penalizes missed defects `2.33x` harder than false alarms, computed strictly on defect-positive slices alongside Pixel Focal Loss and Auxiliary Classification BCE.
                4. **Two-Stage Post-Processing Funnel:** Hard auxiliary classifier gate (`tau_gate`), per-class segmentation thresholds (`tau_seg`), argmax pixel mutual exclusivity, and Connected Component Analysis (`scipy.ndimage.label`) noise pruning.
                """
            )
            gr.Dataframe(value=PROGRESSION_DF, label="Iterative Experimental Progression (Kaggle Public LB)", interactive=False)


if __name__ == "__main__":
    demo.launch()
