"""One-command free Hugging Face deployment script for SurfaceGuard AI.

Creates:
1. A free public Hugging Face Model Repo hosting your Fold 0 and Fold 1 .pth weights.
2. A free public Hugging Face Space (Gradio SDK, CPU Basic) hosting the live web app.

Usage:
    pip install huggingface_hub
    export HF_TOKEN="hf_your_write_token_here"
    export HF_USERNAME="your_hf_username"
    python3 upload_to_hf.py
"""

import os
from pathlib import Path
from huggingface_hub import HfApi

HF_TOKEN = os.environ.get("HF_TOKEN")
HF_USERNAME = os.environ.get("HF_USERNAME")

if not HF_TOKEN or not HF_USERNAME:
    raise SystemExit(
        "Please set both HF_TOKEN (with Write permission) and HF_USERNAME first:\n"
        "  export HF_TOKEN='hf_...'\n"
        "  export HF_USERNAME='your_username'\n"
        "  python3 upload_to_hf.py"
    )

MODEL_REPO_ID = f"{HF_USERNAME}/surfaceguard-segformer-b5"
SPACE_REPO_ID = f"{HF_USERNAME}/surfaceguard-ai"

SPACE_DIR = Path(__file__).parent
ROOT_DIR = SPACE_DIR.parent

CHECKPOINTS = [
    ROOT_DIR / "model3_segformer_b5_256x800_best.pth",
    ROOT_DIR / "model3_segformer_b5_256x800_fold1_best.pth",
]

api = HfApi(token=HF_TOKEN)

# 1. Create Model Repo and upload .pth checkpoints
print(f"[1/4] Creating/verifying Model Repo: {MODEL_REPO_ID}")
api.create_repo(repo_id=MODEL_REPO_ID, repo_type="model", private=False, exist_ok=True)

for ckpt in CHECKPOINTS:
    if not ckpt.exists():
        print(f"  Skipping missing checkpoint: {ckpt}")
        continue
    print(f"  Uploading {ckpt.name} ({ckpt.stat().st_size / 1e6:.1f} MB)...")
    api.upload_file(
        path_or_fileobj=str(ckpt),
        path_in_repo=ckpt.name,
        repo_id=MODEL_REPO_ID,
        repo_type="model",
    )

# 2. Create Gradio Space (Free CPU Basic)
print(f"[2/4] Creating/verifying Gradio Space: {SPACE_REPO_ID}")
api.create_repo(
    repo_id=SPACE_REPO_ID,
    repo_type="space",
    space_sdk="gradio",
    private=False,
    exist_ok=True,
)

# 3. Point Space variable MODEL_REPO_ID to your Model Repo
print(f"[3/4] Setting Space variable MODEL_REPO_ID = {MODEL_REPO_ID}")
api.add_space_variable(repo_id=SPACE_REPO_ID, key="MODEL_REPO_ID", value=MODEL_REPO_ID)

# 4. Upload Space files (excluding this helper script)
print(f"[4/4] Uploading Space app files from {SPACE_DIR}")
api.upload_folder(
    folder_path=str(SPACE_DIR),
    repo_id=SPACE_REPO_ID,
    repo_type="space",
    ignore_patterns=["upload_to_hf.py", "__pycache__/*", "*.pyc"],
)

print("\nDeployment complete!")
print(f"Model Repo: https://huggingface.co/{MODEL_REPO_ID}")
print(f"Live Space: https://huggingface.co/spaces/{SPACE_REPO_ID}")
