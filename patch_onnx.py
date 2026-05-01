"""
Patch base SmolVLM-256M ONNX files with TGIF fine-tuned weights.

Downloads the base model's ONNX files from HuggingFace, replaces weights
with the TGIF fine-tuned model's weights, and uploads the result.

Same approach used for the distilled model (Patricijia/smolvlm-gif-descriptor).
"""

import os
import sys
import numpy as np
import onnx
from onnx import numpy_helper
import torch
from safetensors.torch import load_file
from huggingface_hub import hf_hub_download, HfApi

# ── Config ────────────────────────────────────────────────────
TGIF_MODEL_PATH = "/home/patricija/Desktop/Thesis/smolvlm_tgif_model/smolvlm_tgif/final"
BASE_REPO = "HuggingFaceTB/SmolVLM-256M-Instruct"
TARGET_REPO = "Patricijia/smolvlm-tgif-gif-descriptor"
WORK_DIR = "/home/patricija/Desktop/Thesis/smolvlm_tgif_model/onnx_patched"

# Which ONNX variants to patch (the ones the extension uses)
ONNX_FILES = [
    "onnx/decoder_model_merged.onnx",
    "onnx/embed_tokens.onnx",
    "onnx/vision_encoder.onnx",
    # fp16 variants
    "onnx/decoder_model_merged_fp16.onnx",
    "onnx/embed_tokens_fp16.onnx",
    "onnx/vision_encoder_fp16.onnx",
    # quantized variants
    "onnx/decoder_model_merged_quantized.onnx",
    "onnx/embed_tokens_quantized.onnx",
    "onnx/vision_encoder_quantized.onnx",
]

os.makedirs(WORK_DIR, exist_ok=True)

# ── Step 1: Load TGIF fine-tuned weights ──────────────────────
print("=" * 60)
print("STEP 1: Loading TGIF fine-tuned weights...")
print("=" * 60)

safetensors_path = os.path.join(TGIF_MODEL_PATH, "model.safetensors")
tgif_weights = load_file(safetensors_path)
print(f"  Loaded {len(tgif_weights)} tensors from {safetensors_path}")

# Build a name mapping: PyTorch name → numpy array
# SmolVLM weight names look like: model.vision_model.encoder.layers.0.self_attn.q_proj.weight
pt_weights = {}
for name, tensor in tgif_weights.items():
    pt_weights[name] = tensor.float().numpy()

print(f"  Sample weight names:")
for name in list(pt_weights.keys())[:5]:
    print(f"    {name}: {pt_weights[name].shape}")


# ── Step 2: Download and patch ONNX files ─────────────────────
print(f"\n{'=' * 60}")
print("STEP 2: Downloading base ONNX and patching weights...")
print("=" * 60)


def build_vision_matmul_map(onnx_model):
    """Build a mapping from unnamed onnx::MatMul_XXXX to PyTorch vision weight names."""
    from onnx import numpy_helper
    matmul_names = []
    for init in onnx_model.graph.initializer:
        arr = numpy_helper.to_array(init)
        if arr.size > 100 and "MatMul" in init.name:
            matmul_names.append(init.name)

    mapping = {}
    # Per layer: q_proj, k_proj, v_proj, out_proj, fc1, fc2
    proj_names = [
        "self_attn.q_proj.weight", "self_attn.k_proj.weight",
        "self_attn.v_proj.weight", "self_attn.out_proj.weight",
        "mlp.fc1.weight", "mlp.fc2.weight",
    ]

    for i, onnx_name in enumerate(matmul_names):
        layer_idx = i // 6
        proj_idx = i % 6
        if i < len(matmul_names) - 1 or proj_idx < len(proj_names):
            # Regular layer weight
            if proj_idx < len(proj_names):
                pt_name = f"model.vision_model.encoder.layers.{layer_idx}.{proj_names[proj_idx]}"
                mapping[onnx_name] = pt_name
        # Last one might be connector projection
        if i == len(matmul_names) - 1 and i % 6 == 0:
            mapping[onnx_name] = "model.connector.modality_projection.proj.weight"

    return mapping


def onnx_to_pt_name(onnx_name, onnx_file, vision_matmul_map=None):
    """Map ONNX initializer names to PyTorch state_dict names."""
    name = onnx_name

    # Skip constants and caches
    if "constant" in name.lower() or "cache" in name.lower():
        return None

    basename = os.path.basename(onnx_file)

    if "decoder" in basename:
        # Decoder ONNX: model.layers.0.attn.q_proj.MatMul.weight
        # PyTorch:      model.text_model.layers.0.self_attn.q_proj.weight
        name = name.replace(".MatMul.weight", ".weight")
        name = name.replace(".attn.", ".self_attn.")
        if name.startswith("model.layers."):
            name = "model.text_model.layers." + name[len("model.layers."):]
        elif name == "model.norm.weight":
            name = "model.text_model.norm.weight"
        elif name == "lm_head.weight":
            name = "lm_head.weight"

    elif "embed_tokens" in basename:
        # embed_tokens ONNX: weight → model.text_model.embed_tokens.weight
        if name == "weight":
            name = "model.text_model.embed_tokens.weight"

    elif "vision_encoder" in basename:
        # Named weights: add model. prefix
        if name.startswith("vision_model."):
            name = "model." + name
        # Unnamed MatMul weights: use position-based mapping
        elif "MatMul" in name and vision_matmul_map and name in vision_matmul_map:
            name = vision_matmul_map[name]
        elif name.startswith("/"):
            name = name[1:].replace("/", ".")
        else:
            return None

    return name


def patch_onnx_model(onnx_path, output_path, pt_weights):
    """Replace ONNX model weights with PyTorch fine-tuned weights."""
    print(f"\n  Loading: {os.path.basename(onnx_path)}")
    model = onnx.load(onnx_path)

    patched = 0
    skipped = 0
    not_found = 0

    initializers = {init.name: init for init in model.graph.initializer}
    print(f"  ONNX initializers: {len(initializers)}")

    # Build vision MatMul mapping if this is a vision encoder
    vision_matmul_map = None
    if "vision_encoder" in os.path.basename(onnx_path):
        vision_matmul_map = build_vision_matmul_map(model)
        print(f"  Vision MatMul mappings: {len(vision_matmul_map)}")

    for init_name, init in initializers.items():
        pt_name = onnx_to_pt_name(init_name, onnx_path, vision_matmul_map)

        if pt_name is None:
            continue

        if pt_name not in pt_weights:
            not_found += 1
            continue

        pt_array = pt_weights[pt_name]
        onnx_array = numpy_helper.to_array(init)

        # Check shapes match
        if pt_array.shape != onnx_array.shape:
            # ONNX MatMul weights are transposed compared to PyTorch linear
            if len(pt_array.shape) == 2 and pt_array.shape == onnx_array.shape[::-1]:
                pt_array = pt_array.T
            else:
                print(f"    SHAPE MISMATCH: {init_name} ONNX={onnx_array.shape} PT={pt_array.shape}")
                skipped += 1
                continue

        # Match dtype
        if onnx_array.dtype == np.float16:
            pt_array = pt_array.astype(np.float16)
        elif onnx_array.dtype == np.float32:
            pt_array = pt_array.astype(np.float32)

        # Replace the initializer
        new_init = numpy_helper.from_array(pt_array, name=init_name)
        init.CopyFrom(new_init)
        patched += 1

    print(f"  Patched: {patched} | Skipped (shape mismatch): {skipped} | Not in PT: {not_found}")

    onnx.save(model, output_path)
    size_mb = os.path.getsize(output_path) / 1024 / 1024
    print(f"  Saved: {output_path} ({size_mb:.1f} MB)")

    return patched


total_patched = 0
patched_files = []

for onnx_file in ONNX_FILES:
    local_onnx = os.path.join(WORK_DIR, os.path.basename(onnx_file))
    output_onnx = os.path.join(WORK_DIR, os.path.basename(onnx_file))

    # Download from base model
    try:
        print(f"\n  Downloading {onnx_file} from {BASE_REPO}...")
        downloaded = hf_hub_download(
            repo_id=BASE_REPO,
            filename=onnx_file,
            local_dir=WORK_DIR,
            local_dir_use_symlinks=False,
        )
        # Move to flat structure
        if downloaded != local_onnx:
            os.rename(downloaded, local_onnx)
    except Exception as e:
        print(f"  SKIP: {onnx_file} not found in base model ({e})")
        continue

    # Patch weights
    count = patch_onnx_model(local_onnx, output_onnx, pt_weights)
    total_patched += count
    if count > 0:
        patched_files.append(os.path.basename(onnx_file))


# ── Step 3: Copy config files ─────────────────────────────────
print(f"\n{'=' * 60}")
print("STEP 3: Copying config files...")
print("=" * 60)

import shutil
for fname in os.listdir(TGIF_MODEL_PATH):
    if fname.endswith(('.json', '.jinja')):
        src = os.path.join(TGIF_MODEL_PATH, fname)
        dst = os.path.join(WORK_DIR, fname)
        shutil.copy2(src, dst)
        print(f"  {fname}")


# ── Step 4: Upload ────────────────────────────────────────────
print(f"\n{'=' * 60}")
print("STEP 4: Uploading to HuggingFace...")
print("=" * 60)

api = HfApi()

# Upload ONNX files to onnx/ subfolder
onnx_dir = os.path.join(WORK_DIR, "onnx_upload")
os.makedirs(onnx_dir, exist_ok=True)
for f in patched_files:
    src = os.path.join(WORK_DIR, f)
    if os.path.exists(src):
        shutil.copy2(src, os.path.join(onnx_dir, f))

if patched_files:
    api.upload_folder(
        folder_path=onnx_dir,
        repo_id=TARGET_REPO,
        path_in_repo="onnx",
        commit_message="Add ONNX with TGIF fine-tuned weights (patched from base)",
    )
    print(f"  Uploaded {len(patched_files)} ONNX files to {TARGET_REPO}/onnx/")

# Upload config files to root
config_files = [f for f in os.listdir(WORK_DIR) if f.endswith(('.json', '.jinja'))]
if config_files:
    config_dir = os.path.join(WORK_DIR, "config_upload")
    os.makedirs(config_dir, exist_ok=True)
    for f in config_files:
        shutil.copy2(os.path.join(WORK_DIR, f), os.path.join(config_dir, f))
    api.upload_folder(
        folder_path=config_dir,
        repo_id=TARGET_REPO,
        commit_message="Add config files for TGIF model",
    )

print(f"\n{'=' * 60}")
print("DONE!")
print(f"{'=' * 60}")
print(f"  Total tensors patched: {total_patched}")
print(f"  ONNX files patched: {len(patched_files)}")
print(f"  Repo: https://huggingface.co/{TARGET_REPO}")
print(f"{'=' * 60}")
