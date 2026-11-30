# Pixal3D-MV-Attn

Learned multi-view fusion for [Pixal3D-MV](https://github.com/TencentARC/Pixal3D), producing a textured 1024-resolution asset from **1–6 calibrated images**.

## Changes from Pixal3D-MV

- Replace uniform averaging of projected view features with **additive attention at each sparse token and DiT block**, in **Shape1024 and Tex1024**. Scores combine the current 3D token, projected image features, and camera Plücker rays; softmax runs over the input views.
- Train the new attention modules and fine-tune the existing `proj_linear.weight`. Its bias, the other backbone parameters, SS, Shape512, DINOv3, NAF, and VAEs remain frozen.
- Retain the official global image attention, cascade, samplers, and PBR export. Both trained stages use 1024 input images and **512 NAF features**, matching training; official Tex1024 otherwise uses NAF size 1024. There is no null-view, depth, or temporal branch.

Training uses static metallic-roughness PBR assets from Training-50K, random reference views, and 1–6 conditioning views. New parameters use learning rate `1e-4`; projection weights use `2e-5`. This is a research checkpoint; improved generation quality has not yet been established by a completed benchmark.

## Setup

Use Linux with CUDA and first install the [official Pixal3D dependencies](https://github.com/TencentARC/Pixal3D#-getting-started), including TRELLIS.2, NAF, and native mesh operations. Keep the upstream checkout separate:

```bash
git clone https://github.com/TencentARC/Pixal3D.git
git -C Pixal3D checkout f7cf38429b0bd264f1995f0f8743a88b1c728b94
git clone https://github.com/hammershock/pixal3d-mv-attn.git
cd pixal3d-mv-attn
pip install -e .
```

## Inference

```bash
python inference.py --pixal3d-root ../Pixal3D \
  --views-dir /path/to/views --output output.glb
```

Weights download automatically from [hammershock/pixal3d-mv-attn](https://huggingface.co/hammershock/pixal3d-mv-attn), along with the official base weights and feature extractors. Stage-wise GPU loading is the default; `--all-on-gpu` keeps all models resident. Set `ATTN_BACKEND=sdpa` if FlashAttention is unavailable. `--weights` and `--base-path` also accept local weight directories. The native CUDA pipeline is required; CPU-only inference is not supported.

The input directory contains square RGBA images (or RGB images already composited on black) and `transforms.json`:

```json
{
  "camera_angle_x": 0.691111,
  "mesh_scale": 1.0,
  "frames": [{
    "file_path": "view00.png",
    "transform_matrix": [[1,0,0,0],[0,0,-1,-2],[0,1,0,0],[0,0,0,1]]
  }]
}
```

Add up to six frames with their actual camera poses. Matrices are Blender/NeRF camera-to-world transforms: Z-up world, camera looks along −Z with +Y up. Horizontal FOV is in radians, globally or per frame. **Frame 0 defines the reference frame**; reorder frames to choose it. Use mutually consistent poses, framing, and `mesh_scale` from the renderer. Images are resized without cropping, alpha is composited on black, and no background removal is applied. `--num-views N` takes the first N frames. Output follows the official reference-view/export coordinates, not necessarily the original asset's world frame.

## Weights

Each stage contains 210 FP32 tensors: **6.90M new attention parameters + 94.37M fine-tuned projection parameters**. `geometry.safetensors` and `material.safetensors` are **405.10 MB each (810.20 MB total)**. Projection weights are full replacement values, not deltas. Optimizer state, frozen base weights, and training data are excluded. Checksums and the base-model revision are in the HF `config.json`.

Verified against the training implementation on CPU and with one complete six-view, 1024-resolution inference and textured GLB export on an A100. Anonymous automatic weight download and checksums were also verified. This is an engineering smoke test, not a quality benchmark.

MIT license. Built on [Pixal3D](https://github.com/TencentARC/Pixal3D) and [TRELLIS.2](https://github.com/microsoft/TRELLIS.2); their dependencies and pretrained models retain their respective licenses. Native GLB export includes an empty-boundary/empty-loop guard for CuMesh.
