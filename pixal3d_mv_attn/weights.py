"""Download and strictly load only the two trained modules-only checkpoints."""
import hashlib
import json
from pathlib import Path

import torch
from huggingface_hub import snapshot_download
from safetensors.torch import load_file

from .attention import GatedProjectAttention

MODEL_ID = "hammershock/pixal3d-mv-attn"
STAGES = {'geometry': 'shape_slat_flow_model_1024', 'material': 'tex_slat_flow_model_1024'}
SHAPES = {
    'proj_linear.weight': (1536, 2048),
    'view_gate.image_proj.weight': (64, 2048), 'view_gate.image_proj.bias': (64,),
    'view_gate.token_proj.weight': (64, 1536), 'view_gate.ray_proj.weight': (64, 6),
    'view_gate.score.weight': (1, 64), 'view_gate.score.bias': (1,),
}


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(8 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def resolve_weights(path_or_repo=MODEL_ID, revision=None):
    path = Path(path_or_repo)
    if not path.is_dir():
        path = Path(snapshot_download(path_or_repo, revision=revision,
                    allow_patterns=['config.json', 'geometry.safetensors', 'material.safetensors']))
    config = json.loads((path / 'config.json').read_text())
    if config['architecture'] != 'pixal3d-mv-attn-v1':
        raise ValueError("Unsupported adapter architecture")
    for stage in STAGES:
        info = config['weights'][stage]
        if info['file'] != f'{stage}.safetensors':
            raise ValueError("Unexpected weight filename")
        weight = path / info['file']
        if weight.stat().st_size != info['bytes'] or sha256(weight) != info['sha256']:
            raise ValueError(f"Checksum mismatch: {weight}")
    return path, config


def load_stage(model, path, chunk_tokens=2048):
    if len(model.blocks) != 30 or getattr(model, 'image_attn_mode', None) != 'proj':
        raise ValueError("Expected the official 30-block Pixal3D-MV projection model")
    state = load_file(str(path), device='cpu')
    expected = {f'native.blocks.{i}.cross_attn.{suffix}': shape
                for i in range(30) for suffix, shape in SHAPES.items()}
    if state.keys() != expected.keys():
        raise ValueError("Missing or unexpected trained parameters")
    for name, value in state.items():
        if tuple(value.shape) != expected[name] or value.dtype != torch.float32 or not torch.isfinite(value).all():
            raise ValueError(f"Invalid tensor: {name}")
    for block in model.blocks:
        if isinstance(block.cross_attn, GatedProjectAttention):
            raise ValueError("Adapters are already installed")
        block.cross_attn = GatedProjectAttention(block.cross_attn, chunk_tokens)
    parameters = dict(model.named_parameters())
    with torch.no_grad():
        for name, value in state.items():
            target = parameters[name.removeprefix('native.')]
            if target.shape != value.shape or target.dtype != torch.float32:
                raise ValueError(f"Incompatible model parameter: {name}")
            target.copy_(value)
    model.eval().requires_grad_(False)
