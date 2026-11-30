"""Per-token additive view fusion; FP32 scoring with native projection precision."""
from dataclasses import dataclass, replace

import torch
from torch import nn
from torch.nn import functional as F


@dataclass(frozen=True)
class ProjectedViews:
    features: torch.Tensor  # [N, V, 2048]
    plucker: torch.Tensor  # [N, V, 6], in the same frame as projection
    reference_mean: torch.Tensor
    output_dtype: torch.dtype | None = None

    def type(self, dtype):
        # Called by native manual_cast. Fusion must happen before the BF16 cast.
        return replace(self, output_dtype=dtype)

    def unconditional(self):
        return replace(self, features=torch.zeros_like(self.features),
                       reference_mean=torch.zeros_like(self.reference_mean))


def plucker_rays(points, camera_centers):
    delta = points[:, None, :] - camera_centers[None, :, :]
    length = torch.linalg.vector_norm(delta, dim=-1, keepdim=True)
    if not torch.isfinite(length).all() or (length <= 1e-8).any():
        raise ValueError("Degenerate camera-to-token ray")
    direction = delta / length
    moment = torch.linalg.cross(camera_centers[None].expand_as(direction), direction, dim=-1)
    return torch.cat((direction, moment), dim=-1)


class ViewGate(nn.Module):
    def __init__(self, feature_dim=2048, token_dim=1536, hidden_dim=64, chunk_tokens=2048):
        super().__init__()
        if min(feature_dim, token_dim, hidden_dim, chunk_tokens) < 1:
            raise ValueError("Dimensions and chunk size must be positive")
        self.chunk_tokens = chunk_tokens
        self.image_norm = nn.LayerNorm(feature_dim, elementwise_affine=False)
        self.token_norm = nn.LayerNorm(token_dim, elementwise_affine=False)
        self.image_proj = nn.Linear(feature_dim, hidden_dim)
        self.token_proj = nn.Linear(token_dim, hidden_dim, bias=False)
        self.ray_proj = nn.Linear(6, hidden_dim, bias=False)
        self.score = nn.Linear(hidden_dim, 1)
        nn.init.zeros_(self.score.weight)
        nn.init.zeros_(self.score.bias)

    def forward(self, token, views):
        features, rays = views.features, views.plucker
        if token.ndim != 2 or features.shape != (len(token), rays.shape[1], self.image_proj.in_features):
            raise ValueError("Expected aligned sparse tokens and per-view features")
        if rays.shape != (*features.shape[:-1], 6) or features.shape[1] < 1:
            raise ValueError("Invalid Plucker features or empty view set")
        if views.reference_mean.shape != (len(token), features.shape[-1]):
            raise ValueError("Invalid native mean")
        outputs = []
        with torch.autocast(device_type=token.device.type, enabled=False):
            for start in range(0, len(token), self.chunk_tokens):
                end = start + self.chunk_tokens
                values = features[start:end].float()
                query = self.token_proj(self.token_norm(token[start:end].float()))[:, None]
                hidden = (self.image_proj(self.image_norm(values)) + query
                          + self.ray_proj(rays[start:end].float()))
                weights = self.score(F.silu(hidden)).squeeze(-1).softmax(-1)
                uniform = torch.ones_like(weights) / features.shape[1]
                # Preserve native sequential-mean rounding at uniform initialization.
                outputs.append(views.reference_mean[start:end].float()
                               + ((weights - uniform)[..., None] * values).sum(-2))
        return torch.cat(outputs)


class GatedProjectAttention(nn.Module):
    def __init__(self, original, chunk_tokens=2048):
        super().__init__()
        self.cross_attn_block = original.cross_attn_block
        self.proj_linear = original.proj_linear
        self.proj_linear.weight = nn.Parameter(self.proj_linear.weight.detach().float(), requires_grad=False)
        self.view_gate = ViewGate(self.proj_linear.in_features, self.proj_linear.out_features,
                                  chunk_tokens=chunk_tokens).to(self.proj_linear.weight.device)

    def forward(self, x, context):
        global_context, views = ((context['global'], context['proj']) if isinstance(context, dict) else context)
        if not isinstance(views, ProjectedViews):
            raise TypeError("Attention requires calibrated per-view features")
        global_out = self.cross_attn_block(x, global_context)
        sparse = not isinstance(x, torch.Tensor)
        hidden = x.feats if sparse else x
        fused = self.view_gate(hidden, views).to(views.output_dtype or hidden.dtype)
        if self.proj_linear.weight.dtype != fused.dtype:
            bias = self.proj_linear.bias
            local = F.linear(fused, self.proj_linear.weight.to(fused.dtype),
                             None if bias is None else bias.to(fused.dtype))
        else:
            local = self.proj_linear(fused)
        return global_out.replace(global_out.feats + local) if sparse else global_out + local
