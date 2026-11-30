"""Sparse projection of each view, matching the trained 1024 conditioning path."""
import torch

from .attention import ProjectedViews, plucker_rays


@torch.no_grad()
def project_views(extractor, images, c2w, distance, fov, scale, coords):
    from pixal3d.trainers.flow_matching.mixins.image_conditioned_proj import (
        compute_relative_calc_mat, project_points_to_image_batch, sample_features,
    )
    if images.shape[0] != 1 or not 1 <= images.shape[1] <= 6:
        raise ValueError("This release accepts one asset with 1-6 posed views")
    if coords.ndim != 2 or coords.shape[1] != 4 or not len(coords) or (coords[:, 0] != 0).any():
        raise ValueError("Expected nonempty single-asset sparse coordinates")
    if extractor.image_size != 1024 or extractor.grid_resolution != 64:
        raise ValueError("The released adapters require the 1024 / grid-64 stages")
    if tuple(extractor.naf_target_size) != (512, 512):
        raise ValueError("Both trained stages use NAF target size 512")
    xyz = coords[:, 1:].long()
    if xyz.min() < 0 or xyz.max() >= 64:
        raise ValueError("Sparse coordinates outside grid 64")
    features = torch.cat([extractor.extract_features(extractor.transform(im[None]))
                          for im in images[0]])
    if features.shape[1] != 4101 or features.shape[2] != 1024:
        raise ValueError("Expected DINOv3 ViT-L/16 with four register tokens")
    global_features = features[:, :5].mean(0, keepdim=True)
    patches = features[:, 5:].reshape(images.shape[1], 64, 64, 1024)
    grid = extractor.proj_grid
    matrices = compute_relative_calc_mat(c2w, distance, grid.front_view_transform_matrix)
    index = (xyz[:, 0] * 64 + xyz[:, 1]) * 64 + xyz[:, 2]
    extractor._load_naf()
    per_view = []
    with torch.autocast(device_type=images.device.type, enabled=False):
        points = grid.grid_points[index].float() / scale.reshape(-1)[0].float() / 2
        for v in range(images.shape[1]):
            patch = patches[v].permute(2, 0, 1)[None].float()
            uv, _, _ = project_points_to_image_batch(points[None], matrices[:, v], fov[:, v], 1024)
            query = (uv + .5) / 1024 * 2 - 1
            low = sample_features(patch, query).squeeze(0).T
            high = extractor.naf_model(images[0, v][None].float(), patch, (512, 512))
            per_view.append(torch.cat((low, sample_features(high, query).squeeze(0).T), -1))
        mean = per_view[0].contiguous().clone()
        for value in per_view[1:]:
            mean.add_(value)
        mean.div_(len(per_view))
        views = ProjectedViews(torch.stack(per_view, dim=-2),
                               plucker_rays(points, matrices[0, :, :3, 3].float()), mean)
    return {'cond': {'global': global_features, 'proj': views},
            'neg_cond': {'global': torch.zeros_like(global_features), 'proj': views.unconditional()}}
