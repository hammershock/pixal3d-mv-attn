"""Read calibrated masked images without cropping; export with native postprocessing."""
import json
import math
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from PIL import Image


def load_views(directory, num_views=None):
    directory = Path(directory)
    meta = json.loads((directory / 'transforms.json').read_text())
    frames = meta['frames']
    if num_views is not None:
        if not 1 <= num_views <= len(frames):
            raise ValueError("num_views must be between 1 and the number of available frames")
        frames = frames[:num_views]
    if not 1 <= len(frames) <= 6:
        raise ValueError("Expected 1-6 views")
    c2w = torch.tensor([fr['transform_matrix'] for fr in frames], dtype=torch.float32)[None]
    fov = torch.tensor([fr.get('camera_angle_x', meta.get('camera_angle_x', float('nan')))
                        for fr in frames], dtype=torch.float32)[None]
    scale = float(meta.get('mesh_scale', 1.0))
    if c2w.shape != (1, len(frames), 4, 4) or not torch.isfinite(c2w).all():
        raise ValueError("Expected finite 4x4 camera-to-world matrices")
    if not torch.isfinite(fov).all() or (fov <= 0).any() or (fov >= math.pi).any():
        raise ValueError("camera_angle_x must be in radians, between 0 and pi")
    if not math.isfinite(scale) or scale <= 0:
        raise ValueError("mesh_scale must be positive")
    images = {512: [], 1024: []}
    for frame in frames:
        with Image.open(directory / frame['file_path']) as image:
            if image.width != image.height:
                raise ValueError("Use square calibrated images; resizing must not alter the framing")
            image = image.convert('RGBA')
            for size in images:
                rgba = np.array(image.resize((size, size), Image.Resampling.LANCZOS))
                rgb = torch.tensor(rgba[:, :, :3]).permute(2, 0, 1).float() / 255
                alpha = torch.tensor(rgba[:, :, 3]).float() / 255
                images[size].append(rgb * alpha[None])
    return {'images': {size: torch.stack(values)[None] for size, values in images.items()},
            'camera_angle_x': fov, 'camera_distance': c2w[:, :, :3, 3].norm(dim=-1),
            'transform_matrix': c2w, 'mesh_scale': scale}


@contextmanager
def native_hole_guard():
    # CuMesh may launch an invalid zero-sized kernel on closed meshes or zero loops.
    # Match upstream Mesh.fill_holes' empty-boundary checks; otherwise call it unchanged.
    import cumesh
    original = cumesh.CuMesh.fill_holes

    def fill(mesh, max_hole_perimeter=3e-2):
        mesh.get_edges()
        mesh.get_boundary_info()
        if not mesh.num_boundaries:
            return
        mesh.get_vertex_edge_adjacency()
        mesh.get_vertex_boundary_adjacency()
        mesh.get_manifold_boundary_adjacency()
        mesh.read_manifold_boundary_adjacency()
        mesh.get_boundary_connected_components()
        mesh.get_boundary_loops()
        if mesh.num_boundary_loops:
            return original(mesh, max_hole_perimeter=max_hole_perimeter)

    with patch.object(cumesh.CuMesh, 'fill_holes', fill):
        yield


def export_glb(mesh, pipeline, resolution, output):
    import o_voxel
    with native_hole_guard():
        glb = o_voxel.postprocess.to_glb(
            vertices=mesh.vertices, faces=mesh.faces, attr_volume=mesh.attrs,
            coords=mesh.coords, attr_layout=pipeline.pbr_attr_layout,
            grid_size=resolution, aabb=[[-.5, -.5, -.5], [.5, .5, .5]],
            decimation_target=1000000, texture_size=4096,
            remesh=True, remesh_band=1, remesh_project=0, use_tqdm=True)
    glb.apply_transform(np.array([[-1, 0, 0, 0], [0, 0, -1, 0], [0, -1, 0, 0], [0, 0, 0, 1]],
                                 dtype=np.float64))
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    glb.export(str(output), extension_webp=True)
