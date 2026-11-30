"""Official 1024 cascade with trained fusion in Shape1024 and Tex1024 only."""
import json
from pathlib import Path

import torch
from huggingface_hub import hf_hub_download, snapshot_download
from safetensors.torch import load_file

from pixal3d import models
from pixal3d.pipelines import Pixal3DMVImageTo3DPipeline, samplers
from pixal3d.trainers.flow_matching.mixins.image_conditioned_proj import DinoV3ProjMultiViewFeatureExtractor

from .conditioning import project_views
from .weights import MODEL_ID, STAGES, load_stage, resolve_weights


class Pixal3DMVAttnPipeline(Pixal3DMVImageTo3DPipeline):
    @torch.no_grad()
    def get_proj_cond_shape(self, image_cond_model, image, coords, camera_angle_x=None,
                            distance=None, mesh_scale=1.0, grid_resolution_override=None):
        if image_cond_model is self.image_cond_model_shape_512:
            return super().get_proj_cond_shape(image_cond_model, image, coords, camera_angle_x,
                                               distance, mesh_scale, grid_resolution_override)
        if grid_resolution_override not in (None, 64):
            raise ValueError("Only 1024 inference is supported by these checkpoints")
        views = self._views_of(image)
        if self.low_vram:
            image_cond_model.to(self.device)
        try:
            return project_views(
                image_cond_model, self._image_for(views, image_cond_model).to(self.device),
                views['transform_matrix'].to(self.device),
                torch.as_tensor(distance, dtype=torch.float32, device=self.device),
                torch.as_tensor(camera_angle_x, dtype=torch.float32, device=self.device),
                torch.as_tensor(mesh_scale, dtype=torch.float32, device=self.device), coords)
        finally:
            if self.low_vram:
                image_cond_model.cpu()


def load_pipeline(weights=MODEL_ID, revision=None, base_path=None, device='cuda',
                  low_vram=True, dino_model='camenduru/dinov3-vitl16-pretrain-lvd1689m',
                  chunk_tokens=2048, naf_source=None, naf_weights=None):
    if bool(naf_source) != bool(naf_weights):
        raise ValueError("Supply both naf_source and naf_weights for offline NAF loading")
    directory, release = resolve_weights(weights, revision)
    if base_path is None:
        base = release['base_model']
        config = hf_hub_download(base['repo_id'], 'pipeline_mv.json', revision=base['revision'])
        names = json.loads(Path(config).read_text())['args']['models'].values()
        files = ['pipeline_mv.json'] + [f'{name}.{ext}' for name in names for ext in ('json', 'safetensors')]
        base_path = snapshot_download(base['repo_id'], revision=base['revision'], allow_patterns=files)
    base_path = Path(base_path)
    args = json.loads((base_path / 'pipeline_mv.json').read_text())['args']
    loaded = {}
    for name, stem in args['models'].items():
        print(f'Loading base model: {name}', flush=True)
        config = json.loads((base_path / f'{stem}.json').read_text())
        model = getattr(models, config['name'])(**config['args'])
        model.load_state_dict(load_file(str(base_path / f'{stem}.safetensors')), strict=True)
        loaded[name] = model.eval().requires_grad_(False)
    kwargs = dict(models=loaded, low_vram=low_vram, default_pipeline_type='1024_cascade')
    for stage in ('sparse_structure', 'shape_slat', 'tex_slat'):
        setting = args[f'{stage}_sampler']
        kwargs[f'{stage}_sampler'] = getattr(samplers, setting['name'])(**setting['args'])
        kwargs[f'{stage}_sampler_params'] = setting['params']
    for stage in ('shape_slat', 'tex_slat'):
        kwargs[f'{stage}_normalization'] = args[f'{stage}_normalization']
    pipeline = Pixal3DMVAttnPipeline(**kwargs)
    for stage, model_name in STAGES.items():
        load_stage(pipeline.models[model_name], directory / f'{stage}.safetensors', chunk_tokens)
    for stage, size, grid in [('ss', 512, 16), ('shape_512', 512, 32),
                              ('shape_1024', 1024, 64), ('tex_1024', 1024, 64)]:
        extractor = DinoV3ProjMultiViewFeatureExtractor(
            model_name=dino_model, image_size=size, grid_resolution=grid,
            multiview_fusion='average', use_naf_upsample=stage != 'ss', naf_target_size=512)
        extractor.eval().requires_grad_(False)
        # Load on CPU before stage-wise device movement; no rembg is needed for masked inputs.
        if extractor.use_naf_upsample:
            if naf_source:
                extractor.naf_model = torch.hub.load(naf_source, 'naf', source='local', pretrained=False)
                extractor.naf_model.load_state_dict(torch.load(naf_weights, map_location='cpu', weights_only=True), strict=True)
                extractor.naf_model.eval().requires_grad_(False)
            else:
                extractor._load_naf()
        setattr(pipeline, f'image_cond_model_{stage}', extractor)
        if not low_vram:
            extractor.to(device)
    pipeline.to(torch.device(device))
    return pipeline
