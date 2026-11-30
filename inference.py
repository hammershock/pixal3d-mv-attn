"""Generate a textured 1024 GLB from 1-6 calibrated images."""
import argparse
import os
import sys
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--views-dir', required=True, help='Directory containing transforms.json and images')
    parser.add_argument('--output', default='output.glb')
    parser.add_argument('--num-views', type=int)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--weights', default='hammershock/pixal3d-mv-attn', help='HF repository or local weights folder')
    parser.add_argument('--revision', help='Optional adapter HF commit or tag')
    parser.add_argument('--base-path', help='Optional local official Pixal3D-MV weights directory')
    parser.add_argument('--dino-model', default='camenduru/dinov3-vitl16-pretrain-lvd1689m')
    parser.add_argument('--naf-source', help='Optional local NAF source, together with --naf-weights')
    parser.add_argument('--naf-weights', help='Optional local naf_release.pth')
    parser.add_argument('--pixal3d-root', default=os.environ.get('PIXAL3D_ROOT'), help='Official Pixal3D source checkout')
    parser.add_argument('--all-on-gpu', action='store_true', help='Keep all stages on GPU (uses more VRAM)')
    parser.add_argument('--chunk-tokens', type=int, default=2048)
    args = parser.parse_args()
    if args.pixal3d_root:
        root = Path(args.pixal3d_root).resolve()
        if not (root / 'pixal3d').is_dir():
            parser.error('--pixal3d-root must contain the official pixal3d package')
        sys.path.insert(0, str(root))
    os.environ.setdefault('ATTN_BACKEND', 'flash_attn')
    os.environ.setdefault('PYTORCH_CUDA_ALLOC_CONF', 'expandable_segments:True')
    os.environ.setdefault('OPENCV_IO_ENABLE_OPENEXR', '1')
    import torch
    from pixal3d_mv_attn.io import load_views, export_glb
    from pixal3d_mv_attn.pipeline import load_pipeline
    if not torch.cuda.is_available():
        parser.error('The native Pixal3D pipeline requires CUDA')
    views = load_views(args.views_dir, args.num_views)
    pipeline = load_pipeline(args.weights, args.revision, args.base_path,
                             low_vram=not args.all_on_gpu, dino_model=args.dino_model,
                             chunk_tokens=args.chunk_tokens, naf_source=args.naf_source,
                             naf_weights=args.naf_weights)
    meshes, (_, _, resolution) = pipeline.run_mv(views, seed=args.seed,
                                                 pipeline_type='1024_cascade', return_latent=True)
    export_glb(meshes[0], pipeline, resolution, args.output)
    print(f'Saved {args.output}', flush=True)


if __name__ == '__main__':
    main()
