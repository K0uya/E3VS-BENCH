#!/usr/bin/env python3
"""Render the start/goal views for the 3D-visual-search dataset from its poses.

The published dataset ships JSONL metadata only (the rendered images are derived
from ScanNet++ and cannot be redistributed). This script reconstructs the start
and goal images locally from the camera poses in the dataset, using the
SceneSplat++ 3D Gaussian Splatting weights you have obtained yourself.

It uses the exact rendering path of the environment (``viewmat = inv(c2w)``, a
pinhole ``K`` with focal = width/2, gsplat rasterization), so the output matches
the views the agent / VLM-as-judge see.

Output layout (consumable by ``eval_with_gpt.py --rendered_images_dir``):

    out_dir/scenes/{scene_id}/{start,goal}/episode_{episode_index:08d}.png

Example:

    python data_generation/render_dataset_images.py \
        --jsonl /path/to/hf_dataset/test.jsonl \
        --gs-path-template "/opt/data/3DGS/scannetpp_v2_mcmc_1.5M_3dgs/{scene_id}/ckpts/point_cloud_30000.ply" \
        --out-dir /path/to/rendered/test
"""
import argparse
import json
import os
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from gsplat.rendering import rasterization

# Allow running as a plain script (`python data_generation/render_dataset_images.py`)
# by putting the repo root on sys.path.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from e3vs.environments.base import load_ply_model  # noqa: E402
import e3vs.environments.camera_geometry as cg  # noqa: E402


@torch.no_grad()
def render_c2w(scene, c2w, width, height, device):
    """Render a single view from a camera-to-world matrix (mirrors _render_frame)."""
    means, quats, scales, opacities, colors, sh_degree = scene
    viewmat, K = cg.viewmat_and_K(np.asarray(c2w, dtype=np.float64), width, height, device)
    render_colors, _, _ = rasterization(
        means, quats, scales, opacities, colors,
        viewmat[None], K[None], width, height,
        sh_degree=sh_degree, render_mode="RGB", packed=False,
    )
    img = render_colors[0, ..., 0:3].clamp(0, 1)
    return Image.fromarray((img.cpu().numpy() * 255).astype(np.uint8))


def poses_for_episode(ep):
    """(start_c2w, goal_c2w) for an episode record."""
    cpi = ep["camera_pose_info"]
    if isinstance(cpi, str):  # published dataset stores it as a JSON string
        cpi = json.loads(cpi)
    start = np.array(cpi["start_viewpoint"]["c2w"])
    gk = str(ep["sampled_goal_viewpoint"]).zfill(2)
    goal = np.array(cpi["answerable_viewpoints"]["c2w"][gk])
    return start, goal


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--jsonl", required=True, help="A published split jsonl (e.g. test.jsonl)")
    ap.add_argument("--gs-path-template", required=True,
                    help="3DGS .ply path template containing '{scene_id}'")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--image-size", type=int, default=512)
    ap.add_argument("--views", nargs="+", default=["start", "goal"],
                    choices=["start", "goal"])
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--limit", type=int, default=None, help="Render only the first N episodes")
    ap.add_argument("--overwrite", action="store_true", help="Re-render existing images")
    args = ap.parse_args()

    device = torch.device(args.device)
    W = H = args.image_size
    out_dir = Path(args.out_dir)

    episodes = [json.loads(l) for l in open(args.jsonl) if l.strip()]
    if args.limit:
        episodes = episodes[:args.limit]

    # Group by scene so each 3DGS scene is loaded once.
    by_scene = defaultdict(list)
    for ep in episodes:
        by_scene[ep["scene_id"]].append(ep)

    n_done = n_skipped = n_missing = 0
    for scene_id, eps in sorted(by_scene.items()):
        ply = args.gs_path_template.format(scene_id=scene_id)
        if not os.path.exists(ply):
            print(f"WARNING: 3DGS not found for scene {scene_id}: {ply} -- skipping {len(eps)} episodes")
            n_missing += len(eps)
            continue
        means, quats, scales, opacities, colors, sh_degree = load_ply_model(Path(ply), device)
        scene = (means, quats, scales, opacities, colors, sh_degree)
        poses = {"start": None, "goal": None}
        for ep in eps:
            ei = int(ep["episode_index"])
            poses["start"], poses["goal"] = poses_for_episode(ep)
            for view in args.views:
                vdir = out_dir / "scenes" / scene_id / view
                vdir.mkdir(parents=True, exist_ok=True)
                out_png = vdir / f"episode_{ei:08d}.png"
                if out_png.exists() and not args.overwrite:
                    n_skipped += 1
                    continue
                render_c2w(scene, poses[view], W, H, device).save(out_png)
                n_done += 1
        print(f"[{scene_id}] {len(eps)} episodes rendered ({args.views})")
        del means, quats, scales, opacities, colors
        if device.type == "cuda":
            torch.cuda.empty_cache()

    print(f"Done. rendered={n_done} skipped(existing)={n_skipped} missing_scene={n_missing}")
    print(f"Images under {out_dir / 'scenes'}/{{scene_id}}/{{start,goal}}/episode_*.png")


if __name__ == "__main__":
    main()
