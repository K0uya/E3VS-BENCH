# 3D Visual Search Benchmark — dataset

This directory holds the benchmark **metadata only**, as text JSONL:

- `episode_info_train.jsonl` (1406 episodes)
- `episode_info_test.jsonl`  (377)
- `episode_info_val.jsonl`   (231)

The rendered start/goal images are **not** distributed here: they are derivatives
of ScanNet++ scenes (via SceneSplat++ 3D Gaussian Splatting) and may not be
redistributed (ScanNet++ Terms of Use — non-commercial, no open redistribution).
You reconstruct them locally from the camera poses below, after obtaining the
source assets yourself.

## Fields (per line)

- `episode_index` (int) — id within the split.
- `question_type`, `question`, `answer` — the VQA triple.
- `scene_id` (str) — ScanNet++ scene id; the key for the external assets.
- `instance_id` (int), `instance_name` (str) — the target object instance.
- `start_viewpoint` (int), `sampled_goal_viewpoint` (int), `goal_viewpoints` (list[int]) — viewpoint ids.
- `camera_pose_info` (object) — `start_viewpoint`, `answerable_viewpoints`,
  `unanswerable_viewpoints`, each with `viewpoints` and 4x4 `c2w` matrices.
  - start pose: `camera_pose_info["start_viewpoint"]["c2w"]`
  - goal pose: `camera_pose_info["answerable_viewpoints"]["c2w"][str(sampled_goal_viewpoint).zfill(2)]`

## Reproducing the data (start/goal images + instance meshes)

You only need to **edit paths**. `data_generation/prepare_dataset.sh` wraps steps
3–4; steps 1–2 are manual downloads.

### 1. Download the SceneSplat++ 3D Gaussian Splatting weights

ScanNet++ scenes, from <https://huggingface.co/datasets/GaussianWorld/scannetpp_v2_mcmc_1.5M_3dgs>
(gated; agree to the ScanNet++ / SceneSplat++ terms). Lay them out so each scene
is at `…/{scene_id}/ckpts/point_cloud_30000.ply` (adjust the template below to
match your download).

### 2. Download ScanNet++

From the official site <https://scannetpp.mlsg.cit.tum.de/scannetpp/> (sign the
Terms of Use). You need, per scene, `…/{scene_id}/scans/mesh_aligned_0.05_semantic.ply`
and `…/{scene_id}/scans/segments_anno.json` (the data root is the dir that
contains the scene-id folders, e.g. `.../data/data`).

### 3. Assign instance IDs to the ScanNet++ mesh

Produces `{scene_id}_instance.ply` (vertex `instance_id` + faces), used for the
target-instance IoU / distance metrics.

```bash
python data_generation/annotate_instance_ids_with_colors.py \
    --target_dir /path/to/ScanNetPP/data/data \
    --output_dir /path/to/instance_ply
# (optional: --scene_ids <id1> <id2> ...   to limit which scenes)
```

### 4. Render the ground-truth start/goal images

Renders each episode's start and goal views from the camera poses using the same
pipeline as the agent/judge.

```bash
python data_generation/render_dataset_images.py \
    --jsonl dataset/episode_info_test.jsonl \
    --gs-path-template "/path/to/3dgs/{scene_id}/ckpts/point_cloud_30000.ply" \
    --out-dir /path/to/rendered/test
# -> /path/to/rendered/test/scenes/{scene_id}/{start,goal}/episode_{episode_index:08d}.png
```

The VLM-as-a-judge then reads these via
`eval_with_gpt.py --rendered_images_dir /path/to/rendered/<split>`.

### One-shot (steps 3–4)

Edit the paths at the top of `data_generation/prepare_dataset.sh`, then:

```bash
bash data_generation/prepare_dataset.sh
```

## License & attribution

The episode metadata/annotations in this directory (`episode_info_*.jsonl`:
questions, answers, target instances, camera poses) are released under
**[Creative Commons Attribution 4.0 International (CC BY 4.0)](LICENSE)**.

This applies only to the annotations here. The underlying **scenes are not
distributed** with this benchmark: ScanNet++ scenes and the SceneSplat++ 3DGS
reconstructions are governed by **their own terms** (ScanNet++ is for
**non-commercial research/education**), so to reproduce the rendered images you
must obtain them yourself and comply with those licenses. Cite and attribute
**both ScanNet++ and SceneSplat++** in addition to this benchmark.

- ScanNet++: <https://scannetpp.mlsg.cit.tum.de/>
- SceneSplat++ / scannetpp_v2_mcmc_1.5M_3dgs: <https://scenesplatpp.gaussianworld.ai/>

## Citation

```bibtex
@misc{sakamoto2026e3vsbench,
      title={E3VS-Bench: A Benchmark for Viewpoint-Dependent Active Perception in 3D Gaussian Splatting Scenes},
      author={Koya Sakamoto and Taiki Miyanishi and Daichi Azuma and Shuhei Kurita and Shu Morikuni and Naoya Chiba and Motoaki Kawanabe and Yusuke Iwasawa and Yutaka Matsuo},
      year={2026},
      eprint={2604.17969},
      archivePrefix={arXiv},
      primaryClass={cs.CV},
      url={https://arxiv.org/abs/2604.17969}
}
```

Project page: <https://k0uya.github.io/e3vs-proj/>

