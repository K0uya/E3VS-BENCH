<h1 align="center">E3VS-Bench</h1>
<p align="center"><b>A Benchmark for Viewpoint-Dependent Active Perception in 3D Gaussian Splatting Scenes</b></p>
<p align="center">
  <a href="https://arxiv.org/abs/2604.17969">📄 Paper</a> ·
  <a href="https://k0uya.github.io/e3vs-proj/">🌐 Project Page</a>
</p>

<p align="center">
  <img src="figs/samples_per_question_category.png" width="100%" alt="E3VS-Bench question types: each episode shows a Start and Goal viewpoint with a question and answer, across six categories.">
</p>

<p align="center"><i>Given only the <b>question</b> (no goal image), the agent starts at the <b>Start</b> viewpoint and must
actively control its 5-DoF viewpoint to reach a view where the answer is observable, then answer. The <b>Goal</b>
view shown here is the ground-truth reference viewpoint used for evaluation — it is <b>not</b> given to the agent.
Six question types: Object Search, Object State, Object Attribute, Context-guided Search, Spatial Reasoning, Counting.</i></p>

## Overview

E3VS-Bench is a benchmark for **embodied 3D visual search**, where an agent must actively control its viewpoint in **5-DoF** (3D translation + yaw/pitch) to gather *viewpoint-dependent* evidence and answer a question about a target object. Unlike EQA and embodied benchmarks that rely on static observations or constrained egocentric motion, E3VS-Bench targets fine-grained phenomena that only emerge under unrestricted viewpoint control — visibility changes from vertical shifts, contents revealed inside containers, and attributes observable only from specific angles.

It is built on **99 photorealistic 3D Gaussian Splatting scenes** (ScanNet++ via SceneSplat++) with **2,014 human-annotated, question-driven episodes**. 3DGS free-viewpoint rendering preserves fine-grained detail (small text, subtle attributes) that mesh-based simulators degrade, enabling questions that cannot be answered from a single view and instead require active inspection across viewpoints. The agent acts through a discrete 5-DoF action space.

## Installation

The environment is fully described by `pyproject.toml` + `uv.lock` and built with [uv](https://docs.astral.sh/uv/). It needs an NVIDIA GPU and a CUDA toolchain with `nvcc` (to build the `gsplat` / `flash-attn` CUDA extensions). The locked environment pins the CUDA 12.8 build of PyTorch (`torch==2.9.1+cu128`), and everything here was built and tested with **CUDA 12.8** (via the `nvcr.io/nvidia/pytorch:25.02-py3` Docker base). Other CUDA 12.x toolchains may work but are untested.

### Docker (recommended)

```bash
docker build -t e3vs-bench .                 # installs the locked env into /opt/venv
bash RUN-DOCKER-CONTAINER.sh                  # edit the volume mounts to your paths
```

### Local (uv)

```bash
uv sync --frozen                             # installs everything in uv.lock
# two packages build CUDA extensions against torch and are installed after sync:
uv pip install gsplat==1.5.3
uv pip install flash-attn==2.5.8 --no-build-isolation
```

See the inline notes in `pyproject.toml` for the PyTorch CUDA index and how to update dependencies (`uv lock` + rebuild).

## 1. Data generation

The benchmark episodes are published as text JSONL in [`dataset/`](dataset/) (`episode_info_{train,test,val}.jsonl`; 1406 / 377 / 231 episodes). Each row has the question/answer, the target instance, and the camera poses (`camera_pose_info`). **The rendered images are not distributed** (they derive from ScanNet++ and may not be redistributed); you reproduce them locally.

For the 3DGS weights you only need the **scannetpp_v2** SceneSplat++ reconstructions — [`GaussianWorld/scannetpp_v2_mcmc_1.5M_3dgs`](https://huggingface.co/datasets/GaussianWorld/scannetpp_v2_mcmc_1.5M_3dgs). The configs' `gs_path` expects them laid out as `scannetpp_v2_mcmc_1.5M_3dgs/<scene_id>/ckpts/point_cloud_30000.ply`.

See [`dataset/README.md`](dataset/README.md) for the field schema and the full 4-step pipeline (download SceneSplat++ 3DGS → download ScanNet++ → assign instance IDs → render start/goal views). Steps 1–2 are manual downloads; steps 3–4 are run by editing the paths at the top of the script and running:

```bash
bash data_generation/prepare_dataset.sh
```

This produces, per split, the start/goal images consumed by the judge:

```
<RENDER_DIR>/<split>/scenes/{scene_id}/{start,goal}/episode_{episode_index:08d}.png
```

`data_generation/` contains the pipeline scripts: `annotate_instance_ids_with_colors.py`, `render_dataset_images.py`, and `prepare_dataset.sh`. To (re)render images for a single split directly:

```bash
python data_generation/render_dataset_images.py \
    --jsonl dataset/episode_info_test.jsonl \
    --gs-path-template "/path/to/3DGS/{scene_id}/ckpts/point_cloud_30000.ply" \
    --out-dir results/rendered_test
```

## 2. Running the benchmark

`test.py` runs an agent over the episodes (sharding across workers/GPUs) and writes per-episode results (`episode_*/result.json` plus the agent's `step_*.png` observations).

> The example config below uses GPT (`gpt-5.1`) as the `VQAModel`, so the **test step also needs `OPENAI_API_KEY`** (not only the evaluation step). Configs whose `SearchModel`/`VQAModel` are all local models don't need it.

```bash
export OPENAI_API_KEY=sk-...                  # required here: this config's VQAModel is gpt-5.1
python test.py \
    --config e3vs/configs/qwen_3.0_vl_8B_instruct/single_frame.yaml \
    --output results/qwen_8b_single_frame \
    --num_workers 1 --gpus_per_worker 1
```

Configs live under `e3vs/configs/<model>/`, each with three sections: `SearchModel` (the navigation agent), `VQAModel` (the answerer), and `Environment` (scene paths, action/step sizes, `episodes_file`, etc.). The shipped configs already point `episodes_file` at `dataset/episode_info_test.jsonl` (swap in the `train`/`val` split if you want). The scene paths (`gs_path`, `instance_ply`, `collision_mesh_path`) use the **container mount points from `RUN-DOCKER-CONTAINER.sh`** (`/opt/...`); if you run outside Docker, edit them to your local copies.

Supported agents (`type:` in `SearchModel`/`VQAModel`): `qwen`, `openai`, `vertexai` (Gemini), `internvl`, `step3vl`.

**Attention backend (Qwen).** The default is `flash_attention_2` (fastest on Ampere/Hopper). On a GPU the pinned `flash-attn` (2.5.8) doesn't support — e.g. **Blackwell / sm_120** — either install a newer `flash-attn`, or set `attn_implementation: "sdpa"` in the Qwen config (a commented line is ready to uncomment in `qwen_3.0_vl_8B_instruct/single_frame.yaml`).

## 3. Evaluation (VLM-as-a-judge)

`eval_with_gpt.py` scores an agent's answers with a VLM judge. For each episode it sends the judge, in a single request: the agent's **END** view, the ground-truth **GOAL** image (rendered in step 1), the question, the ground-truth answer, and the agent's answer. The judge returns a 1–5 score. Provide the rendered ground-truth images via `--rendered_images_dir`:

```bash
export OPENAI_API_KEY=sk-...

python eval_with_gpt.py \
    --result_type e3vs_vlm \
    --results_dir results/qwen_8b_single_frame \
    --episode_info_file dataset/episode_info_test.jsonl \
    --rendered_images_dir results/rendered_test \
    --use_images --prompt_type goal_end_image \
    --viewpoints_to_evaluate end \
    --model gpt-5.1 \
    --evaluate_per_episode
```

- `--use_images` attaches the images; `--viewpoints_to_evaluate end` selects the
  agent's end view as the END image (**required** — otherwise only the GOAL image
  is sent).
- `--model` is the OpenAI judge model — e.g. `gpt-5.1` or `gpt-5.5` (any OpenAI vision model).
- `--evaluate_per_episode` reads a single `episode_*/result.json` (use it together
  with the parallel runner below); omit it to score every episode under
  `--results_dir` in one process.

To score a whole run in parallel, set `OPENAI_API_KEY` in your environment and run `scripts/evaluate_e3vs_parallel.sh` (edit `EXPERIMENT_NAMES`; `MAX_EPISODES=N` caps it for a quick smoke test). It writes one `results_evaluated_1_5_vlm_as_a_judge_goal_end_image_<judge_model>.json` per episode (the `<judge_model>` tag follows `--model`, e.g. `gpt_5.1`).

## 4. Aggregating evaluated results (concat)

`tools/concat_evaluated_results.py` gathers the per-episode judge outputs under a run into a single TSV (one row per episode: question, answers, judge score, IoU/distance, steps, collisions).

```bash
# batch over the runs listed in the script (edit EXPERIMENT_NAMES first):
bash scripts/concat_evaluated_e3vs_results.sh

# or for a single run directly:
python tools/concat_evaluated_results.py \
    --results_dir results/qwen_8b_single_frame --result_type e3vs
```

Output: `results/qwen_8b_single_frame/results_concat.tsv`.

## 5. Visualizing the aggregated results

`tools/calc_stats.py` is a [marimo](https://marimo.io/) notebook that loads the `results_concat.tsv`, merges it with `dataset/episode_info_test.jsonl` (for the `question_type`), and reports the mean judge score per question type plus the average steps, collision rate, and end-IoU.

```bash
bash scripts/run_calc_stats.sh        # serves the notebook on http://localhost:8089
```

Open the URL and, in the first data cell, set `target_result` to your run's `results_concat.tsv`.

## Repository layout

```
e3vs/                          core package
  agents/                      VLM agents (qwen, openai, vertexai, internvl, step3vl)
  environments/                Gaussian-splatting env + camera geometry (camera_geometry.py)
  eval/                        EpisodeEvaluator + metrics
  prompts/                     prompt builders
  configs/                     per-model run configs
data_generation/               dataset-preparation pipeline (jsonl, instance IDs, rendering)
dataset/                       published benchmark JSONL + dataset README
worker.py / test.py            run an agent over episodes
eval_with_gpt.py               VLM-as-a-judge evaluation
tools/                         concat_evaluated_results.py, calc_stats.py (marimo)
scripts/                       run/eval/concat/visualize helper scripts
pyproject.toml / uv.lock       locked environment
Dockerfile                     container build
```

## License & citation

- **Code** — [MIT](LICENSE).
- **Dataset** (`dataset/`, the episode JSONL and annotations) — [Creative Commons Attribution 4.0 International (CC BY 4.0)](dataset/LICENSE).
- **Third-party assets** — the benchmark builds on **ScanNet++** scenes (via the **SceneSplat++** 3DGS reconstructions), which are **not redistributed here** and remain governed by their own terms: [ScanNet++](https://scannetpp.mlsg.cit.tum.de/scannetpp/) and [SceneSplat++](https://scenesplatpp.gaussianworld.ai/). Obtain them yourself, comply with their licenses, and cite both alongside this benchmark.

If you use this benchmark, please cite:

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

Project page: https://k0uya.github.io/e3vs-proj/
