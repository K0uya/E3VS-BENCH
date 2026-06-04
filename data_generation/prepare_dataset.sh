#!/usr/bin/env bash
# Reproduce the start/goal images + instance meshes for the benchmark.
#
# Steps 1-2 (downloads) are manual -- see dataset/README.md. This script runs
# step 3 (instance IDs) and step 4 (render start/goal). You should only need to
# edit the paths below.
set -euo pipefail

# ===================== EDIT THESE PATHS =====================
# Downloaded SceneSplat++ 3DGS (step 1); each scene at {scene_id}/ckpts/point_cloud_30000.ply
GS_DIR="/opt/data/3DGS/scannetpp_v2_mcmc_1.5M_3dgs"
# Downloaded ScanNet++ raw data root (step 2); contains the {scene_id}/ folders
SCANNETPP_DIR="/opt/raw/data/ScanNetPP/data/data"
# Outputs:
INSTANCE_PLY_DIR="/opt/processed/data/ScanNetPP/instance_ply"   # step 3 output
RENDER_DIR="/workspace/results/rendered_images"                 # step 4 output
SPLITS=(test val train)
PYTHON="${PYTHON:-python}"
# ============================================================

REPO="$(cd "$(dirname "$0")/.." && pwd)"
GS_TEMPLATE="${GS_DIR}/{scene_id}/ckpts/point_cloud_30000.ply"

echo "== Step 3: assign instance IDs =="
"$PYTHON" "$REPO/data_generation/annotate_instance_ids_with_colors.py" \
    --target_dir "$SCANNETPP_DIR" \
    --output_dir "$INSTANCE_PLY_DIR"

echo "== Step 4: render start/goal images =="
for split in "${SPLITS[@]}"; do
    echo "-- split: $split --"
    "$PYTHON" "$REPO/data_generation/render_dataset_images.py" \
        --jsonl "$REPO/dataset/episode_info_${split}.jsonl" \
        --gs-path-template "$GS_TEMPLATE" \
        --out-dir "$RENDER_DIR/${split}"
done

echo "Done. instance plys -> $INSTANCE_PLY_DIR ; images -> $RENDER_DIR/<split>/scenes/..."
