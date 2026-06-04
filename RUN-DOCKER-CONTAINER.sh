#!/bin/bash
# Launch the e3vs-bench container.
#
# Set the paths below to your local data copies, or override them via environment
# variables, e.g.:
#   E3VS_GS_DIR=/data/3DGS E3VS_PROCESSED_DIR=/data/ScannetPP_processed/processed \
#   bash RUN-DOCKER-CONTAINER.sh
# Each host path is mounted to the container path the configs expect (the /opt/...
# and /workspace/e3vs-bench paths referenced in e3vs/configs/*).

# 3DGS weights — must contain scannetpp_v2_mcmc_1.5M_3dgs/<scene_id>/ckpts/point_cloud_30000.ply
GS_DIR="${E3VS_GS_DIR:-/path/to/3DGS}"
# Processed ScanNet++ — contains data/ScanNetPP/instance_ply/<scene_id>_instance.ply
PROCESSED_DIR="${E3VS_PROCESSED_DIR:-/path/to/ScannetPP_processed/processed}"
# Raw ScanNet++ (collision meshes) — contains data/data/<scene_id>/scans/mesh_aligned_0.05.ply
SCANNETPP_RAW_DIR="${E3VS_SCANNETPP_RAW_DIR:-/path/to/ScanNetPP}"
# HuggingFace cache so downloaded model weights persist across runs
HF_CACHE_DIR="${E3VS_HF_CACHE_DIR:-$HOME/.cache/huggingface}"
# This repo (defaults to the directory containing this script)
REPO_DIR="${E3VS_REPO_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)}"

IMAGE="${E3VS_IMAGE:-e3vs-bench}"
CONTAINER_NAME="${E3VS_CONTAINER_NAME:-e3vs-bench}"

docker run --gpus all \
  --ipc=host \
  --ulimit memlock=-1 \
  --ulimit stack=67108864 \
  -v "${GS_DIR}":/opt/data/3DGS \
  -v "${PROCESSED_DIR}":/opt/processed \
  -v "${SCANNETPP_RAW_DIR}":/opt/raw/data/ScanNetPP \
  -v "${HF_CACHE_DIR}":/root/.cache/huggingface \
  -v "${REPO_DIR}":/workspace/e3vs-bench \
  --name "${CONTAINER_NAME}" \
  --shm-size=64G \
  --cap-add=NET_ADMIN \
  -p 8089:8089 \
  -it "${IMAGE}" \
  /bin/bash
