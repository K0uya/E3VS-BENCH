#!/bin/bash
export CUDA_LAUNCH_BLOCKING=1

# ==========================================
# Argument handling
# ==========================================
# Usage: bash test.sh <CONFIG_PATH>

if [ -z "$1" ]; then
    echo "Error: Config path is required."
    echo "Usage: $0 <CONFIG_PATH>"
    exit 1
fi

CONFIG="$1"
TEMP_PATH="${CONFIG%.yaml}"
CONFIG_BASENAME="${TEMP_PATH//\//_}"
DATETIME=$(TZ='Asia/Tokyo' date +'%Y%m%d_%H%M%S')
OUTPUT_DIR="/workspace/e3vs-bench/results/${DATETIME}_${CONFIG_BASENAME}"
LOG_FILE="${OUTPUT_DIR}/log.txt"
mkdir -p "$OUTPUT_DIR"  


# # # Add python -u and change the final > "$LOG_FILE" to | tee "$LOG_FILE"
# CUDA_VISIBLE_DEVICES=1,2,3,4,5 uv run python -u /workspace/e3vs-bench/test.py \
#     --config "$CONFIG" \
#     --output "$OUTPUT_DIR" \
#     --num_workers 5 \
#     --gpus_per_worker 1 \
#     2>&1 | tee "$LOG_FILE"

# CUDA_VISIBLE_DEVICES=7 uv run python -u test.py \
#     --config "$CONFIG" \
#     --output "$OUTPUT_DIR" \
#     --num_workers 1 \
#     --gpus_per_worker 1 \
#     2>&1 | tee "$LOG_FILE"

# CUDA_VISIBLE_DEVICES=7 uv run python -u test.py \
#     --config "$CONFIG" \
#     --output "$OUTPUT_DIR" \
#     --num_workers 5 \
#     --gpus_per_worker 1 \
#     2>&1 | tee "$LOG_FILE"

# # Add python -u and change the final > "$LOG_FILE" to | tee "$LOG_FILE"
CUDA_VISIBLE_DEVICES=7 uv run python -u /workspace/e3vs-bench/test.py \
    --config "$CONFIG" \
    --output "$OUTPUT_DIR" \
    --num_workers 6 \
    --gpus_per_worker 1 \
    2>&1 | tee "$LOG_FILE"