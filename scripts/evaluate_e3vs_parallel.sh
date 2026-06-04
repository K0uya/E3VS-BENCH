#!/bin/bash
# The OpenAI API key (for the VLM-as-a-judge) is read from the environment. Set it
# before running, e.g.:  export OPENAI_API_KEY=sk-...   (never hard-code a key here).
export OPENAI_API_KEY="${OPENAI_API_KEY:?OPENAI_API_KEY is not set. Export it before running, e.g. export OPENAI_API_KEY=sk-...}"
export RAY_system_config='{"local_fs_capacity_threshold": 0.99}'
export NCCL_DEBUG=INFO
export NCCL_P2P_DISABLE=1

# Run everything relative to the repo root so this works both on the host (.venv)
# and inside the container (/workspace/e3vs-bench).
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
cd "$REPO_ROOT"

PYTHON="${PYTHON:-.venv/bin/python}"                      # in the container: PYTHON=python
JUDGE_MODEL="${JUDGE_MODEL:-gpt-5.1}"
EPISODE_INFO="${EPISODE_INFO:-dataset/episode_info_test.jsonl}"
RENDERED_DIR="${RENDERED_IMAGES_DIR:-results/rendered_e3vs_test}"   # from render_dataset_images.py
MAX_EPISODES="${MAX_EPISODES:-0}"                         # 0 = all; >0 = only first N (smoke test)

RESULT_TYPE="e3vs_vlm"
EXPERIMENT_NAMES=(
    "20260215_171036_visual_search_3d_configs_gpt-5_single_frame_reasoning_none"
)
# Run up to N jobs in parallel (each handles a distinct episode directory)
MAX_JOBS=6
# MAX_JOBS=3



run_episode() {
    EPISODE_DIR="$1"
    EXPERIMENT_NAME="$2"

    EPISODE_NAME=$(basename "$EPISODE_DIR")
    echo "[START] Episode $EPISODE_NAME - Experiment $EXPERIMENT_NAME"

    if "$PYTHON" eval_with_gpt.py \
        --result_type "$RESULT_TYPE" \
        --results_dir "$EPISODE_DIR" \
        --episode_info_file "$EPISODE_INFO" \
        --rendered_images_dir "$RENDERED_DIR" \
        --model "$JUDGE_MODEL" \
        --use_images \
        --prompt_type goal_end_image \
        --viewpoints_to_evaluate end \
        --evaluate_per_episode \
        --force_overwrite; then
        echo "$EPISODE_NAME evaluation completed successfully."
    else
        echo "$EPISODE_NAME evaluation failed."
    fi
    echo "[END] Episode $EPISODE_NAME - Experiment $EXPERIMENT_NAME"
}

# Iterate through all EXPERIMENT_NAMES
for EXPERIMENT_NAME in "${EXPERIMENT_NAMES[@]}"; do
    # Trim whitespace
    EXPERIMENT_NAME="$(echo "$EXPERIMENT_NAME" | tr -d '\r' | awk '{$1=$1;print}')"
    
    if [ -z "$EXPERIMENT_NAME" ]; then
        continue
    fi

    RESULT_DIR="$REPO_ROOT/results/$EXPERIMENT_NAME/"
    
    # Check if result directory exists
    if [ ! -d "$RESULT_DIR" ]; then
        echo "Warning: Result directory $RESULT_DIR does not exist. Skipping..."
        continue
    fi

    echo "Processing experiment: $EXPERIMENT_NAME"
    echo "Result directory: $RESULT_DIR"

    # Find all episode directories in RESULT_DIR
    EP_COUNT=0
    for EPISODE_DIR in "$RESULT_DIR"/episode_*/; do
        # Remove trailing slash
        EPISODE_DIR="${EPISODE_DIR%/}"
        
        # Check if directory exists (handles case where glob doesn't match)
        if [ ! -d "$EPISODE_DIR" ]; then
            continue
        fi

        # Launch worker in background
        run_episode "$EPISODE_DIR" "$EXPERIMENT_NAME" &

        EP_COUNT=$((EP_COUNT + 1))
        if [ "$MAX_EPISODES" -gt 0 ] && [ "$EP_COUNT" -ge "$MAX_EPISODES" ]; then
            echo "Reached MAX_EPISODES=$MAX_EPISODES; stopping launch."
            break
        fi

        # Throttle: wait while number of running background jobs >= MAX_JOBS
        while [ "$(jobs -rp | wc -l)" -ge "$MAX_JOBS" ]; do
            sleep 1
        done
    done
done

# Wait for remaining background jobs to finish
wait
