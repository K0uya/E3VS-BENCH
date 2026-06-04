EXPERIMENT_NAMES=(
    "20260603_144356_qwen_3.0_vl_8B_single_frame"
)


for EXPERIMENT_NAME in "${EXPERIMENT_NAMES[@]}"; do
    uv run python /workspace/e3vs-bench/tools/concat_evaluated_results.py \
        --results_dir /workspace/e3vs-bench/results/$EXPERIMENT_NAME \
        --result_type "e3vs"
done
