
CUDA_VISIBLE_DEVICES=6 uv run python -u debug/discrete_keyboard_viewer.py \
    --episodes_jsonl /workspace/e3vs-bench/debug/filtered_episode_info/filtered_episodes_part1.jsonl \
    --scene_base_dir /workspace/results/around_target \
    --output_dir /workspace/e3vs-bench/debug/viewer_output/part1 \
    --agent_config /workspace/e3vs-bench/e3vs/configs/gemini_2.5_flash/single_frame.yaml \
    --port 8088
