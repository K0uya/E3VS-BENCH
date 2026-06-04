import marimo

__generated_with = "0.19.7"
app = marimo.App(width="medium")


@app.cell
def _():
    import os
    import numpy as np
    import pandas as pd
    import matplotlib.pyplot as plt
    import seaborn as sns
    from pathlib import Path
    from typing import Dict, List, Set, Tuple
    import jsonlines
    import json
    import marimo as mo
    return Dict, List, Path, json, mo, np, os, pd, plt


@app.cell
def _(Dict, List, Path, json, pd):
    def load_scene_ids(scene_file: Path) -> List[str]:
        """Load scene IDs from a text file."""
        with open(scene_file, 'r') as f:
            return [line.strip() for line in f if line.strip()]


    def load_jsonl(jsonl_file: Path) -> List[Dict]:
        """Load a JSONL file and return list of dictionaries."""
        data = []
        with open(jsonl_file, 'r', encoding='utf-8') as f:
            for line in f:
                line = line.strip()
                if line:
                    data.append(json.loads(line))
        return pd.DataFrame(data)

    def load_json_file(json_file: Path) -> list[dict]:
        """Load a JSON file and return list of dictionaries.

        Handles both single JSON objects and arrays of JSON objects.
        """
        try:
            with open(json_file, 'r', encoding='utf-8') as f:
                data = json.load(f)

            # If it's a single dict, wrap it in a list
            if isinstance(data, dict):
                return [data]
            elif isinstance(data, list):
                return data
            else:
                print(f"Warning: Unexpected data type in {json_file}")
                return []
        except Exception as e:
            print(f"Warning: Failed to load {json_file}: {e}")
            return []
    return load_json_file, load_jsonl


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Calculate Scores of 3D Visual Search
    """)
    return


@app.cell
def _(load_jsonl, pd):
    # TSV produced by tools/concat_evaluated_results.py (edit to point at your run).
    target_result = "/workspace/e3vs-bench/results/20260215_171036_visual_search_3d_configs_gpt-5_single_frame_reasoning_none/results_concat.tsv"

    df = pd.read_csv(target_result, sep="\t")
    df["gt_answer_length"] = df["ground_truth_answer"].str.split().str.len()

    episode_info_path = "/workspace/e3vs-bench/dataset/episode_info_test.jsonl"
    episode_info = load_jsonl(episode_info_path)
    df = pd.merge(df, episode_info[["episode_index", "question_type", ]], on=["episode_index"], how="inner")

    # episode_info_path = "/workspace/results/e3vs_dataset/filtered_fini_both_below_3_gpt_no_backstep_20260109/episode_info_split_wo_invalid_start_episode_counting_filtered/episode_info_test.jsonl"
    # episode_info = load_jsonl(episode_info_path)
    # df = pd.merge(df, episode_info[["question_type", "raw_episode_index", "scene_id"]], on=["scene_id", "raw_episode_index"], how="inner")

    df['collision'] = df['collision'].astype(int)
    # df.head()
    df.describe()
    return df, episode_info


@app.cell
def _(df):
    total_collision_count = df["collision_count"].sum()
    total_step_count = df["num_steps"].sum()
    global_collision_rate =  total_collision_count / total_step_count
    print(f"Global Collision Rate: {global_collision_rate}")

    df[["steps", "collision", "collision_count_rate"]].describe()
    return


@app.cell
def _():
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Print each scores to paste them to Gsheet
    """)
    return


@app.cell
def _(df):
    # 1. Define the order of the required columns (left-to-right order in the spreadsheet)
    target_columns = [
        'Object Search', 
        'Object State', 
        'Object Attribute', 
        'Context-guided Search', 
        'Spatial Reasoning', 
        'Counting'
    ]

    # 2. Compute the average for each type
    means = df.groupby('question_type')['end_evaluation'].mean()

    # 3. Compute the overall average (Overall)
    overall = df['end_evaluation'].mean()

    # 4. Store the numbers in a list in the specified order (use an empty string for items with no data)
    output_values = [means.get(col, "") for col in target_columns]
    output_values.append(overall) # append Overall at the end
    avg_steps = df["steps"].mean()
    avg_collision = df["collision"].mean()
    # avg_collision = df["collision_count"].sum() / df["num_steps"].sum()
    avg_end_iou = df["end_iou"].mean()
    output_values.append(avg_steps)
    output_values.append(avg_collision)
    output_values.append(avg_end_iou)


    # 5. Print as tab-separated values (rounded to 2 decimal places)
    print(" & ".join([f"{v:.2f}" if isinstance(v, float) else str(v) for v in output_values]))
    return


if __name__ == "__main__":
    app.run()
