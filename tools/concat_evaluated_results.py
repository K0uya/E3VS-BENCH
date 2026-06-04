from pathlib import Path
import json
import pandas as pd
import argparse
import os
import glob

def load_evaluated_result_file(result_file: Path):
    with open(result_file, "r") as f:
        return json.load(f)

# Per-episode judge output filename written by eval_with_gpt.py. The trailing model
# tag varies with the judge model (e.g. ..._gpt_5.1.json), so the default is a glob
# matching any model; pass an exact name to --evaluated_filename to disambiguate a
# directory that holds outputs from more than one judge model.
DEFAULT_E3VS_EVALUATED_GLOB = "results_evaluated_1_5_vlm_as_a_judge_goal_end_image_*.json"


def load_evaluated_e3vs_result_files(results_dir: Path, evaluated_filename: str = DEFAULT_E3VS_EVALUATED_GLOB):
    '''
    load all evaluated result files in the results directory

    return a dictionary of results, where the key is the episode index and the value is the result
    '''
    results = {}
    results_files = sorted(glob.glob(os.path.join(results_dir, "**", evaluated_filename), recursive=True))
    for result_file in results_files:
        result = load_evaluated_result_file(result_file)
        episode_index = result["results"][0]["episode_index"]
        
        results[episode_index] = {
            "episode_index": episode_index,
            "raw_episode_index": result["results"][0]["raw_episode_index"],
            "question": result["results"][0]["question"],
            "ground_truth_answer": result["results"][0]["ground_truth_answer"],
            # "start_answer": result["results"][0]["start_answer"],
            "end_answer": result["results"][0]["end_answer"],
            # "start_image": result["results"][0]["start_image"],
            # "end_image": result["results"][0]["end_image"],
            # "gt_end_image": result["results"][0]["gt_end_image"],
            "scene_id": result["results"][0]["scene_id"],
            "end_iou": result["results"][0]["end_iou"],
            "start_iou": result["results"][0]["start_iou"],
            "start_distance": result["results"][0]["start_distance"],
            "end_distance": result["results"][0]["end_distance"],
            "num_steps": result["results"][0]["num_steps"],
            "end_evaluation": result["results"][0]["end_evaluation"]["score"],
            "steps": result["results"][0]["num_steps"],
            "collision": result["results"][0]["collision_info"]["collision_count"] > 0,
            "collision_count": result["results"][0]["collision_info"]["collision_count"],
            "collision_count_rate": result["results"][0]["collision_info"]["collision_rate"],
        }
    return results

def load_evaluated_2dvs_result_files(results_dir: Path):
    '''
    load all evaluated result files in the results directory

    return a dictionary of results, where the key is the episode index and the value is the result
    '''
    results = {}
    results_files = sorted(glob.glob(os.path.join(results_dir, "**_evaluated_vlm_as_a_judge_goal_end_image_v5.json"), recursive=True))
    # import pdb; pdb.set_trace()
    for result_file in results_files:
        exported_results = load_evaluated_result_file(result_file)
        for result in exported_results["results"]:
            raw_episode_index = result["episode_index"]
            scene_id = result["scene_id"]
            id = scene_id + "_" + str(raw_episode_index)

            if "ground_truth_answer" in result:
                gt_answer = result["ground_truth_answer"]
            elif "gt_answer" in result:
                gt_answer = result["gt_answer"]
        
            results[id] = {
                "raw_episode_index": raw_episode_index,
                "question": result["question"],
                "ground_truth_answer": gt_answer,
                "start_answer": result["start_answer"],
                "scene_id": scene_id,
                "start_evaluation": result["start_evaluation"]["score"],
            }
    return results

def concatenate_evaluated_e3vs_results(results_dir: Path, evaluated_filename: str = DEFAULT_E3VS_EVALUATED_GLOB) -> pd.DataFrame:
    results = load_evaluated_e3vs_result_files(results_dir, evaluated_filename)
    df = pd.DataFrame(results.values())
    return df

def concatenate_evaluated_2dvs_results(results_dir: Path) -> pd.DataFrame:
    results = load_evaluated_2dvs_result_files(results_dir)
    df = pd.DataFrame(results.values())
    return df

def export_concatenated_results_as_tsv(results: pd.DataFrame, output_file: Path):
    results.to_csv(output_file, sep="\t", index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--results_dir", type=Path, required=True)
    parser.add_argument("--result_type", type=str, default="e3vs", choices=["e3vs", "2dvs"])
    parser.add_argument("--output_file_name", type=str, default="results_concat.tsv")
    parser.add_argument("--evaluated_filename", type=str, default=DEFAULT_E3VS_EVALUATED_GLOB,
                        help="Per-episode judge output filename (glob) to gather, as written by "
                             "eval_with_gpt.py; the default matches any judge model tag")
    args = parser.parse_args()

    output_file = args.results_dir / args.output_file_name
    if args.result_type == "e3vs":
        results = concatenate_evaluated_e3vs_results(args.results_dir, args.evaluated_filename)
    elif args.result_type == "2dvs":
        results = concatenate_evaluated_2dvs_results(args.results_dir)
    else:
        raise ValueError(f"Unknown --result_type: {args.result_type}")

    export_concatenated_results_as_tsv(results, output_file)