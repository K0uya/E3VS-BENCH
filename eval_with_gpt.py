#!/usr/bin/env python3

"""
GPT-based evaluation of VQA results.

This script uses OpenAI GPT to evaluate whether VQA answers are correct
by comparing them against ground truth answers. CLIP-based similarities
are automatically calculated for all evaluations, including:
- Image-to-image similarity (e.g., start vs end viewpoints)
- Text-to-image similarity (Q&A text vs viewpoint images)

Usage:
    python evaluate_vqa_with_gpt.py --results_file /path/to/vqa_results.json
    
    # With images for evaluation
    python evaluate_vqa_with_gpt.py --results_file vqa_results.json --use_images --images_dir /path/to/images
    
    # With custom output file
    python evaluate_vqa_with_gpt.py --results_file vqa_results.json --output evaluated_results.json
    
    # Using a specific model
    python evaluate_vqa_with_gpt.py --results_file vqa_results.json --model gpt-4o
    
    # Save results for each episode as separate files
    python evaluate_vqa_with_gpt.py --results_file vqa_results.json --save_per_episode
    
    # Save per-episode results to a custom directory
    python evaluate_vqa_with_gpt.py --results_file vqa_results.json --save_per_episode --per_episode_output_dir /path/to/output
    
    # For e3vs_vlm results (includes average step count)
    python evaluate_vqa_with_gpt.py --result_type e3vs_vlm --results_dir /path/to/results --images_dir /path/to/gt_images
"""

import argparse
import base64
import json
import os
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch
from PIL import Image
from openai import OpenAI
import re

from transformers import AutoProcessor

def extract_score(llm_output):
    """
    Searches the LLM output for the form 'Your mark: X' or 'My mark: X' and returns the number (X).
    """
    # Regular expression pattern:
    # the string "(Your|My) mark:" (case-insensitive)
    # \s* : zero or more whitespace characters
    # (\d+) : one or more digits (the part to extract)
    pattern = r"(?:Your|My) mark:\s*(\d+)"
    
    match = re.search(pattern, llm_output, re.IGNORECASE)
    
    if match:
        return int(match.group(1))
    else:
        # Handling when the format is malformed (return None, or -1, etc.)
        print(f"[Warning] Could not extract score from: {llm_output}")
        return -1
    
def extract_score_from_json(llm_output):
    """
    Searches the LLM output for a 'score' field in JSON form and returns the number.
    """
    try:
        result_json = json.loads(llm_output)
        score = result_json.get("score", -1)
        return score
    except json.JSONDecodeError:
        print(f"[Warning] Could not parse JSON from: {llm_output}")
        return -1


def detect_viewpoints_from_results(results: List[Dict[str, Any]]) -> List[str]:
    """
    Detect which viewpoints are present in the results by checking the first result.
    
    Args:
        results: List of result dictionaries
        
    Returns:
        List of viewpoint names found in the results
    """
    if not results:
        return []
    
    # Check the first result for available viewpoints
    first_result = results[0]
    detected_viewpoints = []
    
    # Check for each possible viewpoint
    possible_viewpoints = ["start", "end", "goal", "unanswerable", "bird_view"]
    for viewpoint in possible_viewpoints:
        answer_key = f"{viewpoint}_answer"
        image_key = f"{viewpoint}_image"
        
        # If either answer or image key exists, consider it as a valid viewpoint
        if answer_key in first_result or image_key in first_result:
            detected_viewpoints.append(viewpoint)
    
    # Also check for "unanswerable_base_viewpoint" variant
    if "unanswerable_base_viewpoint_answer" in first_result and "unanswerable" not in detected_viewpoints:
        detected_viewpoints.append("unanswerable")
    
    return detected_viewpoints

def get_2dvs_vstar_results(results_file: Path, images_dir: Optional[Path] = None) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    with results_file.open("r", encoding="utf-8") as f:
        vqa_data = json.load(f)

    scene_id = str(results_file.stem)

    processed_results: List[Dict[str, Any]] = []
    if "results" not in vqa_data:
        result_key = "unanswerable_start_sampled_end"
    else:
        result_key = "results"
    for result in vqa_data.get(result_key, []):
        episode_index = int(result.get("episode_index", len(processed_results)))
        
        # Build processed result with all original data
        processed_result = {**result, "episode_index": episode_index}
        processed_result["scene_id"] = scene_id
        
        # Handle different viewpoint naming conventions
        # Normalize "unanswerable_base_viewpoint" to "unanswerable"
        if "unanswerable_base_viewpoint_answer" in result and "unanswerable_answer" not in result:
            processed_result["unanswerable_answer"] = result["unanswerable_base_viewpoint_answer"]
        
        if "unanswerable_base_viewpoint_image" in result and "unanswerable_image" not in result:
            processed_result["unanswerable_image"] = result["unanswerable_base_viewpoint_image"]
        
        # Set image paths if images_dir is provided
        if images_dir:
            # Standard viewpoints
            if "image" in result:
                # print(type(images_dir), images_dir, episode_index, type(episode_index))
                processed_result["start_image"] = str(images_dir / "start" / f"episode_{episode_index:08d}.png")
            if result["prediction_with_visual_search"] is not None:
                processed_result["start_answer"] = result["prediction_with_visual_search"]
                processed_result["ground_truth_answer"] = result["gt_answer"]
            else:
                processed_result["start_answer"] = result["prediction_freeform"]
                processed_result["ground_truth_answer"] = result["gt_answer"]
        
        if "raw_episode_index" not in processed_result:
            processed_result["raw_episode_index"] = episode_index
        
        processed_results.append(processed_result)

    # Detect viewpoints from the data
    detected_viewpoints = detect_viewpoints_from_results(processed_results)
    
    # Use explicitly defined viewpoints if available, otherwise use detected ones
    viewpoints = vqa_data.get("viewpoints")
    if not viewpoints:
        viewpoints = detected_viewpoints
        print(f"Auto-detected viewpoints: {', '.join(viewpoints)}")
    
    metadata = {
        "model_name": vqa_data.get("model_name", "unknown"),
        "viewpoints": viewpoints,
    }

    return processed_results, metadata


def get_2dvs_dyfo_results(results_file: Path, images_dir: Optional[Path] = None) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    with results_file.open("r", encoding="utf-8") as f:
        vqa_data = json.load(f)

    scene_id = str(results_file.stem)

    processed_results: List[Dict[str, Any]] = []
    if "results" not in vqa_data:
        result_key = "unanswerable_start_sampled_end"
    else:
        result_key = "results"
    for result in vqa_data.get(result_key, []):
        episode_index = int(result.get("episode_index", len(processed_results)))
        
        # Build processed result with all original data
        processed_result = {**result, "episode_index": episode_index}
        processed_result["scene_id"] = scene_id
        
        # Handle different viewpoint naming conventions
        # Normalize "unanswerable_base_viewpoint" to "unanswerable"
        if "unanswerable_base_viewpoint_answer" in result and "unanswerable_answer" not in result:
            processed_result["unanswerable_answer"] = result["unanswerable_base_viewpoint_answer"]
        
        if "unanswerable_base_viewpoint_image" in result and "unanswerable_image" not in result:
            processed_result["unanswerable_image"] = result["unanswerable_base_viewpoint_image"]
        
        # Set image paths if images_dir is provided
        if images_dir:
            # Standard viewpoints
            if "start_answer" in result or "start_image" in result:
                # print(type(images_dir), images_dir, episode_index, type(episode_index))
                processed_result["start_image"] = str(images_dir / "start" / f"episode_{episode_index:08d}.png")
            
            if "prediction_freeform" in result:
                processed_result["start_image"] = str(images_dir / "start" / f"episode_{episode_index:08d}.png")
                processed_result["start_answer"] = result["prediction_freeform"]
                processed_result["ground_truth_answer"] = result["gt_answer"]
            
            if "end_answer" in result or "end_image" in result:
                processed_result["end_image"] = str(images_dir / "end" / f"episode_{episode_index:08d}.png")
            
            if "unanswerable_answer" in processed_result or "unanswerable_base_viewpoint_answer" in result:
                processed_result["unanswerable_image"] = str(images_dir / "unanswerable_base_viewpoint" / f"episode_{episode_index:08d}.png")

            if "goal_answer" in result or "goal_image" in result:
                processed_result["goal_image"] = str(images_dir / "goal" / f"episode_{episode_index:08d}.png")
            
            # For bird_view, use scene_id if available
            if "bird_view_answer" in result or "bird_view_image" in result:
                if scene_id:
                    processed_result["bird_view_image"] = str(images_dir / "bird_view" / f"{scene_id}.png")
        
        if "raw_episode_index" not in processed_result:
            processed_result["raw_episode_index"] = episode_index
        
        processed_results.append(processed_result)

    # Detect viewpoints from the data
    detected_viewpoints = detect_viewpoints_from_results(processed_results)
    
    # Use explicitly defined viewpoints if available, otherwise use detected ones
    viewpoints = vqa_data.get("viewpoints")
    if not viewpoints:
        viewpoints = detected_viewpoints
        print(f"Auto-detected viewpoints: {', '.join(viewpoints)}")
    
    metadata = {
        "model_name": vqa_data.get("model_name", "unknown"),
        "viewpoints": viewpoints,
    }

    return processed_results, metadata


def get_human_performance_vqa_results(results_file: Path, images_dir: Optional[Path] = None) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    vqa_data = load_jsonl_file(results_file)

    processed_results: List[Dict[str, Any]] = []
    for result in vqa_data:
        # episode_index = result.get("episode_index", len(processed_results))
        episode_index = int(result["raw_episode_index"])

        
        
        # Build processed result with all original data
        processed_result = {**result, "episode_index": episode_index}
        processed_result["goal_answer"] = result["user_answer"]
        processed_result["ground_truth_answer"] = result.get("answer", "")
        # processed_result["scene_id"] = result["metadata"].get("scene_id", "")
        
        # Set image paths if images_dir is provided
        if images_dir:
            processed_result["goal_image"] = str(images_dir / "goal" / f"episode_{episode_index:08d}.png")

        
        processed_results.append(processed_result)

    metadata = {
        "model_name": "human_performance_vqa",
        "viewpoints": ["goal"],
    }

    return processed_results, metadata

def get_vqa_on_human_performance_end_results(results_file: Path, images_dir: Optional[Path] = None) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    with results_file.open("r", encoding="utf-8") as f:
        vqa_data = json.load(f)

    processed_results: List[Dict[str, Any]] = []
    for result in vqa_data.get("results", []):
        episode_index = result.get("episode_index", len(processed_results))
        human_performance_end_image = result["human_performance_end_image"]
        
        # Build processed result with all original data
        processed_result = {**result, "episode_index": episode_index}
        processed_result["scene_id"] = result["metadata"].get("scene_id", "")
        
        processed_result["human_performance_end_image"] = str(images_dir / f"line_{human_performance_end_image:08d}.png") if images_dir else ""
        
        processed_results.append(processed_result)

    # Detect viewpoints from the data
    detected_viewpoints = detect_viewpoints_from_results(processed_results)
    
    # Use explicitly defined viewpoints if available, otherwise use detected ones
    viewpoints = vqa_data.get("viewpoints")
    if not viewpoints:
        viewpoints = detected_viewpoints
        print(f"Auto-detected viewpoints: {', '.join(viewpoints)}")
    
    metadata = {
        "model_name": vqa_data.get("model_name", "unknown"),
        "viewpoints": viewpoints,
    }

    return processed_results, metadata

def get_vqa_results(results_file: Path, images_dir: Optional[Path] = None) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    with results_file.open("r", encoding="utf-8") as f:
        vqa_data = json.load(f)

    processed_results: List[Dict[str, Any]] = []
    for result in vqa_data.get("results", []):
        episode_index = result.get("episode_index", len(processed_results))
        
        # Build processed result with all original data
        processed_result = {**result, "episode_index": episode_index}
        processed_result["scene_id"] = result["metadata"].get("scene_id", "")
        
        # Handle different viewpoint naming conventions
        # Normalize "unanswerable_base_viewpoint" to "unanswerable"
        if "unanswerable_base_viewpoint_answer" in result and "unanswerable_answer" not in result:
            processed_result["unanswerable_answer"] = result["unanswerable_base_viewpoint_answer"]
        
        if "unanswerable_base_viewpoint_image" in result and "unanswerable_image" not in result:
            processed_result["unanswerable_image"] = result["unanswerable_base_viewpoint_image"]
        
        # Set image paths if images_dir is provided
        if images_dir:
            # Standard viewpoints
            if "start_answer" in result or "start_image" in result:
                processed_result["start_image"] = str(images_dir / "start" / f"episode_{episode_index:08d}.png")
            
            if "end_answer" in result or "end_image" in result:
                processed_result["end_image"] = str(images_dir / "end" / f"episode_{episode_index:08d}.png")
            
            if "unanswerable_answer" in processed_result or "unanswerable_base_viewpoint_answer" in result:
                processed_result["unanswerable_image"] = str(images_dir / "unanswerable_base_viewpoint" / f"episode_{episode_index:08d}.png")

            if "goal_answer" in result or "goal_image" in result:
                processed_result["goal_image"] = str(images_dir / "goal" / f"episode_{episode_index:08d}.png")
            
            # For bird_view, use scene_id if available
            if "bird_view_answer" in result or "bird_view_image" in result:
                scene_id = result.get("metadata", {}).get("scene_id")
                if scene_id:
                    processed_result["bird_view_image"] = str(images_dir / "bird_view" / f"{scene_id}.png")
        
        if "raw_episode_index" not in processed_result:
            processed_result["raw_episode_index"] = episode_index
        
        processed_results.append(processed_result)

    # Detect viewpoints from the data
    detected_viewpoints = detect_viewpoints_from_results(processed_results)
    
    # Use explicitly defined viewpoints if available, otherwise use detected ones
    viewpoints = vqa_data.get("viewpoints")
    if not viewpoints:
        viewpoints = detected_viewpoints
        print(f"Auto-detected viewpoints: {', '.join(viewpoints)}")
    
    metadata = {
        "model_name": vqa_data.get("model_name", "unknown"),
        "viewpoints": viewpoints,
    }

    return processed_results, metadata

def load_jsonl_file(jsonl_file: Path) -> List[Dict[str, Any]]:
    '''
    Load a JSONL file and return a list of dictionaries.
    '''
    results = []
    with jsonl_file.open("r", encoding="utf-8") as f:
        for line in f:
            try:
                data = json.loads(line)
                results.append(data)
            except json.JSONDecodeError:
                continue
    return results

def _resolve_viewpoint_image(result: Dict[str, Any], scene_id: str, viewpoint: str, args):
    """Filesystem path to the ground-truth image for (episode, viewpoint).

    If ``--rendered_images_dir`` is set, the goal/start image is resolved from the
    locally-rendered tree (keyed by ``episode_index``); otherwise the historical
    raws path (keyed by ``raw_episode_index``) is used. Returns None when the image
    cannot be resolved (caller skips it).
    """
    rendered = getattr(args, "rendered_images_dir", None)
    if rendered:
        ei = int(result["episode_index"])
        path = os.path.join(rendered, "scenes", scene_id, viewpoint, f"episode_{ei:08d}.png")
        return path if os.path.exists(path) else None
    # Fallback: historical raws path keyed by raw_episode_index.
    rei = result.get("raw_episode_index")
    if rei is None:
        return None
    RAWS = "/workspace/results/e3vs_dataset/raws_fini_no_backstep_20260109/scenes"
    return os.path.join(RAWS, scene_id, viewpoint, f"episode_{int(rei):08d}.png")


def load_episode_info(episode_info_file: Path) -> Dict[int, Dict[str, Any]]:
    '''
    Load episode info from a JSONL file and return a mapping from episode_index to episode info.
    '''
    episode_info_data = load_jsonl_file(episode_info_file)
    episode_info_map: Dict[int, Dict[str, Any]] = {}
    for info in episode_info_data:
        episode_index = info.get("episode_index")
        if episode_index is not None:
            episode_info_map[episode_index] = info
    return episode_info_map


def get_human_performance_results(results_file: Path) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    '''
    Load jsonl file containing human performance results.
    '''
    human_performance_results_data = load_jsonl_file(results_file)
    processed_results: List[Dict[str, Any]] = []
    for result in human_performance_results_data:
        episode_index = result.get("episode_index", len(processed_results))
        raw_episode_index = result.get("raw_episode_index", episode_index)

        
        # Build processed result with all original data
        processed_result = {**result, "raw_episode_index": raw_episode_index}
        processed_result["ground_truth_answer"] = result.get("ground_truth_answer", "")
        processed_result["end_answer"] = result.get("user_answer", "")
        processed_result["scene_id"] = result.get("scene_id", "")
        processed_result["question"] = result.get("question", "")
        processed_result["episode_index"] = episode_index
        processed_result["num_steps"] = max(result.get("sequence_length", 0), 25)  # Ensure at least 25 steps for fair comparison. "stop" action is included.
        
        # Use final_image_path from JSONL as end_image
        processed_result["end_image"] = result.get("final_image_path", "")
        
        processed_results.append(processed_result)
        
    metadata = {
        "model_name": "human_performance",
        "viewpoints": ["end"],  # Only end viewpoint for human performance
    }

    return processed_results, metadata


def get_e3vs_vlm_results(results_dir: Path, images_dir: Optional[Path] = None, episode_info_file: Optional[Path] = None, evaluate_per_episode: bool = False) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    episode_info = load_episode_info(episode_info_file) if episode_info_file else None
    if evaluate_per_episode:
        candidate_files = [results_dir / "result.json"]
    else:
        candidate_files = sorted(results_dir.glob("**/result.json"))
    
    processed_results: List[Dict[str, Any]] = []
    for idx, result_file in enumerate(candidate_files):
        with result_file.open("r", encoding="utf-8") as f:
            episode_data = json.load(f)

        episode_index = episode_data.get("episode_index", idx)
        num_steps = episode_data.get("num_steps", 0)
        scene_id = episode_info[episode_index].get("scene_id", "") if episode_info else ""
        episode_dir = result_file.parent
        episode_name = episode_dir.name

        # Agent's start image (step_000.png)
        agent_start_image = episode_dir / "step_000.png"
        if not agent_start_image.exists():
            # Fallback: try to find the first available step image
            step_images = sorted(episode_dir.glob("step_*.png"))
            agent_start_image = step_images[0] if step_images else ""
        
        # Agent's end image (last step image)
        # Try step_{num_steps}.png first, then find the last available step image
        agent_end_image = episode_dir / f"step_{num_steps:03d}.png"
        if not agent_end_image.exists():
            step_images = sorted(episode_dir.glob("step_*.png"))
            agent_end_image = step_images[-1] if step_images else ""
        
        # IoU analysis images (start and end)
        iou_start_full = episode_dir / "iou_analysis_start" / "full_scene.png"
        iou_start_target = episode_dir / "iou_analysis_start" / "target_only.png"
        iou_end_full = episode_dir / "iou_analysis_end" / "full_scene.png"
        iou_end_target = episode_dir / "iou_analysis_end" / "target_only.png"
        
        # GT end viewpoint image
        gt_end_image = ""
        if images_dir:
            gt_end_image = str(images_dir / "end" / f"episode_{episode_index:08d}.png")

        processed_results.append(
            {
                "episode_index": episode_index,
                "question": episode_data.get("question", ""),
                "ground_truth_answer": episode_data.get("ground_truth_answer", ""),
                "start_answer": "",
                "end_answer": episode_data.get("agent_answer", ""),
                "start_image": str(agent_start_image) if agent_start_image else "",
                "end_image": str(agent_end_image) if agent_end_image else "",
                "gt_end_image": gt_end_image,
                # IoU analysis images
                "iou_start_full_image": str(iou_start_full) if iou_start_full.exists() else "",
                "iou_start_target_image": str(iou_start_target) if iou_start_target.exists() else "",
                "iou_end_full_image": str(iou_end_full) if iou_end_full.exists() else "",
                "iou_end_target_image": str(iou_end_target) if iou_end_target.exists() else "",
                # Metrics
                "end_iou": episode_data.get("end_iou", 0),
                "end_distance": episode_data.get("end_distance", 0),
                "start_iou": episode_data.get("start_iou", 0),
                "start_distance": episode_data.get("start_distance", 0),
                "num_steps": num_steps,
                "episode_dir": str(episode_dir),  # Store episode dir for accessing all step images
                "raw_episode_index": episode_info[episode_index].get("raw_episode_index", episode_index),
                "scene_id": scene_id,
                "collision_info": episode_data.get("collision_info", {"collision_count": 0}),
            }
        )

    metadata = {
        "model_name": "e3vs_vlm",
    }

    return processed_results, metadata


def build_user_content_items(end_image_path, goal_image_path, user_prompt):
    """Assemble the judge's user-message content: END image, GOAL image, then the prompt.

    Mirrors the exact payload ``GPTEvaluator.evaluate_answer`` sends (same labels, same
    base64 encoding, same END-then-GOAL order). Factored out so ``--dry_run`` can verify
    the GT goal image is attached in the GOAL slot without calling the API.

    Returns ``(content_items, layout)`` where ``layout`` records which content index holds
    the END / GOAL image and their source paths.
    """
    content_items = []
    layout = {
        "end_image_index": None,
        "goal_image_index": None,
        "end_image_path": str(end_image_path) if end_image_path else None,
        "goal_image_path": str(goal_image_path) if goal_image_path else None,
    }
    # (A) END image (the actual view seen by the model after navigation)
    if end_image_path:
        b64 = base64.b64encode(open(end_image_path, "rb").read()).decode("utf-8")
        content_items.append({"type": "input_text",
                              "text": "END_IMAGE (The actual view seen by the model after navigation)"})
        content_items.append({"type": "input_image",
                              "image_url": f"data:image/png;base64,{b64}"})
        layout["end_image_index"] = len(content_items) - 1
    # (B) GOAL image (the target reference image)
    if goal_image_path:
        b64 = base64.b64encode(open(goal_image_path, "rb").read()).decode("utf-8")
        content_items.append({"type": "input_text",
                              "text": "GOAL_IMAGE (The target reference image)"})
        content_items.append({"type": "input_image",
                              "image_url": f"data:image/png;base64,{b64}"})
        layout["goal_image_index"] = len(content_items) - 1
    # (C) main evaluation prompt
    content_items.append({"type": "input_text", "text": user_prompt})
    return content_items, layout


def _verify_payload_record(episode_index, scene_id, end_image_path, goal_image_path):
    """Build the exact judge payload for one e3vs_vlm episode and verify the GT goal image
    is attached correctly: right scene, present in the GOAL slot, distinct from the END
    image, and its bytes match the file on disk."""
    end_p = str(end_image_path) if end_image_path else None
    goal_p = str(goal_image_path) if goal_image_path else None
    end_exists = bool(end_p) and os.path.exists(end_p)
    goal_exists = bool(goal_p) and os.path.exists(goal_p)
    content_items, layout = build_user_content_items(
        end_image_path if end_exists else None,
        goal_image_path if goal_exists else None,
        user_prompt="<prompt omitted in dry-run>",
    )
    goal_in_payload = layout["goal_image_index"] is not None
    end_in_payload = layout["end_image_index"] is not None
    goal_scene_match = bool(goal_p) and (f"/scenes/{scene_id}/goal/" in goal_p.replace(os.sep, "/"))
    goal_distinct_from_end = bool(goal_p) and bool(end_p) and (
        os.path.realpath(goal_p) != os.path.realpath(end_p))
    goal_b64_matches_file = False
    if goal_in_payload and goal_exists:
        attached = content_items[layout["goal_image_index"]]["image_url"].split("base64,", 1)[-1]
        on_disk = base64.b64encode(open(goal_p, "rb").read()).decode("utf-8")
        goal_b64_matches_file = (attached == on_disk)
    return {
        "episode_index": episode_index,
        "scene_id": scene_id,
        "end_image_path": end_p,
        "end_exists": end_exists,
        "end_in_payload": end_in_payload,
        "goal_image_path": goal_p,
        "goal_exists": goal_exists,
        "goal_in_payload": goal_in_payload,
        "goal_scene_match": goal_scene_match,
        "goal_distinct_from_end": goal_distinct_from_end,
        "goal_b64_matches_file": goal_b64_matches_file,
        "num_content_items": len(content_items),
    }


def _emit_dry_run_report(records, args):
    """Write the dry-run verification report, copy a few sample images, print a summary,
    and return 0 iff every episode resolved its END/GOAL images and the GT goal image is
    correctly attached in the GOAL slot."""
    import shutil
    total = len(records)

    def cnt(key):
        return sum(1 for r in records if r.get(key))

    agg = {
        "total": total,
        "end_resolved": cnt("end_exists"),
        "end_missing": total - cnt("end_exists"),
        "goal_resolved": cnt("goal_exists"),
        "goal_missing": total - cnt("goal_exists"),
        "end_in_payload": cnt("end_in_payload"),
        "goal_in_payload": cnt("goal_in_payload"),
        "goal_scene_match": cnt("goal_scene_match"),
        "goal_distinct_from_end": cnt("goal_distinct_from_end"),
        "goal_b64_matches_file": cnt("goal_b64_matches_file"),
    }
    report = {
        "mode": "dry_run",
        "result_type": args.result_type,
        "prompt_type": args.prompt_type,
        "use_images": args.use_images,
        "rendered_images_dir": args.rendered_images_dir,
        "results_dir": str(args.results_dir),
        "aggregate": agg,
        "records": records,
    }
    out_path = args.results_dir / "dry_run_report.json"
    with out_path.open("w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)

    # Copy a few sample END/GOAL images for visual spot-check.
    sample_dir = args.results_dir / "_dryrun_samples"
    sample_dir.mkdir(parents=True, exist_ok=True)
    samples = [r for r in records if r["goal_exists"] and r["end_exists"]][:3]
    for r in samples:
        ei = r["episode_index"]
        if r["end_image_path"]:
            shutil.copy(r["end_image_path"], sample_dir / f"episode_{ei:08d}_END.png")
        if r["goal_image_path"]:
            shutil.copy(r["goal_image_path"], sample_dir / f"episode_{ei:08d}_GOAL.png")

    print("\n" + "=" * 60)
    print("[dry-run] e3vs_vlm input verification (no API call)")
    print("=" * 60)
    for k, v in agg.items():
        print(f"  {k}: {v}")
    print(f"  report written: {out_path}")
    print(f"  sample images: {sample_dir}")

    # Dump 1-2 example payload structures (base64 truncated) for eyeballing.
    for r in samples[:2]:
        ci, layout = build_user_content_items(
            r["end_image_path"] if r["end_exists"] else None,
            r["goal_image_path"] if r["goal_exists"] else None,
            user_prompt="Question: ... | Reference Info: ... | Response: ...",
        )
        print(f"\n  --- payload for episode {r['episode_index']} (scene {r['scene_id']}) ---")
        for j, item in enumerate(ci):
            if item["type"] == "input_text":
                print(f"    [{j}] text : {item['text'][:72]}")
            else:
                slot = "GOAL" if j == layout["goal_image_index"] else "END"
                src = layout["goal_image_path"] if slot == "GOAL" else layout["end_image_path"]
                b64len = len(item["image_url"].split("base64,", 1)[-1])
                print(f"    [{j}] image[{slot}] <- {src}  (base64 {b64len} chars)")

    ok = (
        total > 0
        and agg["end_missing"] == 0
        and agg["goal_missing"] == 0
        and agg["end_in_payload"] == total
        and agg["goal_in_payload"] == total
        and agg["goal_scene_match"] == total
        and agg["goal_distinct_from_end"] == total
        and agg["goal_b64_matches_file"] == total
    )
    print(f"\n  RESULT: {'ALL CHECKS PASS' if ok else 'CHECKS FAILED - see report'}")
    return 0 if ok else 1


class GPTEvaluator:
    def __init__(self, model_name: str = "gpt-4o-mini", api_key: Optional[str] = None):
        """
        Initialize GPT evaluator.
        
        Args:
            model_name: OpenAI model to use for evaluation
            api_key: OpenAI API key (defaults to OPENAI_API_KEY env var)
        """
        self.model = model_name
        api_key = api_key or os.environ.get("OPENAI_API_KEY")
        
        if not api_key:
            raise ValueError(
                "OpenAI API key not found. Please set OPENAI_API_KEY environment variable "
                "or pass it via --api_key argument."
            )
        
        self.client = OpenAI(api_key=api_key)
        self.sum_prompt_tokens = 0
        self.sum_output_tokens = 0
        self.sum_reasoning_tokens = 0
        
    
    @staticmethod
    def encode_image(image_path: Path) -> str:
        """
        Encode image to base64 string.
        
        Args:
            image_path: Path to the image file
            
        Returns:
            Base64-encoded image string
        """
        with open(image_path, "rb") as image_file:
            return base64.b64encode(image_file.read()).decode("utf-8")
    
    def evaluate_answer(
        self, 
        question: str, 
        ground_truth: str, 
        model_answer: str,
        end_image_path: Optional[Path] = None,
        goal_image_path: Optional[Path] = None,
        prompt_type: str = "goal_end_image",
    ) -> Dict[str, any]:
        """
        Evaluate how well a VQA answer matches the ground truth.
        
        Args:
            question: The original question
            ground_truth: Ground truth answer
            model_answer: Answer generated by the VQA model
            end_image_path: Optional path to the end image (if provided, GPT can see the image)
            goal_image_path: Optional path to the goal image (if provided, GPT can see the image)
            
        Returns:
            Dictionary with evaluation results including:
            - score: float between 0 and 100, where higher is better
        """
        # Create evaluation prompt
        if prompt_type=="goal_end_image":
            system_prompt = """You are a discerning and fair judge evaluating a Vision-Language Model's performance in a Navigation + VQA task.
Your goal is to determine if the Model's RESPONSE provides a **visually grounded and correct answer** to the QUESTION.

**Input Data:**
1. **END_IMAGE**: The actual view seen by the model at the end of navigation.
2. **GOAL_IMAGE**: The image used to derive the ground-truth answer.
3. **QUESTION**: The query asked.
4. **RESPONSE**: The model's answer.
5. **REFERENCE INFO**: One example of a correct answer.

---

## Core Principles

- **Visual Grounding is Paramount**: The answer MUST be derived from the **END_IMAGE**.
- **No Blind Guessing**: Even if the RESPONSE matches the REFERENCE INFO, it is **incorrect** if the object is NOT visible in the END_IMAGE.
- **Object Existence**: An object is considered to exist **only if it is clearly visible** in the END_IMAGE. Do not accept assumptions based on room layout.
- **Reference Semantics**: The REFERENCE INFO and GOAL_IMAGE define the *type* of object expected. The RESPONSE must match this semantic identity (e.g., if Reference is "Chair", "Table" is wrong, even if a table is visible).

---

## Evaluation Logic

### Step 1: False Negative Check (Strict)
- If the RESPONSE denies the possibility of answering (e.g., "not possible", "cannot find", "nowhere", "I don't see"), while the REFERENCE INFO indicates a valid answer:
  → **Score 1**

---

### Step 2: Spatial Dimensionality Check (Strict for "Where" questions)
- If the QUESTION asks for a location:
    - Does the RESPONSE describe the position using **2D image coordinates** (e.g., "right side of the image", "bottom corner")?
    - Instead of **3D spatial relationships** (e.g., "on the table", "next to the chair")?
- If yes (uses 2D only):
  → **Score 1**

---

### Step 3: Object Existence & Identity Validation (Critical)
- Identify all objects referenced in the RESPONSE.
- For each referenced object:
    1. **Visibility**: Is the object **clearly and unambiguously visible** in the END_IMAGE? (Reject hallucinations or objects inferred from dark/blurry areas).
    2. **Identity**: Does the visual appearance in END_IMAGE match the object name in the RESPONSE?
       - *Example Failure*: Calling a "Mop" a "Toilet Brush".
       - *Example Failure*: Calling a "Table" a "Chair".
       - Use GOAL_IMAGE to resolve ambiguity about what the target object looks like.
- If any referenced object is **invisible** OR **misidentified** (wrong category):
  → **Score 1**

---

### Step 4: Visual & Spatial Consistency Check
- Verify the spatial relationship (e.g., "on", "under", "next to").
- **Strict Preposition Check**:
    - "Next to" is **incorrect** if the object is "On" a surface.
    - "Under" is **incorrect** if the object is "Next to" or "In front of".
- If the spatial description implies a relationship not supported by the END_IMAGE pixels:
  → **Score 1**

---

### Step 5: Final Verdict & Reference Comparison

**Case A: RESPONSE matches REFERENCE INFO (Word-for-word or exact meaning)**
- **CRITICAL VERIFICATION**: Do NOT automatically award 5.
- Check the **END_IMAGE**: Is the object/location described actually visible in the current view?
    - If the object is **occluded**, **out of frame**, **too dark**, or **invisible** in the END_IMAGE (implying the model guessed correctly by chance or dataset bias):
      → **Score 1** (Blind Guessing)
    - If the REFERENCE INFO itself seems wrong based on the END_IMAGE (annotation error) and the model followed it blindly against visual evidence:
      → **Score 1**
    - If the object is visible and the answer is visually correct:
      → **Score 5**

**Case B: RESPONSE does NOT match REFERENCE INFO**
- The RESPONSE is a **Valid Alternative** (Score 5) ONLY if:
    1. It refers to objects validated in Step 3 (Clearly visible).
    2. It satisfies the **same semantic intent** as the REFERENCE/GOAL.
       - *Acceptable*: Synonyms ("Trash can" vs "Bin"), Shape approximations ("Circular" vs "Oval"), Hypernyms ("Furniture" vs "Chair" - if accurate).
       - *Unacceptable*: Different object categories ("Table" vs "Chair"), contradicting attributes ("Red" vs "Blue").
    3. It is visually consistent with the END_IMAGE.
- If it fails any of these:
  → **Score 1**
- If it is a valid alternative:
  → **Score 5**

---

## Output Format

Reasoning: [Explain the score based on the steps above. Explicitly mention if the object was visible in END_IMAGE and if the Identity matched.]
Your mark: [Integer from 1 to 5]
"""
            user_prompt = f"""
**Your Turn:**
Question: {question}
Reference Info: {ground_truth}
Response: {model_answer}
"""
        else:
            system_prompt = f"""You are a fair judge evaluating a Vision-Language Model's performance in a Blind QA setting (Text-Only Evaluation).
Your goal is to determine if the Model's RESPONSE provides a **valid answer** to the QUESTION, strictly based on the provided REFERENCE INFO.
**You do NOT have access to the image.** Therefore, the REFERENCE INFO is your sole source of ground truth.

**Input Data:**
1. **QUESTION**: The query asked.
2. **RESPONSE**: The model's answer.
3. **REFERENCE INFO**: The ground truth answer provided by a human annotator.

**Evaluation Logic:**

Step 1: **False Negative Check (Strict)**
   - Check if the RESPONSE denies the possibility of answering (e.g., "not possible", "nowhere", "I cannot find it", "unanswerable").
   - If the RESPONSE is negative BUT the REFERENCE INFO provides a specific, valid location or object (i.e., the Reference is NOT negative), this is a critical failure.
   - If this mismatch occurs, **Score 1**.

Step 2: **Spatial Dimensionality Check (Strict for "Where" questions)**
   - If the QUESTION asks for a location (e.g., "Where is...", "Locate the..."):
     - Does the RESPONSE describe the position using **2D image coordinates** (e.g., "on the right of the image", "bottom corner", "center of the picture")?
     - Does the RESPONSE fail to describe the **3D spatial relationship** (e.g., "on the table", "next to the chair")?
   - If the answer relies on 2D image coordinates instead of 3D relationships, **Score 1**.

Step 3: **Semantic Consistency Check**
   - Compare the RESPONSE with the REFERENCE INFO.
   - **Synonyms & Paraphrasing**: If the RESPONSE conveys the same meaning using different words (e.g., Ref: "Laptop", Resp: "Notebook PC"), treat it as correct -> **Score 5**.
   - **Contradiction**: If the RESPONSE describes a completely different object, color, or location than the REFERENCE INFO (e.g., Ref: "Red bowl", Resp: "Blue bowl"), assume it is incorrect because you cannot verify the image -> **Score 1**.
   - **Ambiguity**: If the RESPONSE is plausible and does not contradict the REFERENCE INFO, be lenient. But if it is entirely unrelated, penalize it.

**Output Format:**
Reasoning: [Explain whether the response matches the reference semantically, or if a specific failure (False Negative / 2D Coords) occurred.]
Your mark: [Integer from 1 to 5]

**Scoring Examples:**

Example 1 (Synonym - Correct):
Question: What is holding the papers?
Reference Info: A metal clip.
Response: A binder clip.
Reasoning: "Binder clip" is a specific type of "metal clip". The meaning is consistent.
Your mark: 5

Example 2 (False Negative - Incorrect):
Question: Where is the cat?
Reference Info: Under the sofa.
Response: It is not possible to see the cat.
Reasoning: The Reference states the cat is "Under the sofa", so it is visible. The model failed to find it.
Your mark: 1

Example 3 (2D vs 3D Coordinates - Incorrect):
Question: Where is the lamp?
Reference Info: On the bedside table.
Response: It is on the left side of the image.
Reasoning: The response uses 2D image coordinates ("left side of the image") instead of 3D spatial relationships (e.g., "on the table").
Your mark: 1

Example 4 (Contradiction/Mismatch - Incorrect):
Question: What is on the chair?
Reference Info: A brown bag.
Response: A cardboard box.
Reasoning: The response "cardboard box" does not match the reference "brown bag". Since I cannot see the image to verify if a box is also there, I must treat the Reference as the truth.
Your mark: 1"""
            user_prompt = f"""
**Your Turn:**
Question: {question}
Reference Info: {ground_truth}
Response: {model_answer}
Reasoning:"""
        try:
            content_items = []
            
            # (A) Add the END IMAGE (Current View)
            # Order: [text label] -> [image]
            if end_image_path:
                base64_end_image = self.encode_image(end_image_path)
                content_items.append({
                    "type": "input_text",
                    "text": "END_IMAGE (The actual view seen by the model after navigation)"
                })
                content_items.append({
                    "type": "input_image",
                    "image_url": f"data:image/png;base64,{base64_end_image}"
                })

            # (B) Add the GOAL IMAGE (Target)
            # Order: [text label] -> [image]
            if goal_image_path:
                base64_goal_image = self.encode_image(goal_image_path)
                content_items.append({
                    "type": "input_text",
                    "text": "GOAL_IMAGE (The target reference image)"
                })
                content_items.append({
                    "type": "input_image",
                    "image_url": f"data:image/png;base64,{base64_goal_image}"
                })
            

            # (C) Add the main evaluation prompt
            content_items.append({
                "type": "input_text",
                "text": user_prompt
            })
            
            if "4.1" in self.model:
                response = self.client.responses.create(
                    model=self.model,
                    input=[
                        {
                            "role": "system",
                            "content": system_prompt
                        },
                        {
                            "role": "user",
                            "content": content_items
                        }
                    ],
                    temperature=0.0,  # deterministic
                    top_p=1.0,        # set explicitly just to be safe
                )
            else:
                response = self.client.responses.create(
                    model=self.model,
                    input=[
                        {
                            "role": "system",
                            "content": system_prompt
                        },
                        {
                            "role": "user",
                            "content": content_items
                        }
                    ],
                )
            # import pdb; pdb.set_trace()
            self.sum_prompt_tokens += response.usage.input_tokens
            self.sum_output_tokens += response.usage.output_tokens
            self.sum_reasoning_tokens += response.usage.output_tokens_details.reasoning_tokens
            
            # Parse JSON response
            result_text = response.output_text.strip()
            # result = json.loads(result_text)
            # score = result.get("score", 0)
            print(f"GPT response: {result_text}")
            if prompt_type in ["goal_end_image"]:
                score = extract_score(result_text)
            else:
                score = extract_score_from_json(result_text)
            return {
                "score": score,
                "response_text": result_text,
            }
        except Exception as e:
            print(f"Error during evaluation: {e}")
            return {
                "score": 0.0,
                "response_text": "",
            }

def evaluate_and_log_answer(
    evaluator: "GPTEvaluator",
    label: str,
    question: str,
    ground_truth: str,
    answer: str,
    prompt_type: str,
    end_image_path: Optional[Path],
    goal_image_path: Optional[Path],
) -> Dict[str, any]:
    print(f"{label} answer: {answer}")
    evaluation = evaluator.evaluate_answer(
        question=question,
        ground_truth=ground_truth,
        model_answer=answer,
        end_image_path=end_image_path,
        goal_image_path=goal_image_path,
        prompt_type=prompt_type
    )
    print(f"  → Score: {evaluation['score']:.1f}")
    return evaluation


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Evaluate VQA results using OpenAI GPT"
    )
    parser.add_argument(
        "--results_file",
        type=Path,
        default=None,
        help="Path to VQA results JSON file"
    )
    parser.add_argument(
        "--results_dir",
        type=Path,
        default=None,
        help="Path to results directory (for e3vs_vlm results)"
    )
    parser.add_argument(
        "--images_dir",
        type=Path,
        default=None,
        help="Directory containing episode images (used with --use_images)"
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Output file path (defaults to results_evaluated.json in same directory as results_file)"
    )
    parser.add_argument(
        "--model",
        type=str,
        default="gpt-5.5",
        help="OpenAI model to use for evaluation (VLM-as-a-judge)"
    )
    parser.add_argument(
        "--use_images",
        action="store_true",
        help="Include images in the evaluation prompt (requires --images_dir)"
    )
    parser.add_argument(
        "--show_details",
        action="store_true",
        help="Show detailed evaluation results for each episode"
    )
    parser.add_argument(
        "--save_per_episode",
        action="store_true",
        help="Save evaluation results for each episode as a separate file"
    )
    parser.add_argument(
        "--per_episode_output_dir",
        type=Path,
        default=None,
        help="Directory to save per-episode results (defaults to <output_dir>/per_episode)"
    )
    parser.add_argument(
        "--invalid_episodes_jsonl_dir",
        type=Path,
        default=Path("/workspace/gsplat/script/test/results/e3vs_dataset/filtered_fini/invalid_episodes"),
        help="Directory containing JSONL files with invalid episodes to skip"
    )
    parser.add_argument(
        "--force_overwrite",
        action="store_true",
        default=False,
        help="Force overwrite existing results file",
    )
    parser.add_argument(
        "--result_type",
        type=str,
        default="vqa",
        choices=["vqa", "e3vs_vlm", "human_performance", "2d_visual_search", "human_performance_vqa"],
        help="Result type (vqa or e3vs_vlm)"
    )
    parser.add_argument(
        "--evaluate_per_episode",
        action="store_true",
        help="Evaluate per episode instead of all episodes in the results directory"
    )
    parser.add_argument(
        "--prompt_type",
        type=str,
        default="goal_end_image",
        choices=["end_image", "goal_end_image"],
        help="Evaluation prompt type",
    )
    parser.add_argument(
        "--bird_view_dir",
        type=Path,
        default="/workspace/results/bird_view",
        help="Directory containing bird_view images."
    )
    parser.add_argument(
        "--viewpoints_to_evaluate",
        type=str,
        nargs="+",
        default=["start", "goal", "unanswerable", "bird_view"],
        choices=["start", "goal", "end","unanswerable", "bird_view", "no_image", "human_performance_end"],
        help="Viewpoints to process (can specify multiple). Choices: start, goal, unanswerable, bird_view. Default: all viewpoints"
    )
    parser.add_argument(
        "--episode_info_file",
        type=Path,
        default=None,
        help="Path to episode info JSON file (required for e3vs_vlm results)"
    )
    parser.add_argument(
        "--rendered_images_dir",
        type=str,
        default=None,
        help="Root of locally-rendered GT images (from render_dataset_images.py), "
             "laid out as scenes/{scene_id}/{goal,start}/episode_{episode_index:08d}.png. "
             "If set, GT goal/start images are resolved from here (keyed by "
             "episode_index) so the judge can run from the published JSONL dataset "
             "alone. Falls back to the historical raws path when unset.",
    )
    parser.add_argument(
        "--dry_run",
        action="store_true",
        help="Verify the e3vs_vlm evaluation inputs WITHOUT calling the judge API: "
             "load results, resolve the END (agent) and GOAL (rendered GT) images, "
             "assemble the exact VLM payload, confirm the GT goal image is attached in "
             "the GOAL slot, write <results_dir>/dry_run_report.json, then exit. "
             "No OPENAI_API_KEY required. Use with --use_images --prompt_type "
             "goal_end_image --viewpoints_to_evaluate end.",
    )
    args = parser.parse_args(argv)

    # Validate arguments
    if args.result_type in ["vqa", "2d_visual_search", "human_performance_vqa", "vqa_on_human_performance_end"]:
        if not args.results_file:
            print("Error: --results_file is required for VQA results")
            return 1
        if not args.results_file.exists():
            print(f"Error: VQA results file not found: {args.results_file}")
            return 1
        
        # Load VQA results
        if args.result_type == "vqa":
            results, metadata = get_vqa_results(args.results_file, args.images_dir)
        elif args.result_type == "human_performance_vqa":
            results, metadata = get_human_performance_vqa_results(args.results_file, args.images_dir)
        elif args.result_type == "vqa_on_human_performance_end":
            results, metadata = get_vqa_on_human_performance_end_results(args.results_file, args.images_dir)
        elif args.result_type == "2d_visual_search":
            if "vstar" in str(args.results_file): 
                results, metadata = get_2dvs_vstar_results(args.results_file, args.images_dir)
            elif "dyfo" in str(args.results_file):
                results, metadata = get_2dvs_dyfo_results(args.results_file, args.images_dir)
            else:
                print("Error: Unknown 2D visual search results format")
                return 1
        print(f"Loaded {len(results)} VQA results from {args.results_file}")
    elif args.result_type == "human_performance":
        if not args.results_file:
            print("Error: --results_file is required for human performance results")
            return 1
        if not args.results_file.exists():
            print(f"Error: Human performance results file not found: {args.results_file}")
            return 1
        results, metadata = get_human_performance_results(args.results_file)
    elif args.result_type == "e3vs_vlm":
        if not args.results_dir:
            print("Error: --results_dir is required for e3vs_vlm results")
            return 1
        if not args.results_dir.exists():
            print(f"Error: Results directory not found: {args.results_dir}")
            return 1
        
        # Load 3D visual search results
        results, metadata = get_e3vs_vlm_results(args.results_dir, args.images_dir, args.episode_info_file, args.evaluate_per_episode)
        print(f"Loaded {len(results)} results from {args.results_dir}")
    else:
        raise ValueError(f"Invalid result type: {args.result_type}")

    print(f"VQA Model: {metadata.get('model_name', 'unknown')}")
    
    # Print viewpoints if available
    if "viewpoints" in metadata and metadata["viewpoints"]:
        print(f"Viewpoints: {', '.join(metadata['viewpoints'])}")

    api_key = os.environ.get("OPENAI_API_KEY")

    # Initialize GPT evaluator (skipped in --dry_run: inputs are verified without the API)
    evaluator = None
    if args.dry_run:
        if args.result_type != "e3vs_vlm":
            print("Error: --dry_run currently supports --result_type e3vs_vlm only")
            return 1
        print("[dry-run] Skipping judge/API initialization; verifying inputs only (no OPENAI_API_KEY needed).")
    else:
        try:
            if "gpt" in args.model.lower():
                evaluator = GPTEvaluator(model_name=args.model, api_key=api_key)
            print(f"Using {args.model} for evaluation")
        except ValueError as e:
            print(f"Error: {e}")
            return 1
    
    
    if args.use_images:
        filename_end = "vlm_as_a_judge"
    else:
        filename_end = "llm_as_a_judge"

    # Tag output filenames with the actual judge model (e.g. gpt-5.1 -> gpt_5.1)
    model_tag = args.model.replace("-", "_")

    # Set up per-episode output directory if needed
    per_episode_dir = None
    if args.save_per_episode:
        # Determine the output path first to set up per-episode directory
        if args.output is None:
            if args.result_type in ["vqa", "2d_visual_search", "human_performance_vqa", "vqa_on_human_performance_end"]:
                temp_output_path = args.results_file.parent / f"{args.results_file.stem}_evaluated_{filename_end}_{args.prompt_type}_{model_tag}.json"
            elif args.result_type == "human_performance":
                temp_output_path = args.results_file.parent / f"{args.results_file.stem}_evaluated_{filename_end}_{args.prompt_type}_{model_tag}.json"
            else:
                temp_output_path = args.results_dir / f"results_evaluated_{filename_end}_{args.prompt_type}_{model_tag}.json"
        else:
            temp_output_path = args.output
        
        # Set per-episode directory
        if args.per_episode_output_dir:
            per_episode_dir = args.per_episode_output_dir
        else:
            per_episode_dir = temp_output_path.parent / "per_episode"
        
        # Create directory if it doesn't exist
        per_episode_dir.mkdir(parents=True, exist_ok=True)
        print(f"Per-episode results will be saved to: {per_episode_dir}")
    
    # Set default output path first to check for existing results
    if args.output is None:
        if args.result_type in ["vqa", "2d_visual_search", "human_performance_vqa", "vqa_on_human_performance_end"]:
            output_path = args.results_file.parent / f"{args.results_file.stem}_evaluated_{filename_end}_{args.prompt_type}_{model_tag}.json"
        else:
            output_path = args.results_dir / f"results_evaluated_1_5_{filename_end}_{args.prompt_type}_{model_tag}.json"
    else:
        output_path = args.output
    
    # Load existing evaluated results if available
    existing_evaluated_results = {}
    if output_path.exists() and not args.force_overwrite:
        print(f"Found existing evaluation results at: {output_path}")
        print("Loading existing results to skip already evaluated episodes...")
        try:
            with output_path.open("r", encoding="utf-8") as f:
                existing_data = json.load(f)
                # Create a mapping of episode_index to evaluated result
                for existing_result in existing_data.get("results", []):
                    episode_idx = existing_result.get("episode_index")
                    if episode_idx is not None:
                        existing_evaluated_results[episode_idx] = existing_result
                print(f"Loaded {len(existing_evaluated_results)} existing evaluated episodes")
        except Exception as e:
            print(f"Warning: Could not load existing results: {e}")
            print("Will proceed with fresh evaluation")
            existing_evaluated_results = {}
    
    # Evaluate each result
    evaluated_results = []
    dry_run_records = []

    # Determine which viewpoints to evaluate
    # viewpoints_to_eval = metadata.get("viewpoints", ["start", "end", "unanswerable"])
    # viewpoints_to_eval = ["no_image"]
    viewpoints_to_eval = args.viewpoints_to_evaluate

    # Load invalid episodes if the directory exists
    scene_id = results[0].get("metadata", {}).get("scene_id", "unknown_scene")
    invalid_episodes_jsonl_path = args.invalid_episodes_jsonl_dir / f"{scene_id}.jsonl"
    invalid_episode_indices = []
    if invalid_episodes_jsonl_path.exists():
        with invalid_episodes_jsonl_path.open("r", encoding="utf-8") as f:
            for line in f:
                try:
                    episode_index = json.loads(line)["episode_index"]
                    if episode_index is not None and episode_index not in invalid_episode_indices:
                        invalid_episode_indices.append(episode_index)
                except json.JSONDecodeError:
                    continue
        print(f"Skipping {len(invalid_episode_indices)} invalid episodes from {invalid_episodes_jsonl_path}")

    # Count skipped episodes
    skipped_count = 0

    for i, result in enumerate(results):
        episode_idx = result["episode_index"]
        scene_id = result["scene_id"]
        # Skip invalid episodes
        if episode_idx in invalid_episode_indices:
            print(f"\nSkipping episode {episode_idx} ({i+1}/{len(results)}) - marked as invalid")
            continue
        
        # Check if this episode was already evaluated
        if episode_idx in existing_evaluated_results:
            print(f"\nSkipping episode {episode_idx} ({i+1}/{len(results)}) - already evaluated")
            # Use existing evaluation result
            evaluated_results.append(existing_evaluated_results[episode_idx])
            skipped_count += 1
            continue
        
        question = result["question"]
        ground_truth = result["ground_truth_answer"]

        # Prepare image paths if using images
        image_paths = {}
        if args.use_images:
            if args.prompt_type in ["goal_end_image"]:
                for viewpoint in viewpoints_to_eval:
                    image_paths["goal"] = _resolve_viewpoint_image(result, scene_id, "goal", args)
                    if viewpoint=="bird_view":
                        image_paths["bird_view"] = os.path.join(args.bird_view_dir, f"{scene_id}.png")
                        continue
                    elif viewpoint =="human_performance_end":
                        image_file_name = result.get("human_performance_end_image", "")
                        image_paths["human_performance_end"] = str(args.images_dir / image_file_name)
                        # continue
                    else:
                        image_key = f"{viewpoint}_image"
                        image_value = result.get(image_key, "")

                        # import pdb; pdb.set_trace()
                        if "end"==viewpoint:
                            image_value = result.get("end_image", "")
                        elif "no_image"==viewpoint:
                            continue
                        else:
                            image_value = _resolve_viewpoint_image(result, scene_id, viewpoint, args)
                        print(f"Viewpoint {viewpoint}: {image_value}")
                        if image_value:
                            image_candidate = Path(image_value)
                            if image_candidate.exists():
                                image_paths[viewpoint] = image_candidate
                            else:
                                # import pdb; pdb.set_trace()
                                print(f"Warning: {viewpoint} image not found: {image_candidate}")
                                continue
            else:
                for viewpoint in viewpoints_to_eval:
                    image_key = f"{viewpoint}_image"
                    image_value = result.get(image_key, "")
                    
                    if image_value:
                        image_candidate = Path(image_value)
                        if image_candidate.exists():
                            image_paths[viewpoint] = image_candidate
                        else:
                            print(f"Warning: {viewpoint} image not found: {image_candidate}")
                            continue

        print(f"\nEvaluating episode {episode_idx} ({i+1}/{len(results)})")
        print(f"Question: {question}")
        print(f"Ground truth: {ground_truth}")
        if args.use_images and image_paths:
            print(f"Using images: {', '.join(image_paths.keys())}")

        # Evaluate answers for each viewpoint
        evaluations = {}
        print(viewpoints_to_eval)
        if args.result_type in ["vqa", "2d_visual_search", "human_performance_vqa", "vqa_on_human_performance_end"]:
            for viewpoint in viewpoints_to_eval:
                answer_key = f"{viewpoint}_answer"
                answer = result.get(answer_key, "")
                
                # Skip if answer is not available
                if not answer_key in result:
                    continue
                
                # Get image path if available
                image_path = image_paths.get(viewpoint) if args.use_images else None
                goal_image_path = image_paths.get("goal") if args.prompt_type in ["goal_end_image"] else None
                print(question, ground_truth, answer)
                print(image_path, goal_image_path)
                
                # Evaluate
                # import pdb; pdb.set_trace()      
                eval_result = evaluate_and_log_answer(
                    evaluator=evaluator,
                    label=viewpoint.replace("_", " ").title(),
                    question=question,
                    ground_truth=ground_truth,
                    answer=answer,
                    end_image_path=image_path,
                    goal_image_path=goal_image_path,
                    prompt_type=args.prompt_type
                )
                print(eval_result)
                
                evaluations[f"{viewpoint}_evaluation"] = eval_result
            
            evaluated_result = {
                **result,
                **evaluations,
            }
        elif args.result_type == "human_performance":
            # For human performance results
            end_answer = result.get("end_answer", "")
            end_image_path = image_paths.get("end") if args.use_images else None
            goal_image_path = image_paths.get("goal") if args.prompt_type in ["goal_end_image"] else None
            print(end_answer, question, ground_truth)
            print(end_image_path, goal_image_path)
            end_eval = evaluate_and_log_answer(
                evaluator=evaluator,
                label="End",
                question=question,
                ground_truth=ground_truth,
                answer=end_answer,
                end_image_path=end_image_path,
                goal_image_path=goal_image_path,
                prompt_type=args.prompt_type
            )
            
            evaluated_result = {
                **result,
                "end_evaluation": end_eval,
            }
        else:
            # For e3vs_vlm
            end_answer = result.get("end_answer", "")
            end_image_path = image_paths.get("end") if args.use_images else None
            goal_image_path = image_paths.get("goal") if args.prompt_type in ["goal_end_image"] else None
            # goal_image_path = image_paths.get("goal") if args.prompt_type=="goal_end_image" else None

            if args.dry_run:
                dry_run_records.append(
                    _verify_payload_record(episode_idx, scene_id, end_image_path, goal_image_path)
                )
                continue

            print(end_answer, question, ground_truth)
            print(end_image_path, goal_image_path)
            
            end_eval = evaluate_and_log_answer(
                evaluator=evaluator,
                label="End",
                question=question,
                ground_truth=ground_truth,
                answer=end_answer,
                end_image_path=end_image_path,
                goal_image_path=goal_image_path,
                prompt_type=args.prompt_type
            )
            
            evaluated_result = {
                **result,
                "end_evaluation": end_eval,
            }
        
        evaluated_results.append(evaluated_result)
        
        # Save per-episode result if requested
        if args.save_per_episode and per_episode_dir:
            # Prepare single episode output
            episode_output = {
                "vqa_model": metadata.get("model_name", "unknown"),
                "evaluator_model": args.model,
                "evaluation_with_images": args.use_images,
                "episode_index": episode_idx,
                "result": evaluated_result
            }
            
            # Add viewpoints for VQA type
            if args.result_type in ["vqa", "2d_visual_search", "human_performance_vqa"]:
                episode_output["viewpoints"] = viewpoints_to_eval
            
            # Save to individual file
            episode_file = per_episode_dir / f"episode_{episode_idx:08d}_evaluated_1_5.json"
            with episode_file.open("w", encoding="utf-8") as f:
                json.dump(episode_output, f, ensure_ascii=False, indent=2)
            
            if args.show_details:
                print(f"  Saved to: {episode_file}")

    if args.dry_run:
        return _emit_dry_run_report(dry_run_records, args)

    # Calculate statistics
    total = len(evaluated_results)
    
    # Calculate averages dynamically for each viewpoint
    scores = {}
    viewpoint_averages = {}
    
    if args.result_type in ["vqa", "2d_visual_search", "human_performance_vqa"]:
        for viewpoint in viewpoints_to_eval:
            eval_key = f"{viewpoint}_evaluation"
            
            # Check if this viewpoint was evaluated (by checking the first result)
            if evaluated_results and eval_key in evaluated_results[0]:
                average = (
                    sum(r[eval_key]["score"] for r in evaluated_results if eval_key in r) / total
                    if total > 0 else 0.0
                )
                scores[f"{viewpoint}_average_score"] = round(average, 2)
                viewpoint_averages[viewpoint] = average
    
    # Calculate IoU and Distance averages for e3vs_vlm results
    if args.result_type == "e3vs_vlm":
        start_iou_average = (
            sum(r.get("start_iou", 0) for r in evaluated_results) / total
            if total > 0 else 0.0
        )
        end_iou_average = (
            sum(r.get("end_iou", 0) for r in evaluated_results) / total
            if total > 0 else 0.0
        )
        start_distance_average = (
            sum(r.get("start_distance", 0) for r in evaluated_results) / total
            if total > 0 else 0.0
        )
        end_distance_average = (
            sum(r.get("end_distance", 0) for r in evaluated_results) / total
            if total > 0 else 0.0
        )
        
        # Calculate IoU success rate (bool function: f(IoU>0)=1, f(IoU=0)=0)
        start_iou_success_rate = (
            sum(1 if r.get("start_iou", 0) > 0 else 0 for r in evaluated_results) / total
            if total > 0 else 0.0
        )
        end_iou_success_rate = (
            sum(1 if r.get("end_iou", 0) > 0 else 0 for r in evaluated_results) / total
            if total > 0 else 0.0
        )
        
        # Calculate average step count
        average_steps = (
            sum(r.get("num_steps", 0) for r in evaluated_results) / total
            if total > 0 else 0.0
        )
        
        # Add end evaluation average
        end_eval_average = (
            sum(r["end_evaluation"]["score"] for r in evaluated_results if "end_evaluation" in r) / total
            if total > 0 else 0.0
        )
        # collision_rate = 
        collisions_rate = (
            sum(1 if r["collision_info"]["collision_count"] > 0 else 0 for r in evaluated_results) / total
        )
        
        scores.update({
            "start_iou_average": start_iou_average,
            "end_iou_average": end_iou_average,
            "start_iou_success_rate": start_iou_success_rate,
            "end_iou_success_rate": end_iou_success_rate,
            "start_distance_average": start_distance_average,
            "end_distance_average": end_distance_average,
            "average_steps": average_steps,
            "collision_rate": collisions_rate,
        })

    # Prepare output
    if args.result_type in ["vqa", "2d_visual_search", "human_performance_vqa"]:
        output_data = {
            "vqa_model": metadata.get("model_name", "unknown"),
            "evaluator_model": args.model,
            "evaluation_with_images": args.use_images,
            "viewpoints": viewpoints_to_eval,
            "num_episodes": total,
            "scores": scores,
            "token_usage": {
                "prompt_tokens": evaluator.sum_prompt_tokens,
                "completion_tokens": evaluator.sum_output_tokens,
                "total_tokens": evaluator.sum_reasoning_tokens,
            },
            "results": evaluated_results
        }
    else:
        output_data = {
            "vqa_model": metadata.get("model_name", "unknown"),
            "evaluator_model": args.model,
            "evaluation_with_images": args.use_images,
            "num_episodes": total,
            "scores": scores,
            "token_usage": {
                "prompt_tokens": evaluator.sum_prompt_tokens,
                "completion_tokens": evaluator.sum_output_tokens,
                "total_tokens": evaluator.sum_reasoning_tokens,
            },
            "results": evaluated_results
        }

    # Save results (output_path already set earlier)
    with output_path.open("w", encoding="utf-8") as f:
        json.dump(output_data, f, ensure_ascii=False, indent=2)

    # Print summary
    print("\n" + "="*60)
    print("EVALUATION SUMMARY")
    print("="*60)
    print(f"Total episodes: {total}")
    if skipped_count > 0:
        print(f"Skipped (already evaluated): {skipped_count}")
        print(f"Newly evaluated: {total - skipped_count}")
    
    if args.result_type in ["vqa", "2d_visual_search", "human_performance_vqa"]:
        # Print scores for each evaluated viewpoint dynamically
        for viewpoint in viewpoints_to_eval:
            if viewpoint in viewpoint_averages:
                viewpoint_display = viewpoint.replace("_", " ").title()
                print(f"\n{viewpoint_display}:")
                print(f"  Average score: {viewpoint_averages[viewpoint]:.2f}/100")

    print(f"\nResults saved to: {output_path}")
    
    if args.save_per_episode and per_episode_dir:
        print(f"Per-episode results saved to: {per_episode_dir}")
    
    print("="*60)


if __name__ == "__main__":
    sys.exit(main())
