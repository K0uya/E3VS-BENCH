#!/usr/bin/env python3
"""
Script run as an independent worker process.
Launched with CUDA_VISIBLE_DEVICES set.
"""
import os
import sys
import json
import argparse
from pathlib import Path
from typing import List, Dict
import traceback
import torch
import e3vs
from e3vs.agents import create_agent, AgentConfig, AgentInferenceError
from e3vs.environments import create_env
from e3vs.eval.evaluator import EpisodeEvaluator
from e3vs.eval.metrics import Collisions
import gc

def load_config(config_path: str) -> Dict:
    with open(config_path, 'r') as f:
        config = json.load(f)
    # Setup config
    agent_config = AgentConfig().merge_config(config["Agent"])
    env_config = config["Environment"]
    
    # Process config paths
    def fmt(s):
        if s is None or not isinstance(s, str):
            return s
        repl = {
            "model": agent_config["model"],
            "action_coordinate": agent_config["action_coordinate"],
            "num_past_observations": agent_config["num_past_observations"],
            "num_past_actions": agent_config["num_past_actions"],
            "num_past_reasoning": agent_config["num_past_reasoning"],
            "action_chunk": agent_config["action_chunk"],
            "action_chunk_decay": agent_config["action_chunk_decay"],
            "use_cot": agent_config["use_cot"],
            "resolution": env_config["image_width"],
        }
        try:
            return s.format(**{k: v for k, v in repl.items() if v is not None})
        except Exception:
            return s
    
    env_config["episodes_file"] = fmt(env_config["episodes_file"])
    env_config["gs_path"] = fmt(env_config["gs_path"])
    env_config["instance_ply"] = fmt(env_config["instance_ply"])
    env_config["output_dir"] = args.output_dir
    env_config["available_actions"] = agent_config["available_actions"]
    env_config["action_setting"] = agent_config["action_setting"]
    
    # Inject GPU info
    env_config["device"] = primary_device
    env_config["device_ids"] = remapped_gpu_ids
    agent_config["device_ids"] = remapped_gpu_ids
    
    # Additional config setup
    env_config["action_coordinate"] = agent_config["action_coordinate"]
    agent_config["action_step_size"] = env_config["action_step_size"]
    agent_config["rotation_step_size"] = env_config["rotation_step_size"]
    return agent_config, env_config
        


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--worker_id', type=int, required=True)
    parser.add_argument('--gpu_ids', type=str, required=True, help='Comma-separated GPU IDs (physical)')
    parser.add_argument('--episodes_json', type=str, required=True, help='JSON file with episodes for this worker')
    parser.add_argument('--config_json', type=str, required=True, help='JSON file with config')
    parser.add_argument('--output_dir', type=str, required=True)
    parser.add_argument('--result_json', type=str, required=True, help='Output JSON file for results')
    args = parser.parse_args()
    
    worker_id = args.worker_id
    gpu_ids = [int(x) for x in args.gpu_ids.split(',') if x]
    
    print(f"\n{'='*80}")
    print(f"[Worker {worker_id}] Process PID={os.getpid()}")
    print(f"[Worker {worker_id}] Physical GPU IDs: {gpu_ids}")
    print(f"[Worker {worker_id}] CUDA_VISIBLE_DEVICES={os.environ.get('CUDA_VISIBLE_DEVICES', 'not set')}")
    print(f"{'='*80}\n")
    
    # After setting CUDA_VISIBLE_DEVICES, GPUs are remapped to 0, 1, ...
    num_visible_gpus = torch.cuda.device_count()
    print(f"[Worker {worker_id}] torch.cuda.device_count() = {num_visible_gpus}")
    remapped_gpu_ids = list(range(num_visible_gpus))
    primary_device = f"cuda:0" if num_visible_gpus > 0 else "cpu"
    
    print(f"[Worker {worker_id}] Remapped GPU IDs: {remapped_gpu_ids}")
    print(f"[Worker {worker_id}] Primary device: {primary_device}\n")
    
    # Load episodes
    with open(args.episodes_json, 'r') as f:
        episodes = json.load(f)
    
    # Load config
    with open(args.config_json, 'r') as f:
        config = json.load(f)
    
    print(f"[Worker {worker_id}] Processing {len(episodes)} episodes.\n")
    
    try:
        # Setup config for SearchModel (Navigation)
        agent_config = AgentConfig().merge_config(config["SearchModel"])
        # Setup config for VQAModel
        vqa_config = AgentConfig().merge_config(config["VQAModel"])
        env_config = config["Environment"]
        
        # Process config paths
        def fmt(s):
            if s is None or not isinstance(s, str):
                return s
            repl = {
                "model": agent_config["model"],
                "action_coordinate": agent_config["action_coordinate"],
                "num_past_observations": agent_config["num_past_observations"],
                "num_past_actions": agent_config["num_past_actions"],
                "num_past_reasoning": agent_config["num_past_reasoning"],
                "action_chunk": agent_config["action_chunk"],
                "action_chunk_decay": agent_config["action_chunk_decay"],
                "use_cot": agent_config["use_cot"],
                "resolution": env_config["image_width"],
            }
            try:
                return s.format(**{k: v for k, v in repl.items() if v is not None})
            except Exception:
                return s
        
        env_config["episodes_file"] = fmt(env_config["episodes_file"])
        env_config["gs_path"] = fmt(env_config["gs_path"])
        env_config["instance_ply"] = fmt(env_config["instance_ply"])
        env_config["output_dir"] = args.output_dir
        env_config["available_actions"] = agent_config["available_actions"]
        env_config["action_setting"] = agent_config["action_setting"]
        
        # Inject GPU info
        env_config["device"] = primary_device
        env_config["device_ids"] = remapped_gpu_ids
        agent_config["device_ids"] = remapped_gpu_ids
        vqa_config["device_ids"] = remapped_gpu_ids
        vqa_config["verbose"] = agent_config["verbose"]
        
        # Additional config setup
        env_config["action_coordinate"] = agent_config["action_coordinate"]
        agent_config["action_step_size"] = env_config["action_step_size"]
        agent_config["rotation_step_size"] = env_config["rotation_step_size"]
        
        # Create agents
        print(f"[Worker {worker_id}] Creating navigation agent...")
        agent = create_agent(agent_config)
        
        print(f"[Worker {worker_id}] Creating VQA agent...")
        vqa_agent = create_agent(vqa_config)
        
        if hasattr(agent, "to"):
            agent.to(primary_device)
        if hasattr(vqa_agent, "to"):
            vqa_agent.to(primary_device)
        
        print(f"[Worker {worker_id}] Creating environment...")
        environment = create_env(env_config)
        

        if env_config.get("enable_collision_check", False):
            mesh_path_template = env_config.get("collision_mesh_path")
            collision_metrics = Collisions(mesh_path_template=mesh_path_template)
        else:
            collision_metrics = None
                        
        
        print(f"[Worker {worker_id}] Creating evaluator...")
        evaluator = EpisodeEvaluator(
            environment=environment, 
            agent=agent,
            vqa_agent=vqa_agent,
            output_dir=os.path.join(env_config["output_dir"]),
            action_setting=agent_config["action_setting"],
            collision_metrics=collision_metrics,
        )
        
        local_results = []
        skipped_count = 0
        success_count = 0
        
        for i, episode in enumerate(episodes):
            episode_index = episode.get("episode_index", "unknown")
            episode_dir = os.path.join(env_config["output_dir"], f"episode_{episode_index:04d}")
            result_file = os.path.join(episode_dir, "result.json")
            
            if os.path.exists(result_file):
                if env_config.get("overwrite", "error") == "error":
                    print(f"[Worker {worker_id}] Error: Result exists for ep {episode_index}")
                    continue 
                elif env_config["overwrite"] == "skip":
                    try:
                        with open(result_file, "r") as f:
                            result = json.load(f)
                        local_results.append(result)
                        if result.get("success"):
                            success_count += 1
                        skipped_count += 1
                        print(f"[Worker {worker_id}] Skipped episode {episode_index} ({i+1}/{len(episodes)})")
                        continue
                    except Exception:
                        pass
            
            try:
                print(f"[Worker {worker_id}] Running episode {episode_index} ({i+1}/{len(episodes)})...")
                
                evaluator.reset_for_episode(episode)
                result = evaluator.run()
                local_results.append(result)
                if result.get("success"):
                    success_count += 1
                print(f"[Worker {worker_id}] Episode {episode_index} completed. Success: {result.get('success')}")
            except Exception as e:
                scene_id = episode.get("scene_id", "unknown")
                print(f"\n{'='*80}")
                print(f"[Worker {worker_id}] ERROR occurred!")
                print(f"  Scene ID: {scene_id}")
                print(f"  Episode ID: {episode_index}")
                print(f"  Error Type: {type(e).__name__}")
                print(f"  Error Message: {str(e)}")
                print(f"{'='*80}")
                traceback.print_exc()
                print(f"{'='*80}\n")
                # A model-inference failure (e.g. an attention backend unusable on
                # this GPU) is systematic, not episode-specific: abort the whole
                # worker loudly rather than silently skipping every episode and
                # reporting a misleading summary.
                if isinstance(e, AgentInferenceError):
                    raise
            
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        
        # Save results
        result_data = {
            "results": local_results,
            "skipped": skipped_count,
            "success": success_count,
            "worker_id": worker_id
        }
        
        with open(args.result_json, 'w') as f:
            json.dump(result_data, f)
        
        print(f"\n[Worker {worker_id}] Completed. Success: {success_count}/{len(local_results)}")
        print(f"[Worker {worker_id}] Results saved to {args.result_json}\n")
        
    except Exception as e:
        print(f"[Worker {worker_id}] Critical Failure: {e}")
        traceback.print_exc()
        # Save empty results
        result_data = {
            "results": [],
            "skipped": 0,
            "success": 0,
            "worker_id": worker_id,
            "error": str(e)
        }
        with open(args.result_json, 'w') as f:
            json.dump(result_data, f)
        sys.exit(1)


if __name__ == "__main__":
    main()

