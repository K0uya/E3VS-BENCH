import argparse
import sys
import os
import yaml
import json
import subprocess
import tempfile
import time
import shutil
from typing import Dict, List, Optional, Tuple
from pathlib import Path

# ==========================================
# Environment variable settings
# ==========================================
os.environ["VLLM_USE_V1"] = "0"
os.environ["VLLM_DISABLE_CUSTOM_ALL_REDUCE"] = "1"
os.environ["NCCL_P2P_DISABLE"] = "1"
os.environ["NCCL_IB_DISABLE"] = "1"
os.environ["VLLM_RPC_TIMEOUT"] = "600000"
os.environ["no_proxy"] = "localhost,127.0.0.1,::1"
# Disable Ray working_dir packaging (workaround for the 512MB error)
os.environ["RAY_RUNTIME_ENV_IGNORE_WORKING_DIR"] = "1"

# Remove proxy settings
if "http_proxy" in os.environ:
    del os.environ["http_proxy"]
if "https_proxy" in os.environ:
    del os.environ["https_proxy"]

def process_config_for_paths(env_config: dict, agent_config: dict) -> Tuple[dict, dict]:
    """Config processing only for path resolution (for the main process)"""
    def fmt(s: Optional[str]) -> Optional[str]:
        if s is None:
            return None
        if not isinstance(s, str):
            return s
        repl = {"model": agent_config["model"], 
                "action_coordinate": agent_config["action_coordinate"],
                "num_past_observations": agent_config["num_past_observations"],
                "num_past_actions": agent_config["num_past_actions"],
                "num_past_reasoning": agent_config["num_past_reasoning"],
                "action_chunk": agent_config["action_chunk"],
                "action_chunk_decay": agent_config["action_chunk_decay"],
                "use_cot": agent_config["use_cot"],
                "resolution": env_config["image_width"],}
        try:
            return s.format(**{k: v for k, v in repl.items() if v is not None})
        except Exception:
            return s

    env_config["episodes_file"] = fmt(env_config["episodes_file"])
    return env_config, agent_config

def load_episodes(episodes_file: Path, num_episodes: Optional[int] = None) -> List[Dict]:
    episodes = []
    with open(episodes_file, "r") as f:
        for line in f:
            if num_episodes and len(episodes) >= num_episodes:
                break
            episodes.append(json.loads(line.strip()))
    return episodes

def main():
    parser = argparse.ArgumentParser(description="3D Visual Search VLM Test with Parallel Execution")
    parser.add_argument('--config', type=Path, required=True, help='Path to config yaml')
    parser.add_argument('--output', type=str, required=True, help='Output directory for results')
    
    # Job-splitting settings
    parser.add_argument('--num_jobs', type=int, default=1, help='How many jobs (machines) to split all episodes across')
    parser.add_argument('--job_index', type=int, default=0, help='Index of the current job (0 ~ num_jobs-1)')
    
    # Parallelism / GPU settings
    parser.add_argument('--num_workers', type=int, default=1, help='Number of processes to run in parallel within this job')
    parser.add_argument('--gpus_per_worker', type=int, default=1, help='Number of GPUs to assign per worker (agent). Specify 2 when two are needed, e.g. for model parallelism')

    args = parser.parse_args()

    # Detect GPUs (taking CUDA_VISIBLE_DEVICES into account)
    # Import torch here only in this coordinator process, not in the worker processes
    import torch
    from e3vs.agents import AgentConfig
    
    visible_devices_count = torch.cuda.device_count()
    
    # Get the physical GPU IDs from the CUDA_VISIBLE_DEVICES environment variable
    cuda_visible_devices = os.environ.get("CUDA_VISIBLE_DEVICES", "")
    if cuda_visible_devices:
        # Convert the comma-separated physical GPU IDs into a list
        physical_gpu_ids = [int(x.strip()) for x in cuda_visible_devices.split(",") if x.strip()]
    else:
        # If not specified, use the detected GPUs numbered from 0
        physical_gpu_ids = list(range(visible_devices_count))
    
    print(f"Detected {visible_devices_count} visible GPUs")
    print(f"Physical GPU IDs: {physical_gpu_ids}")

    # GPU resource check
    required_gpus = args.num_workers * args.gpus_per_worker
    if required_gpus > len(physical_gpu_ids):
        print(f"WARNING: Required GPUs ({required_gpus}) > Available GPUs ({len(physical_gpu_ids)}).")
        print("Some workers will share GPUs or run on CPU, which may cause OOM or slowness.")
    
    # Load config
    config_content = yaml.safe_load(args.config.read_text()) or {}
    
    # Dummy processing for path resolution
    temp_env = config_content["Environment"].copy()
    temp_agent = AgentConfig().merge_config(config_content["SearchModel"])
    temp_env, _ = process_config_for_paths(temp_env, temp_agent)
    episodes_file = Path(temp_env["episodes_file"])
    
    all_episodes = load_episodes(episodes_file)
    
    # 1. Job Level Sharding
    job_episodes = all_episodes[args.job_index::args.num_jobs]
    print(f"Job {args.job_index}/{args.num_jobs} processing {len(job_episodes)}/{len(all_episodes)} episodes.")

    if len(job_episodes) == 0:
        print("No episodes assigned to this job.")
        return

    # 2. Worker Level Sharding & Execution
    worker_batches = []
    for i in range(args.num_workers):
        batch = job_episodes[i::args.num_workers]
        if batch:
            worker_batches.append(batch)
    
    actual_workers = len(worker_batches)
    
    # Create temporary files for each worker
    temp_dir = tempfile.mkdtemp(prefix="vllm_worker_")
    print(f"Using temp directory for worker communication: {temp_dir}")
    
    worker_processes = []
    result_files = []
    
    try:
        for i, batch in enumerate(worker_batches):
            # GPU assignment logic (uses physical GPU IDs)
            start_idx = (i * args.gpus_per_worker) % len(physical_gpu_ids)
            assigned_gpus = []
            for k in range(args.gpus_per_worker):
                assigned_gpus.append(physical_gpu_ids[(start_idx + k) % len(physical_gpu_ids)])
            
            # Save episodes and config to temporary files
            episodes_json = os.path.join(temp_dir, f"worker_{i}_episodes.json")
            config_json = os.path.join(temp_dir, f"worker_{i}_config.json")
            result_json = os.path.join(temp_dir, f"worker_{i}_result.json")
            
            with open(episodes_json, 'w') as f:
                json.dump(batch, f)
            with open(config_json, 'w') as f:
                json.dump(config_content, f)
            
            result_files.append(result_json)
            
            # Launch the worker process
            # Launch with CUDA_VISIBLE_DEVICES set in the environment
            worker_env = os.environ.copy()
            worker_env["CUDA_VISIBLE_DEVICES"] = ",".join(map(str, assigned_gpus))
            
            worker_script = os.path.join(os.path.dirname(__file__), "worker.py")
            cmd = [
                sys.executable,  # python
                worker_script,
                "--worker_id", str(i),
                "--gpu_ids", ",".join(map(str, assigned_gpus)),
                "--episodes_json", episodes_json,
                "--config_json", config_json,
                "--output_dir", args.output,
                "--result_json", result_json,
            ]
            
            print(f"\nStarting Worker {i}:")
            print(f"  Command: {' '.join(cmd)}")
            print(f"  CUDA_VISIBLE_DEVICES: {worker_env['CUDA_VISIBLE_DEVICES']}")
            print(f"  Episodes: {len(batch)}")
            
            proc = subprocess.Popen(
                cmd,
                env=worker_env,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                bufsize=1  # Line buffered
            )
            worker_processes.append((i, proc))
        
        # Display all worker output in real time
        import select
        
        active_workers = {i: proc for i, proc in worker_processes}
        
        while active_workers:
            for worker_id in list(active_workers.keys()):
                proc = active_workers[worker_id]
                # Read the process output
                line = proc.stdout.readline()
                if line:
                    print(f"[W{worker_id}] {line.rstrip()}")
                
                # Check whether the process has finished
                if proc.poll() is not None:
                    # Read the remaining output
                    for line in proc.stdout:
                        print(f"[W{worker_id}] {line.rstrip()}")
                    
                    returncode = proc.returncode
                    if returncode != 0:
                        print(f"\n[WARNING] Worker {worker_id} exited with code {returncode}")
                    else:
                        print(f"\n[INFO] Worker {worker_id} completed successfully")
                    
                    del active_workers[worker_id]
            
            # Wait a little (to reduce CPU usage)
            time.sleep(0.1)
        
        # Aggregate all results
        results_agg = []
        total_success = 0
        total_skipped = 0
        
        for result_file in result_files:
            if os.path.exists(result_file):
                with open(result_file, 'r') as f:
                    res = json.load(f)
                results_agg.extend(res.get("results", []))
                total_success += res.get("success", 0)
                total_skipped += res.get("skipped", 0)
            else:
                print(f"WARNING: Result file not found: {result_file}")
        
    finally:
        # Cleanup: remove temporary files
        import shutil
        if os.path.exists(temp_dir):
            shutil.rmtree(temp_dir)
            print(f"\nCleaned up temp directory: {temp_dir}")

    summary = {
        "job_index": args.job_index,
        "num_jobs": args.num_jobs,
        "total_episodes_in_job": len(job_episodes),
        "evaluated_episodes": len(results_agg) - total_skipped,
        "skipped_episodes": total_skipped,
        "success_count": total_success,
        "success_rate": total_success / len(results_agg) if results_agg else 0,
        "results": results_agg,
    }

    output_dir = args.output
    os.makedirs(output_dir, exist_ok=True)
    
    # Copy the config file to the output directory (keeping the original filename)
    config_copy_path = os.path.join(output_dir, os.path.basename(args.config))
    shutil.copy(args.config, config_copy_path)
    print(f"Config file copied to: {config_copy_path}")
    
    summary_path = os.path.join(output_dir, f"summary_job_{args.job_index}.json")
    with open(summary_path, "w") as f:
        json.dump(summary, f, indent=2)

    print(f"\nJob {args.job_index} Completed. Success Rate: {summary['success_rate']*100:.1f}%")

if __name__ == "__main__":
    main()