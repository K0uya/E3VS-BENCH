
import json
import logging
from pathlib import Path
from typing import Dict, Optional
import numpy as np
from e3vs.environments.base import Environment3D
from e3vs.agents.base_agent import BaseAgent
from e3vs.eval.metrics import Collisions
import os

logger = logging.getLogger(__name__)

class EpisodeEvaluator:
    """Evaluates a single episode using Environment and Agent."""

    def __init__(
        self,
        environment: Environment3D,
        agent: BaseAgent,
        vqa_agent: BaseAgent,
        output_dir: Path,
        action_setting: str = "default",
        collision_metrics: Optional[Collisions] = None,
    ):
        self.environment = environment
        self.agent = agent
        self.vqa_agent = vqa_agent
        self.max_steps = self.environment.config["max_steps"]
        self.output_dir = output_dir
        self.action_setting = action_setting
        self.collision_metrics = collision_metrics

        # Episode-specific attributes (will be set by reset_for_episode)
        self.episode_data = None
        self.episode_index = None
        self.question = None
        self.ground_truth_answer = None
        self.start_viewpoint = None
        self.backstep_num = None
        self.scene_id = None
        self.instance_id = None
        self.instance_name = None
        self.episode_dir = None
        self.decision_history = []
        self.observation_history = []
        self.pose_history = []  # List of 4x4 camera-to-world matrices
    
    def reset_for_episode(self, episode_data: Dict):
        """
        Reset evaluator for a new episode.
        
        Args:
            episode_data: Dictionary containing episode information
        """
        self.episode_data = episode_data
        self.episode_index = episode_data["episode_index"]
        self.question = episode_data["question"]
        self.ground_truth_answer = episode_data["answer"]
        self.start_viewpoint = int(episode_data["start_viewpoint"])
        # backstep_num is informational only (logged below); tolerate its absence
        # so the published dataset (which drops it) loads without KeyError.
        self.backstep_num = int(episode_data.get("backstep_num", 0))
        self.scene_id = episode_data["scene_id"]
        self.instance_id = int(episode_data["instance_id"])
        self.instance_name = episode_data["instance_name"]
        self.start_viewpoint_pose = np.array(episode_data["camera_pose_info"]["start_viewpoint"]["c2w"])
        self.goal_viewpoint_pose = np.array(episode_data["camera_pose_info"]["answerable_viewpoints"]["c2w"][str(episode_data["sampled_goal_viewpoint"]).zfill(2)])
        
        self.episode_dir = Path(os.path.join(self.output_dir, f"episode_{self.episode_index:08d}"))
        self.episode_dir.mkdir(parents=True, exist_ok=True)

        self.decision_history = []
        self.observation_history = []
        self.pose_history = []  # List of 4x4 camera-to-world matrices for each timestamp
        logger.info(f"scene_id: {self.scene_id}, instance_id: {self.instance_id}, start_viewpoint: {self.start_viewpoint}")
        self.environment.reset_for_episode(target_instance_id=self.instance_id, target_scene_id=self.scene_id)
        if self.environment.start_viewpoint=="unanswerable":
            self.environment.set_pose(self.start_viewpoint_pose)
        elif self.environment.start_viewpoint=="answerable":
            self.environment.set_pose(self.goal_viewpoint_pose)
        
        if self.collision_metrics is not None:
            self.collision_metrics.load_scene_mesh(self.scene_id)
    
    def run(self) -> Dict:
        """Run episode evaluation and return results."""
        logger.info(f"Episode {self.episode_index}: {self.question}")
        logger.info(f"Ground Truth: {self.ground_truth_answer}")
        logger.info(f"Start Viewpoint: {self.start_viewpoint}, Backstep: {self.backstep_num}")

        # Capture initial observation at step 0
        logger.info(f"--- Step 0 (Initial Pose) ---")
        initial_observation = self.environment.get_observation()
        initial_observation.image.save(self.episode_dir / f"step_{0:03d}.png")
        logger.debug(f"Initial position: {initial_observation.position}")
        logger.debug(f"Initial rotation (RPY): {initial_observation.rotation_rpy}")
        
        # Save initial pose (camera-to-world matrix)
        self.pose_history.append(initial_observation.c2w.copy())
        
        # Calculate start viewpoint metrics (distance and IoU)
        logger.info("Calculating start viewpoint metrics...")
        start_distance = self.environment.calculate_distance_to_target()
        logger.info(f"Start Distance to Target: {start_distance:.4f}")

        start_iou_dir = self.episode_dir / "iou_analysis_start"
        start_iou_dir.mkdir(exist_ok=True)
        start_iou = self.environment.calculate_instance_iou(save_dir=start_iou_dir)
        logger.info(f"Start IoU Score: {start_iou:.4f}")

        agent_answer = None
        observation = initial_observation
        # Add initial observation to history
        self.observation_history.append(initial_observation)

        step = 0  # Start from 0 to indicate initial observation
        while step < self.max_steps:
            logger.info(f"--- Step {step}/{self.max_steps-1} ---")

            possible_actions = self.environment.get_possible_actions(action_setting=self.action_setting)

            # Get target pixel coordinates if action_setting is not default
            target_pixel_coords = None
            if self.action_setting in ["easy_centroid", "easy_any_point"]:
                target_pixel_coords = self.environment._project_point_to_image(self.environment.target_pos)

            # Agent decides action(s)
            decision = self.agent.decide_action(
                observation, 
                self.question, 
                self.decision_history,
                self.observation_history,
                possible_actions=possible_actions,
                step=step,
                target_pixel_coords=target_pixel_coords,
            )

            # Check if we got action chunk or single action
            if "actions" in decision:
                # Action chunk mode
                actions = decision.get("actions", [])
                reasoning = decision.get("reasoning", "No reasoning")
                
                logger.info(f"Reasoning: {reasoning}")
                logger.info(f"Action Chunk ({len(actions)} actions): {actions}")
                logger.info(f"  Execution mode: {self.agent.action_chunk_execution}")

                if self.agent.action_chunk_execution == "sequential":
                    # Sequential execution: execute all actions in chunk
                    for i, action in enumerate(actions):
                        if step >= self.max_steps:
                            logger.info(f"Reached max steps during action chunk execution")
                            break

                        logger.info(f"  Executing action {i+1}/{len(actions)}: {action}")
                        
                        # Environment executes action and returns next observation
                        observation = self.environment.step(action)
                        # Save observation after action execution
                        observation.image.save(self.episode_dir / f"step_{(step+1):03d}.png")
                        # Add new observation to history
                        self.observation_history.append(observation)
                        # Save pose to history
                        self.pose_history.append(observation.c2w.copy())
                        
                        # Store individual action in history (for tracking)
                        action_decision = {
                            "reasoning": f"[Action {i+1}/{len(actions)} from chunk] {reasoning}",
                            "action": action,
                            "chunk_index": i,
                            "chunk_size": len(actions),
                            "execution_mode": "sequential"
                        }
                        self.decision_history.append(action_decision)
                        
                        step += 1
                        
                        if action == "stop":
                            logger.info(f"Stop action encountered in action chunk at index {i+1}")
                            break
                    
                    # If last action was stop, break from main loop
                    if actions and actions[-1] == "stop":
                        break
                        
                else:
                    # Weighted selection: select one action from chunk
                    selection_result = self.agent.select_action_from_chunk(actions)
                    action = selection_result["action"]
                    selected_index = selection_result["selected_index"]
                    normalized_weights = selection_result["weights"]
                    
                    logger.info(f"  Weights (decay={self.agent.action_chunk_decay}): {[f'{w:.4f}' for w in normalized_weights]}")
                    logger.info(f"  Selected action (index {selected_index}, weight {normalized_weights[selected_index]:.4f}): {action}")
                    
                    # Environment executes action and returns next observation
                    observation = self.environment.step(action)
                    # Save observation after action execution
                    observation.image.save(self.episode_dir / f"step_{step+1:03d}.png")
                    # Add new observation to history
                    self.observation_history.append(observation)
                    # Save pose to history
                    self.pose_history.append(observation.c2w.copy())
                    
                    # Store action in history with chunk metadata
                    action_decision = {
                        "reasoning": reasoning,
                        "action": action,
                        "action_chunk": actions,
                        "selected_index": selected_index,
                        "weights": normalized_weights,
                        "decay": self.agent.action_chunk_decay,
                        "execution_mode": "weighted"
                    }
                    self.decision_history.append(action_decision)
                    
                    step += 1
                    
                    if action == "stop":
                        logger.info(f"Stop action selected from chunk")
                        break
                    
            else:
                # Single action mode (backward compatibility)
                action = decision.get("action")
                reasoning = decision.get("reasoning", "No reasoning")

                logger.info(f"Reasoning: {reasoning}")
                logger.info(f"Action: {action}")

                if action == "stop":
                    self.decision_history.append(decision)
                    observation = self.environment.step(action)
                    # Save observation after action execution
                    observation.image.save(self.episode_dir / f"step_{step+1:03d}.png")
                    # Add new observation to history
                    self.observation_history.append(observation)
                    # Save pose to history
                    self.pose_history.append(observation.c2w.copy())
                    step += 1
                    break

                # Environment executes action and returns next observation
                if self.action_setting == "restrict_collision":
                    next_c2w = self.environment.get_next_c2w(action)
                    # Check collision for the trajectory
                    is_collided = self.collision_metrics.check_trajectory_collision(observation.c2w[:3, 3][np.newaxis, :], next_c2w[:3, 3][np.newaxis, :])[0]
                    self.collision_metrics.update_collision_stats(collided=is_collided)

                    if is_collided:
                        logger.warning(f"  Action '{action}' would result in collision. Skipping this action.")
                        # Add collision flag to decision and record in history
                        decision["collision"] = True
                        self.decision_history.append(decision)
                        # Save current observation (before collision) to show what agent saw
                        observation.image.save(self.episode_dir / f"step_{step+1:03d}.png")
                        # Even if action is skipped, we should still record the current observation and pose
                        self.observation_history.append(observation)
                        self.pose_history.append(self.environment.c2w.copy())
                    else:
                        observation = self.environment.step(action)
                        # Save observation after action execution
                        observation.image.save(self.episode_dir / f"step_{step+1:03d}.png")
                        # Add new observation to history
                        self.observation_history.append(observation)
                        # Save pose to history
                        self.pose_history.append(observation.c2w.copy())
                        # Record decision in history (no collision)
                        self.decision_history.append(decision)
                else:
                    observation = self.environment.step(action)
                    # Save observation after action execution
                    observation.image.save(self.episode_dir / f"step_{step+1:03d}.png")
                    # Add new observation to history
                    self.observation_history.append(observation)
                    # Save pose to history
                    self.pose_history.append(observation.c2w.copy())
                    # Record decision in history
                    self.decision_history.append(decision)
                
                step += 1

        # Answer question using VQA after stopping
        logger.info("Answering question based on current view...")
        agent_answer = self.vqa_agent.answer_question(observation, self.question)
        logger.info(f"Answer: {agent_answer}")
        decision["answer"] = agent_answer

        # Calculate end viewpoint metrics (distance and IoU)
        logger.info("Calculating end viewpoint metrics...")
        end_distance = self.environment.calculate_distance_to_target()
        logger.info(f"End Distance to Target: {end_distance:.4f}")

        end_iou_dir = self.episode_dir / "iou_analysis_end"
        end_iou_dir.mkdir(exist_ok=True)
        end_iou = self.environment.calculate_instance_iou(save_dir=end_iou_dir)
        logger.info(f"End IoU Score: {end_iou:.4f}")
        
        # Store metrics in decision history
        decision["end_distance"] = end_distance
        decision["end_iou"] = end_iou

        # Save camera poses as numpy array (concatenated 4x4 matrices)
        # Shape will be (num_timestamps, 4, 4)
        poses_array = np.array(self.pose_history)
        poses_save_path = self.episode_dir / "poses.npy"
        np.save(poses_save_path, poses_array)
        logger.info(f"Saved {len(self.pose_history)} camera poses to {poses_save_path}")
        logger.debug(f"  Poses array shape: {poses_array.shape}")
        
        # Collision detection (if enabled)
        collision_info = None
        
        if self.collision_metrics is not None:
            if self.action_setting == "restrict_collision":
                collision_info = self.collision_metrics.get_collision_info()
            else:
                logger.info("Calculating collision metrics...")
                collision_info = self.collision_metrics.check_poses_collision(poses_array)
                logger.info(f"Collision Count: {collision_info['collision_count']}/{collision_info['total_steps']}")
                logger.info(f"Collision Rate: {collision_info['collision_rate']*100:.2f}%")

        # Save results
        result = {
            "episode_index": self.episode_index,
            "question": self.question,
            "ground_truth_answer": self.ground_truth_answer,
            "agent_answer": agent_answer,
            "success": agent_answer is not None,
            "num_steps": len(self.decision_history),
            "decisions": self.decision_history,
            "start_distance": start_distance,
            "start_iou": start_iou,
            "end_distance": end_distance,
            "end_iou": end_iou,
        }
        
        # Add collision info if available
        if collision_info is not None:
            result["collision_info"] = collision_info
        with open(self.episode_dir / "result.json", "w") as f:
            json.dump(result, f, indent=2)

        logger.info(f"Episode {self.episode_index} completed.")
        logger.info(f"Agent answer: {agent_answer}")
        logger.info(f"Ground truth: {self.ground_truth_answer}")
        logger.info(f"Start Distance: {start_distance:.4f}, Start IoU: {start_iou:.4f}")
        logger.info(f"End Distance: {end_distance:.4f}, End IoU: {end_iou:.4f}")

        return result