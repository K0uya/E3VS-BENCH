from .constrain import *
import logging
import math
from typing import Dict, List, Optional, Tuple, Any

import numpy as np
import torch

from e3vs.prompts.vqa_builder import VQAPromptBuilder 
from e3vs.prompts.navigation_builder import NavigationPromptBuilder
from e3vs.environments import Observation

logger = logging.getLogger(__name__)


class AgentInferenceError(RuntimeError):
    """Raised when an agent's underlying model fails to run inference.

    Used to surface hard failures (e.g. an attention backend that is unusable on
    the current GPU, or CUDA OOM) loudly instead of silently degrading to a
    no-op action like ``stop``. Callers (e.g. ``worker.py``) treat this as fatal.
    """


class AgentConfig:
    """
    Class that holds the agent's default configuration.
    Defined as a dict in a class variable.
    """
    # Define the default config as a dict in a class variable
    # Used purely as a data container
    DEFAULT_CONFIG = {
        "action_coordinate": "camera",  # "world" or "camera"
        "random_action": False,
        "num_past_observations": 0, # 0 or 1 = single image; 2+ = multi-image mode
        "num_past_reasoning": 0,
        "num_past_actions": 0,
        # vLLM config
        "gpu_memory_utilization": 0.9,
        "use_vllm": True,  # Enable vLLM for faster inference
        "tensor_parallel_size": 1,
        # Action chunking config
        "action_chunk": 0,
        "max_output_tokens": 128,
        
        "uses_think_tags": False,
        "include_cannot_answer_on_qa": False,
        "use_cot": False,
        "include_translation_info": True,
        "include_rotation_info": False,
        "thinking_process": None,
        "action_chunk_decay": 0.3,
        "action_chunk_execution": "weighted",  # "weighted" or "sequential"
        "available_actions": [
            "move_forward",
            "move_backward",
            "move_right",
            "move_left",
            "move_up",
            "move_down",
            "turn_left",
            "turn_right",
            "look_up",
            "look_down",
            "stop"
        ],
        "verbose": False,
        "thinking_process": ["SceneUnderstanding", "TargetIdentification", "CommonsenseReasoning", "SpatialPlanning", "PerceptualForecasting"], # or None, CombinedThinking(this is for a fine-tuned model on multiple CoT categories)
        "combined_thinking": False, # Whether to use combined thinking (single step with comprehensive reasoning) instead of separate steps with tags
        "max_output_tokens": 1024,
        "temperature": 0.0,
        "thinking_budget": 0,
        "thinking_level": "minimal", # for Gemini-3.0-flash: minimal, low, medium, or high
        "action_setting": "default", # ["default", "easy_centroid", "easy_any_point"]
        "mention_step0_target_centered": True,  # Whether to mention that target is centered at step 0
        "adapter_path": None,  # Path to local fine-tuned model adapter
        "raymap_injection": False,  # Whether to inject raymap into model input
    }

    def __init__(self):
        self.config = AgentConfig.DEFAULT_CONFIG.copy()

    def merge_config(self, user_config: dict) -> dict:
        for key, new_config_value in user_config.items():
            self.config[key] = new_config_value
        return self.config

class BaseAgent:
    """Base class for VLM agents that make navigation decisions."""
    
    # Alphabet to action mapping for visual prompting mode
    ALPHABET_TO_ACTION = {
        'a': 'move_forward',
        'b': 'move_backward',
        'c': 'move_left',
        'd': 'move_right',
        'e': 'turn_left',
        'f': 'turn_right',
        'g': 'move_up',
        'h': 'move_down',
        'i': 'look_up',
        'j': 'look_down',
    }
    
    def __init__(
        self,
        config: Optional[Dict[str, Any]] = None
    ):
        self.config = AgentConfig.DEFAULT_CONFIG.copy()

        # 2. Override (merge) the default values with the settings loaded from YAML
        if config:
            # Update the default values with the keys and values of the external config (yaml_config)
            self.config.update(config)
        self.model_name = self.config["model"]
        self.random_action = self.config["random_action"]
        self.num_past_observations = self.config["num_past_observations"]
        self.num_past_reasoning = self.config["num_past_reasoning"]  # Number of recent action history steps to include in prompt
        self.num_past_actions = self.config["num_past_actions"]  # Number of recent action history steps to include in prompt
        self.action_chunk = self.config["action_chunk"]  # Number of actions to predict in one decision
        self.action_chunk_decay = self.config["action_chunk_decay"]  # Decay parameter m for exponential weighting: wi = exp(-m * i)
        self.action_chunk_execution = self.config["action_chunk_execution"]  # "weighted" or "sequential"
        self.available_actions = self.config["available_actions"]
        self.max_output_tokens = self.config["max_output_tokens"]
        self.temperature = self.config["temperature"]
        self.thinking_budget = self.config["thinking_budget"]
        self.verbose = self.config["verbose"]
        self.thinking_level = self.config["thinking_level"] # for Gemini-3.0-flash: minimal, low, medium, or high

        self.total_prompt_tokens = 0
        self.total_output_tokens = 0
        self.total_thinking_tokens = 0

        self.vqa_prompt_builder = VQAPromptBuilder(self.config)
        self.navigation_prompt_builder = NavigationPromptBuilder(self.config)

    def select_action_from_chunk(self, actions: List[str]) -> Dict[str, any]:
        """
        Select a single action from predicted action chunk using weighted selection.
        Uses exponential decay weighting: wi = exp(-m * i)
        
        Args:
            actions: List of predicted actions
            
        Returns:
            Dictionary with 'action', 'selected_index', 'weights', and 'all_actions' keys
        """
        if not actions:
            return {
                "action": "stop",
                "selected_index": 0,
                "weights": [1.0],
                "all_actions": ["stop"]
            }
        
        # Calculate weights: wi = exp(-m * i)
        weights = [math.exp(-self.action_chunk_decay * i) for i in range(len(actions))]
        total_weight = sum(weights)
        normalized_weights = [w / total_weight for w in weights]
        
        # Select action with highest weight (greedy selection)
        # Alternative: use random.choices(range(len(actions)), weights=weights, k=1)[0] for stochastic selection
        selected_index = int(np.argmax(normalized_weights))  # Convert numpy.int64 to Python int for JSON serialization
        action = actions[selected_index]
        
        return {
            "action": action,
            "selected_index": selected_index,
            "weights": normalized_weights,
            "all_actions": actions
        }
    
    def _parse_response_to_action(self, response_text: str) -> Dict:
        """
        Parse response text to extract action from the last line.
        The entire response is stored as reasoning.
        
        Expected format:
        [Free-form reasoning text...]
        action: move_forward
        
        Args:
            response_text: Raw response text from the model
            
        Returns:
            Dictionary with 'action', 'reasoning', and 'error' keys
        """
        import re
        
        # If this is a thinking model, extract reasoning from <think></think> tags
        if self._uses_think_tags():
            # Extract content within <think></think> tags
            think_match = re.search(r'<think>(.*?)</think>', response_text, re.DOTALL | re.IGNORECASE)
            if think_match:
                reasoning = think_match.group(1).strip()
                # Get the text after </think> tag for action parsing
                action_text = response_text[think_match.end():].strip()
            else:
                # No think tags found, but this is a thinking model - treat entire response as reasoning
                reasoning = response_text.strip()
                action_text = response_text
        else:
            # Non-thinking model: use default behavior
            reasoning = response_text.strip()
            action_text = response_text
        
        # Look for "action: <action_name>" pattern in the last few lines
        lines = action_text.strip().split('\n')
        
        extracted_action = None
        
        # Search from the end of the response (last 5 lines)
        for line in reversed(lines[-5:]):
            line = line.strip()

            # Pattern: "action: move_forward"
            match = re.search(r'action\s*:\s*([a-z_]+)', line, re.IGNORECASE)
            if match:
                potential_action = match.group(1).strip()
                if potential_action in self.available_actions:
                    extracted_action = potential_action
                    break
        
        # If no action found, try searching the entire text
        if not extracted_action:
            match = re.search(r'action\s*:\s*([a-z_]+)', action_text, re.IGNORECASE)
            if match:
                potential_action = match.group(1).strip()
                if potential_action in self.available_actions:
                    extracted_action = potential_action
        
        # Fallback: search for any action keyword in the last part of text
        if not extracted_action:
            lower_text = action_text.lower()
            # Check last 200 chars for action keywords
            last_part = lower_text[-200:]

            if not extracted_action:
                # Prioritize "stop" if mentioned
                if "stop" in last_part:
                    extracted_action = "stop"
                else:
                    # Look for any action keyword
                    for action in self.available_actions:
                        if action.replace("_", " ") in last_part or action in last_part:
                            extracted_action = action
                            break
        
        # If still no action found, default to move_forward
        if not extracted_action:
            logger.error(f"Error: Could not extract valid action from response, defaulting to 'move_forward'")
            extracted_action = "move_forward"
            return {
                "reasoning": reasoning,
                "action": extracted_action,
                "error": True
            }
        
        return {
            "reasoning": reasoning,
            "action": extracted_action,
            "error": False
        }

    def get_token_usage(self) -> Dict[str, int]:
        """Get total token usage statistics."""
        return {
            "total_prompt_tokens": self.total_prompt_tokens,
            "total_output_tokens": self.total_output_tokens,
            "total_thinking_tokens": self.total_thinking_tokens,
        }
    
    def _parse_action_chunk_response(self, response_text: str) -> Dict:
        """
        Parse response text to extract action chunk (list of actions).
        The entire response is stored as reasoning.
        
        Expected format:
        [Free-form reasoning text...]
        actions: [move_forward, turn_right, move_forward, stop, stop]
        
        Args:
            response_text: Raw response text from the model
            
        Returns:
            Dictionary with 'actions' (list), 'reasoning', and 'error' keys
        """
        import re
        
        # If this is a thinking model, extract reasoning from <think></think> tags
        if self._uses_think_tags():
            # Extract content within <think></think> tags
            think_match = re.search(r'<think>(.*?)</think>', response_text, re.DOTALL | re.IGNORECASE)
            if think_match:
                reasoning = think_match.group(1).strip()
                # Get the text after </think> tag for action parsing
                action_text = response_text[think_match.end():].strip()
            else:
                # No think tags found, but this is a thinking model - treat entire response as reasoning
                reasoning = response_text.strip()
                action_text = response_text
        else:
            # Non-thinking model: use default behavior
            reasoning = response_text.strip()
            action_text = response_text
        
        # Look for "actions: [...]" pattern in the last few lines
        lines = action_text.strip().split('\n')
        
        extracted_actions = None
        
        # Search from the end of the response (last 5 lines)
        for line in reversed(lines[-5:]):
            line = line.strip()

            # Pattern: "actions: [move_forward, turn_right, ...]"
            match = re.search(r'actions\s*:\s*\[(.*?)\]', line, re.IGNORECASE)
            if match:
                actions_str = match.group(1).strip()
                # Split by comma and clean up
                potential_actions = [a.strip() for a in actions_str.split(',')]
                # Validate actions
                valid_actions = [a for a in potential_actions if a in self.available_actions]
                
                if valid_actions:
                    extracted_actions = valid_actions[:self.action_chunk]
                    # Pad with 'stop' if needed
                    while len(extracted_actions) < self.action_chunk:
                        extracted_actions.append("stop")
                    break
        
        # If no actions found, try searching the entire text
        if not extracted_actions:
            match = re.search(r'actions\s*:\s*\[(.*?)\]', action_text, re.IGNORECASE)
            if match:
                actions_str = match.group(1).strip()
                potential_actions = [a.strip() for a in actions_str.split(',')]
                valid_actions = [a for a in potential_actions if a in self.available_actions]

                if valid_actions:
                    extracted_actions = valid_actions[:self.action_chunk]
                    while len(extracted_actions) < self.action_chunk:
                        extracted_actions.append("stop")
        
        # Fallback: use single action parsing
        if not extracted_actions:
            logger.warning(f"Action chunk parsing failed, falling back to single action...")
            single_action_result = self._parse_response_to_action(response_text)
            action = single_action_result.get("action", "move_forward")
            extracted_actions = [action] * self.action_chunk
            
            return {
                "reasoning": reasoning,
                "actions": extracted_actions,
                "error": single_action_result.get("error", True)
            }
        
        return {
            "reasoning": reasoning,
            "actions": extracted_actions,
            "error": False
        }
    
    def answer_question(self, observation: Observation, question: str) -> str:
        """
        Answer a question about the current observation.
        Must be implemented by subclasses.
        """
        raise NotImplementedError("Subclass must implement answer_question")
    
    def decide_action(
        self, 
        observation: Observation, 
        question: str, 
        history: Optional[List[Dict]] = None,
        observation_history: Optional[List[Observation]] = None,
        possible_actions: Optional[List[str]] = None,
        step: int = None,
        target_pixel_coords: Optional[Tuple[int, int]] = None,
    ) -> Dict:
        """
        Decide next action based on observation and question.
        Must be implemented by subclasses.
        """
        raise NotImplementedError("Subclass must implement decide_action")
    
    def _uses_think_tags(self) -> bool:
        """
        Whether this agent uses <think></think> tags to wrap reasoning.
        Override in subclasses for models that use <think></think> format.
        
        Returns:
            True if the model uses <think></think> tags, False otherwise
        """
        return False
    
    def __del__(self):
        """Cleanup model resources."""
        import gc
        if hasattr(self, 'llm') and self.llm is not None:
            # Clean up vLLM
            del self.llm
        if hasattr(self, 'model') and self.model is not None:
            del self.model
        if hasattr(self, 'processor'):
            del self.processor
        gc.collect()
        torch.cuda.empty_cache()


    def _get_observation_images(
        self, 
        observation: Observation, 
        observation_history: Optional[List[Observation]] = None
    ) -> Tuple[List[Observation], List[str]]:
        """
        Get observation images to include in prompt based on num_past_observations
        
        Returns:
            Tuple of:
            - List of observations to include
            - List of text descriptions for each observation
        """
        observations_to_include = []
        descriptions = []
        
        # For single_image mode, only use current observation regardless of num_past_observations
        if self.num_past_observations == 0:
            observations_to_include.append(observation)
            descriptions.append("\nCurrent observation:")
        # For multi-observation modes, use num_past_observations
        elif self.num_past_observations > 0:
            if self.num_past_observations > 1 and observation_history is not None and len(observation_history) > 0:
                # Include past images (min() ensures we don't exceed available history, e.g., at step 2)
                num_past_images = min(self.num_past_observations - 1, len(observation_history))
                total_frames = num_past_images + 1
                
                # Indicate actual number of frames shown (may be less than requested at early steps)
                requested_frames = self.num_past_observations
                if total_frames < requested_frames:
                    descriptions.append(f"\nObservation frames (showing {total_frames}/{requested_frames} requested frames - limited by available history):")
                else:
                    descriptions.append(f"\nObservation frames (showing {total_frames} most recent frames):")
                
                if num_past_images > 0:
                    past_observations = observation_history[-num_past_images:]
                    for i, past_obs in enumerate(past_observations):
                        step_number = len(observation_history) - num_past_images + i
                        observations_to_include.append(past_obs)
                        descriptions.append(f"Frame {i+1}/{total_frames} (step {step_number}):")
                
                # Add current frame
                observations_to_include.append(observation)
                descriptions.append(f"Frame {total_frames}/{total_frames} (current):")
            else:
                # Single frame mode (fallback when no history available)
                observations_to_include.append(observation)
                descriptions.append("\nCurrent observation:")
        else:
            # Default to single frame
            observations_to_include.append(observation)
            descriptions.append("\nCurrent observation:")
        
        return observations_to_include, descriptions
