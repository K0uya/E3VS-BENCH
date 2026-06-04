"""
Step3-VL Agent for 3D Visual Search.

This module implements an agent that uses Step3-VL-10B model for navigation decisions.
"""

import gc
import logging
import random
from typing import Dict, List, Optional, Tuple

import torch
from PIL import Image

from .base_agent import BaseAgent
from e3vs.environments import Observation


logger = logging.getLogger(__name__)

VERBOSE = True


class Step3VLAgent(BaseAgent):
    """Agent that uses Step3-VL-10B to make navigation decisions."""

    def __init__(
        self,
        config: Dict,
    ):
        """
        Initialize Step3-VL Agent.
        
        Args:
            model_name: HuggingFace model name/path
            temperature: Sampling temperature (0.0 for greedy)
            max_output_tokens: Maximum number of tokens to generate
            config: Configuration dictionary from YAML
            device: Device to run model on
        """
        super().__init__(config)
        
        self.model_name = config["model"]
        self.temperature = config["temperature"]
        self.max_output_tokens = config["max_output_tokens"]
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        
        # Import here to avoid requiring transformers for other agents
        try:
            from transformers import AutoProcessor, AutoModelForCausalLM
        except ImportError:
            raise RuntimeError("transformers not available. Please install: pip install transformers")
        
        # Key mapping for Step3-VL model
        self.key_mapping = {
            "^vision_model": "model.vision_model",
            r"^model(?!\.(language_model|vision_model))": "model.language_model",
            "vit_large_projector": "model.vit_large_projector",
        }
        
        # Initialize processor and model
        logger.info(f"Loading Step3-VL processor from {self.model_name}...")
        self.processor = AutoProcessor.from_pretrained(
            self.model_name,
            trust_remote_code=True
        )
        
        logger.info(f"Loading Step3-VL model from {self.model_name}...")
        self.model = AutoModelForCausalLM.from_pretrained(
            self.model_name,
            trust_remote_code=True,
            device_map="auto",
            torch_dtype="auto",
            key_mapping=self.key_mapping
        ).eval()
        
        logger.info(f"Step3-VL Agent initialized successfully")
    
    def _prepare_messages(self, image: Image.Image, user_prompt: Optional[str] = None, system_prompt: Optional[str] = None) -> List[Dict]:
        """
        Prepare messages in the format expected by Step3-VL.
        
        Args:
            image: PIL Image
            user_prompt: Text prompt (user message)
            system_prompt: Optional system prompt
            
        Returns:
            List of message dictionaries
        """
        messages = []
        if self.config["verbose"]:
            logger.debug(f"System Prompt: {system_prompt}")
            logger.debug(f"User Prompt: {user_prompt}")
        # Add system message if provided
        if system_prompt:
            messages.append({
                "role": "system",
                "content": [
                    {"type": "text", "text": system_prompt}
                ]
            })
        
        # Add user message with image
        messages.append({
            "role": "user",
            "content": [
                {"type": "image", "image": image},
                {"type": "text", "text": user_prompt}
            ]
        })
        
        return messages
    
    def _prepare_multi_image_messages(self, images: List[Image.Image], user_prompt: str, system_prompt: Optional[str] = None) -> List[Dict]:
        """
        Prepare messages with multiple images.
        
        Args:
            images: List of PIL Images
            text: Text prompt (user message)
            system_prompt: Optional system prompt
            
        Returns:
            List of message dictionaries
        """
        content = []

        # Add all images
        for image in images:
            content.append({"type": "image", "image": image})
        
        # Add user text prompt at the end
        content.append({"type": "text", "text": user_prompt})
        
        # Create messages with single user role containing all content
        messages = [
            {
                "role": "system",
                "content": [{"type": "text", "text": system_prompt}]
            },
            {
                "role": "user",
                "content": content
            }
        ]
        
        return messages
    
    def _generate_response(self, messages: List[Dict], temperature: float = None) -> tuple[str, int]:
        """
        Generate response using Step3-VL model.
        
        Args:
            messages: Messages in Step3-VL format
            temperature: Sampling temperature (None to use self.temperature)
            
        Returns:
            tuple: (response_text, output_token_count)
        """
        if temperature is None:
            temperature = self.temperature
        
        # Prepare inputs
        inputs = self.processor.apply_chat_template(
            messages,
            add_generation_prompt=True,
            tokenize=True,
            return_dict=True,
            return_tensors="pt"
        ).to(self.model.device)
        
        # Generate
        do_sample = temperature > 0
        
        with torch.no_grad():
            generate_ids = self.model.generate(
                **inputs,
                max_new_tokens=self.max_output_tokens,
                do_sample=do_sample,
                temperature=temperature if do_sample else None,
            )
        
        # Decode only the generated tokens (exclude input)
        input_length = inputs["input_ids"].shape[-1]
        generated_tokens = generate_ids[0, input_length:]
        response = self.processor.decode(generated_tokens, skip_special_tokens=True)
        logger.debug("raw response: %s", response)
        logger.debug("response after think token: %s", response.split("</think>")[-1].strip())
        
        # Count output tokens
        output_tokens = len(generated_tokens)
        
        return response, output_tokens
    
    def answer_question(self, observation: Observation, question: str) -> str:
        """
        Answer a question about the current observation using Step3-VL.
        This is called after the agent stops.
        
        Args:
            observation: Current observation from environment
            question: Question to answer
            
        Returns:
            Generated answer text
        """
        # Build VQA system prompt
        system_prompt = self.vqa_prompt_builder.build_system_prompt()
        
        # Build VQA user prompt
        user_prompt = self.vqa_prompt_builder.build_user_prompt(observation, question)
        
        try:
            # Prepare messages with separate system and user roles
            messages = self._prepare_messages(observation.image, user_prompt=user_prompt, system_prompt=system_prompt)
            
            # Generate answer with temperature=0 for VQA
            answer, _ = self._generate_response(messages, temperature=0.0)
            
            return answer.strip()
            
        except Exception as e:
            logger.error(f"Error in VQA: {e}")
            return f"Error: {e}"
    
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
        
        Args:
            observation: Current observation
            question: Question to answer
            history: History of decisions
            observation_history: History of observations (for including past images)
            possible_actions: List of possible actions for this step (if action_setting != "default")
            step: Current step number (for special handling at step 0)
            target_pixel_coords: Pixel coordinates (x, y) of target object in current view
        """
        if self.random_action:
            if self.action_chunk > 1:
                return {
                    "reasoning": "Random actions",
                    "actions": [random.choice(self.available_actions) for _ in range(self.action_chunk)],
                    "error": False
                }
            else:
                return {
                    "reasoning": "Random action",
                    "action": random.choice(self.available_actions),
                    "error": False
                }
        
        # Build system prompt using NavigationPromptBuilder
        system_prompt = self.navigation_prompt_builder.build_system_prompt(possible_actions)
        
        # Build user prompt using NavigationPromptBuilder
        user_prompt = self.navigation_prompt_builder.build_user_prompt(
            observation, question, history, step, target_pixel_coords
        )
        
        # Get observation images using common method from base agent
        observations_to_include, image_descriptions = self._get_observation_images(observation, observation_history)
        
        try:
            # Handle multi-image support if history images are included
            if len(observations_to_include) > 1:
                # Multi-image: prepare messages with all images
                images = [obs.image for obs in observations_to_include]

                messages = self._prepare_multi_image_messages(images, user_prompt=user_prompt, system_prompt=system_prompt)
                
                # Generate response
                response_text, output_tokens = self._generate_response(messages)
            else:
                # Single image: use current observation only
                current_image = observations_to_include[0].image
                
                messages = self._prepare_messages(current_image, user_prompt=user_prompt, system_prompt=system_prompt)
                
                # Generate response
                response_text, output_tokens = self._generate_response(messages)
            
            if VERBOSE:
                logger.debug(f"Step3-VL Response: {response_text}")
                logger.debug(f"Output tokens: {output_tokens}")
            
            if not response_text:
                return {
                    "reasoning": "Empty response",
                    "action": "move_forward",
                    "error": True,
                    "output_tokens": output_tokens
                }
            
            # Use appropriate parsing method based on action_chunk
            if self.action_chunk > 1:
                action_data = self._parse_action_chunk_response(response_text)
                action_data["output_tokens"] = output_tokens
            else:
                action_data = self._parse_response_to_action(response_text)
                action_data["output_tokens"] = output_tokens
            action_data["reasoning"] = response_text  # Optionally include full response as reasoning for better interpretability
            return action_data
            
        except Exception as e:
            logger.error(f"Error in agent decision: {e}")
            import traceback
            traceback.print_exc()
            return {"reasoning": f"Error: {e}", "action": "stop", "error": True}
    
    def __del__(self):
        """Cleanup model resources."""
        if hasattr(self, 'model'):
            del self.model
            del self.processor
            gc.collect()
            torch.cuda.empty_cache()
