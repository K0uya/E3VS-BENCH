"""
InternVL Agent for 3D Visual Search.

This module implements an agent that uses InternVL 3.5 model for navigation decisions.
"""

import gc
import logging
import random
from typing import Dict, List, Optional, Tuple

import torch

from .base_agent import BaseAgent
from e3vs.environments import Observation


logger = logging.getLogger(__name__)

VERBOSE = True


class InternVLAgent(BaseAgent):
    """Agent that uses InternVL 3.5 to make navigation decisions."""

    def __init__(
        self,
        config: Dict,
    ):
        """
        Initialize InternVL Agent.
        
        Args:
            model_name: HuggingFace model name/path
            temperature: Sampling temperature (0.0 for greedy)
            max_output_tokens: Maximum number of tokens to generate
            config: Configuration dictionary from YAML
            device: Device to run model on
        """
        super().__init__(config)
        
        self.model_name = self.config["model"]
        self.temperature = config["temperature"]
        self.max_output_tokens = config["max_output_tokens"]
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        
        # Import here to avoid requiring transformers for other agents
        try:
            from transformers import AutoModel, AutoTokenizer
            import torchvision.transforms as T
            from torchvision.transforms.functional import InterpolationMode
            self.T = T
            self.InterpolationMode = InterpolationMode
        except ImportError:
            raise RuntimeError("transformers not available. Please install: pip install transformers torchvision")
        
        # Initialize model and tokenizer
        logger.info(f"Loading InternVL model from {self.model_name}...")
        self.tokenizer = AutoTokenizer.from_pretrained(
            self.model_name,
            trust_remote_code=True,
            use_fast=False
        )
        
        self.model = AutoModel.from_pretrained(
            self.model_name,
            torch_dtype=torch.bfloat16,
            low_cpu_mem_usage=True,
            use_flash_attn=True,
            trust_remote_code=True,
            device_map="auto"
        ).eval()
        
        logger.info(f"InternVL Agent initialized successfully")
    
    def set_system_message(self, system_prompt: str):
        """Set system message for the model."""
        self.model.system_message = system_prompt
    
    def _build_transform(self, input_size):
        """Build image transform pipeline."""
        IMAGENET_MEAN = (0.485, 0.456, 0.406)
        IMAGENET_STD = (0.229, 0.224, 0.225)
        
        transform = self.T.Compose([
            self.T.Lambda(lambda img: img.convert('RGB') if img.mode != 'RGB' else img),
            self.T.Resize((input_size, input_size), interpolation=self.InterpolationMode.BICUBIC),
            self.T.ToTensor(),
            self.T.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD)
        ])
        return transform
    
    def _find_closest_aspect_ratio(self, aspect_ratio, target_ratios, width, height, image_size):
        """Find the closest aspect ratio from target ratios."""
        best_ratio_diff = float('inf')
        best_ratio = (1, 1)
        area = width * height
        for ratio in target_ratios:
            target_aspect_ratio = ratio[0] / ratio[1]
            ratio_diff = abs(aspect_ratio - target_aspect_ratio)
            if ratio_diff < best_ratio_diff:
                best_ratio_diff = ratio_diff
                best_ratio = ratio
            elif ratio_diff == best_ratio_diff:
                if area > 0.5 * image_size * image_size * ratio[0] * ratio[1]:
                    best_ratio = ratio
        return best_ratio
    
    def _dynamic_preprocess(self, image, min_num=1, max_num=12, image_size=448, use_thumbnail=False):
        """
        Dynamic preprocessing of image based on aspect ratio.
        Splits image into tiles based on closest aspect ratio to maximize quality.
        """
        orig_width, orig_height = image.size
        aspect_ratio = orig_width / orig_height

        # calculate the existing image aspect ratio
        target_ratios = set(
            (i, j) for n in range(min_num, max_num + 1) for i in range(1, n + 1) for j in range(1, n + 1) if
            i * j <= max_num and i * j >= min_num)
        target_ratios = sorted(target_ratios, key=lambda x: x[0] * x[1])

        # find the closest aspect ratio to the target
        target_aspect_ratio = self._find_closest_aspect_ratio(
            aspect_ratio, target_ratios, orig_width, orig_height, image_size)

        # calculate the target width and height
        target_width = image_size * target_aspect_ratio[0]
        target_height = image_size * target_aspect_ratio[1]
        blocks = target_aspect_ratio[0] * target_aspect_ratio[1]
        
        if VERBOSE:
            logger.debug("Original (W,H): %s %s Target (W,H): %s %s Blocks: %s", orig_width, orig_height, target_width, target_height, blocks)
        
        # resize the image
        resized_img = image.resize((target_width, target_height))
        processed_images = []
        for i in range(blocks):
            box = (
                (i % (target_width // image_size)) * image_size,
                (i // (target_width // image_size)) * image_size,
                ((i % (target_width // image_size)) + 1) * image_size,
                ((i // (target_width // image_size)) + 1) * image_size
            )
            # split the image
            split_img = resized_img.crop(box)
            processed_images.append(split_img)
        assert len(processed_images) == blocks
        if use_thumbnail and len(processed_images) != 1:
            thumbnail_img = image.resize((image_size, image_size))
            processed_images.append(thumbnail_img)
        return processed_images
    
    def _load_image(self, image, input_size=448, max_num=12):
        """Load and preprocess image."""
        transform = self._build_transform(input_size=input_size)
        images = self._dynamic_preprocess(image, image_size=input_size, use_thumbnail=True, max_num=max_num)
        pixel_values = [transform(img) for img in images]
        pixel_values = torch.stack(pixel_values)
        return pixel_values
    
    def _generate_response(self, pixel_values: torch.Tensor, question: str, temperature: float = None, num_patches_list: Optional[List[int]] = None, add_image_tag: bool = True) -> tuple[str, int]:
        """Generate response using InternVL model.
        
        Returns:
            tuple: (response_text, output_token_count)
        """
        if temperature is None:
            temperature = self.temperature
        
        do_sample = temperature > 0
        
        generation_config = {
            "max_new_tokens": self.max_output_tokens,
            "do_sample": do_sample,
        }
        
        if do_sample:
            generation_config["temperature"] = temperature
        
        # Add <image> tag to question if not present and requested
        if add_image_tag and '<image>' not in question:
            question = '<image>\n' + question
        
        # Pass preprocessed pixel_values to model.chat
        if num_patches_list is not None:
            response = self.model.chat(
                self.tokenizer,
                pixel_values,
                question,
                generation_config,
                num_patches_list=num_patches_list,
                history=None,
                return_history=False
            )
        else:
            response = self.model.chat(
                self.tokenizer,
                pixel_values,
                question,
                generation_config
            )
        
        # Count output tokens
        output_tokens = len(self.tokenizer.encode(response, add_special_tokens=False))
        
        return response, output_tokens
    
    def answer_question(self, observation: Observation, question: str) -> str:
        """
        Answer a question about the current observation using InternVL.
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
            # Preprocess image
            pixel_values = self._load_image(observation.image, max_num=12).to(torch.bfloat16).cuda()
            
            # Set system message for this request
            self.set_system_message(system_prompt)
            
            # Generate answer with temperature=0 for VQA
            answer, _ = self._generate_response(pixel_values, user_prompt, temperature=0.0)
            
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
                return {"reasoning": "Random actions", "actions": [random.choice(self.available_actions) for _ in range(self.action_chunk)], "error": False}
            else:
                return {"reasoning": "Random action", "action": random.choice(self.available_actions), "error": False}
        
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
                # Multi-image: preprocess all images and concatenate
                pixel_values_list = []
                num_patches_list = []
                
                for obs in observations_to_include:
                    pv = self._load_image(obs.image, max_num=12).to(torch.bfloat16).cuda()
                    pixel_values_list.append(pv)
                    num_patches_list.append(pv.size(0))
                
                pixel_values = torch.cat(pixel_values_list, dim=0)
                
                # Set system message for this request
                self.set_system_message(system_prompt)
                
                # Build prompt with multi-image tags
                image_prefix = ''.join([f'Image-{i+1}: <image>\n' for i in range(len(observations_to_include))])
                prompt = f"{user_prompt}{image_prefix}"
                
                # Generate response with num_patches_list (don't add <image> tag, already added)
                response_text, output_tokens = self._generate_response(pixel_values, prompt, num_patches_list=num_patches_list, add_image_tag=False)
            else:
                # Single image: use current observation only
                current_image = observations_to_include[0].image
                pixel_values = self._load_image(current_image, max_num=12).to(torch.bfloat16).cuda()
                
                # Set system message for this request
                self.set_system_message(system_prompt)
                
                # Generate response (single image, <image> tag will be added automatically)
                response_text, output_tokens = self._generate_response(pixel_values, user_prompt)
            
            if VERBOSE:
                logger.debug(f"InternVL Response: {response_text}")
                logger.debug(f"Output tokens: {output_tokens}")
            
            if not response_text:
                return {"reasoning": "Empty response", "action": "move_forward", "error": True, "output_tokens": output_tokens}
            
            # Use appropriate parsing method based on action_chunk
            if self.action_chunk > 1:
                action_data = self._parse_action_chunk_response(response_text)
                action_data["output_tokens"] = output_tokens
            else:
                action_data = self._parse_response_to_action(response_text)
                action_data["output_tokens"] = output_tokens
            action_data["reasoning"] = response_text.strip()
            return action_data
            
        except Exception as e:
            logger.error(f"Error in agent decision: {e}")
            return {"reasoning": f"Error: {e}", "action": "stop", "error": True}
    
    def __del__(self):
        """Cleanup model resources."""
        if hasattr(self, 'model'):
            del self.model
            del self.tokenizer
            gc.collect()
            torch.cuda.empty_cache()
