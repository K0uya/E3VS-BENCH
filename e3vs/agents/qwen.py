import logging

from typing import List, Dict, Optional, Tuple
import random
import torch
from e3vs.agents.base_agent import BaseAgent, AgentInferenceError
from e3vs.environments import Observation
from transformers import Qwen3VLMoeForConditionalGeneration
try:
    from transformers import AutoModelForVision2Seq
except:
    pass
try:
    pass
except:
    pass
import traceback

logger = logging.getLogger(__name__)

VERBOSE = False


def _inference_error(stage: str, attn_impl: str, err: Exception) -> "AgentInferenceError":
    """Wrap a model-inference exception in a loud, actionable AgentInferenceError.

    In particular, the pinned flash-attn (2.5.8) raises
    "FlashAttention only supports Ampere GPUs or newer" on GPUs it was not built
    for (e.g. NVIDIA Blackwell / sm_120). Without this, the caller used to swallow
    the error into action="stop", silently producing a score with zero navigation.
    """
    msg = (
        f"Qwen {stage} failed to run inference (attn_implementation={attn_impl!r}): "
        f"{type(err).__name__}: {err}"
    )
    low = str(err).lower()
    if attn_impl == "flash_attention_2" or any(
        s in low for s in ("flashattention", "flash_attn", "flash attention", "ampere")
    ):
        msg += (
            "\n  -> The installed flash-attn (pinned 2.5.8) does not support this GPU "
            "(e.g. NVIDIA Blackwell / sm_120). Set `attn_implementation: \"sdpa\"` in the "
            "SearchModel (and VQAModel) section of your config to use PyTorch SDPA "
            "(exact attention, supported on all modern GPUs)."
        )
    return AgentInferenceError(msg)

class QwenVLAgent(BaseAgent):
    """Agent that uses Qwen VL 2.5 or 3 to make navigation decisions."""

    def __init__(
        self,
        config: Dict,
    ):
        super().__init__(config)

        self.model_name = config["model"]
        self.temperature = config["temperature"]
        self.max_output_tokens = config["max_output_tokens"]
        self.thinking_budget = config["thinking_budget"]
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.use_vllm = config["use_vllm"]
        self.tensor_parallel_size = config["tensor_parallel_size"]
        self.gpu_memory_utilization = config["gpu_memory_utilization"]
        # Attention backend. Default preserves prior behaviour (flash_attention_2);
        # set to "sdpa"/"eager" for GPUs unsupported by the installed flash-attn
        # (e.g. flash-attn 2.5.8 rejects Blackwell/sm_120).
        self.attn_implementation = config.get("attn_implementation", "flash_attention_2")
        self.verbose = config.get("verbose", VERBOSE)
        # Detect Qwen version from model name
        self.is_qwen35 = "Qwen3.5" in self.model_name or "Qwen3_5" in self.model_name
        self.is_qwen25 = "Qwen2.5" in self.model_name or "Qwen2-VL" in self.model_name
        
        # Detect if this is a thinking model (e.g., Qwen3-VL-8B-Thinking)
        self.is_thinking_model = "thinking" in self.model_name.lower() or "think" in self.model_name.lower()

        if self.is_qwen35:
            # Qwen 3.5-VL uses different imports
            logger.info(f"Loading Qwen 3.5-VL model: {self.model_name}")
            try:
                from transformers import Qwen3_5ForConditionalGeneration, AutoProcessor
                from qwen_vl_utils import process_vision_info
                
                self.processor = AutoProcessor.from_pretrained(self.model_name)
                self.model = Qwen3_5ForConditionalGeneration.from_pretrained(
                    self.model_name,
                    torch_dtype=torch.bfloat16,
                    attn_implementation=self.attn_implementation,
                    device_map="auto",
                ).eval()
                self.process_vision_info = process_vision_info
                self.llm = None

                logger.info(f"Qwen 3.5-VL Agent initialized successfully")

            except ImportError as e:
                raise RuntimeError(f"Failed to import Qwen 3.5-VL dependencies: {e}. "
                                 "Please install: pip install transformers qwen-vl-utils")
        elif self.is_qwen25:
            # Qwen 2.5-VL uses different imports
            logger.info(f"Loading Qwen 2.5-VL model: {self.model_name}")
            try:
                from transformers import Qwen2_5_VLForConditionalGeneration, AutoProcessor
                from qwen_vl_utils import process_vision_info
                
                self.processor = AutoProcessor.from_pretrained(self.model_name)
                self.model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
                    self.model_name,
                    torch_dtype=torch.bfloat16,
                    attn_implementation=self.attn_implementation,
                    device_map="auto",
                ).eval()
                self.process_vision_info = process_vision_info
                self.llm = None

                logger.info(f"Qwen 2.5-VL Agent initialized successfully")

            except ImportError as e:
                raise RuntimeError(f"Failed to import Qwen 2.5-VL dependencies: {e}. "
                                 "Please install: pip install transformers qwen-vl-utils")
        else:
            # Qwen 3-VL (original implementation)
            logger.info(f"Loading Qwen 3-VL model: {self.model_name}")
            from transformers import AutoProcessor

            self.processor = AutoProcessor.from_pretrained(self.model_name)

            # Select appropriate model class based on model name
            if "30B-A3B" in self.model_name or "MoE" in self.model_name:
                logger.info(f"Using Qwen3VLMoeForConditionalGeneration for {self.model_name}")
                self.model = Qwen3VLMoeForConditionalGeneration.from_pretrained(
                    self.model_name,
                    torch_dtype=torch.bfloat16,
                    attn_implementation=self.attn_implementation,
                    device_map="auto",
                ).eval()
            else:
                logger.info(f"Using Qwen3VLForConditionalGeneration for {self.model_name}")
                self.model = AutoModelForVision2Seq.from_pretrained(
                    self.model_name,
                    trust_remote_code=True,
                    torch_dtype=torch.bfloat16,
                    attn_implementation=self.attn_implementation,
                ).to(self.device).eval()

            self.llm = None
            logger.info(f"Qwen 3-VL Agent initialized successfully")

    def _uses_think_tags(self) -> bool:
        """
        Override to indicate that thinking models use <think></think> tags.
        
        Returns:
            True if this is a thinking model (uses <think></think> tags), False otherwise
        """
        return self.is_thinking_model

    def answer_question(self, observation: Observation, question: str) -> str:
        """
        Answer a question about the current observation using Qwen VL.
        This is called after the agent stops.
        
        Args:
            observation: Current observation from environment
            question: Question to answer
            
        Returns:
            Generated answer text
        """
        # VQA instruction - answer only based on current view
        system_prompt = self.vqa_prompt_builder.build_system_prompt()
        user_prompt = self.vqa_prompt_builder.build_user_prompt(question)
        
        try:
            messages = [
                {
                    "role": "system",
                    "content":[
                        {"type": "text", "text": system_prompt}
                    ]
                },
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": user_prompt},
                        {"type": "image", "image": observation.image},
                    ],
                }
            ]

            if self.is_qwen35:
                # Qwen 3.5-VL processing
                text = self.processor.apply_chat_template(
                    messages, tokenize=False, add_generation_prompt=True
                )
                image_inputs, video_inputs = self.process_vision_info(messages)
                inputs = self.processor(
                    text=[text],
                    images=image_inputs,
                    videos=video_inputs,
                    padding=True,
                    return_tensors="pt",
                )
                inputs = inputs.to(self.model.device)

                # Generate with temperature=0 for VQA
                generated_ids = self.model.generate(
                    **inputs,
                    max_new_tokens=self.max_output_tokens,
                    do_sample=False
                )
                generated_ids_trimmed = [
                    out_ids[len(in_ids):] for in_ids, out_ids in zip(inputs.input_ids, generated_ids)
                ]
                output_text = self.processor.batch_decode(
                    generated_ids_trimmed,
                    skip_special_tokens=True,
                    clean_up_tokenization_spaces=False
                )
            elif self.is_qwen25:
                # Qwen 2.5-VL processing
                text = self.processor.apply_chat_template(
                    messages, tokenize=False, add_generation_prompt=True
                )
                image_inputs, video_inputs = self.process_vision_info(messages)
                inputs = self.processor(
                    text=[text],
                    images=image_inputs,
                    videos=video_inputs,
                    padding=True,
                    return_tensors="pt",
                )
                inputs = inputs.to(self.model.device)

                # Generate with temperature=0 for VQA
                generated_ids = self.model.generate(
                    **inputs,
                    max_new_tokens=self.max_output_tokens,
                    do_sample=False
                )
                generated_ids_trimmed = [
                    out_ids[len(in_ids):] for in_ids, out_ids in zip(inputs.input_ids, generated_ids)
                ]
                output_text = self.processor.batch_decode(
                    generated_ids_trimmed, 
                    skip_special_tokens=True, 
                    clean_up_tokenization_spaces=False
                )
            else:
                # Qwen 3-VL processing (original)
                inputs = self.processor.apply_chat_template(
                    messages,
                    tokenize=True,
                    add_generation_prompt=True,
                    return_dict=True,
                    return_tensors="pt"
                )
                inputs = inputs.to(self.model.device)
                
                # Generate with temperature=0 for VQA
                generated_ids = self.model.generate(
                    **inputs, 
                    max_new_tokens=self.max_output_tokens,
                    do_sample=False
                )
                generated_ids_trimmed = [
                    out_ids[len(in_ids):] for in_ids, out_ids in zip(inputs.input_ids, generated_ids)
                ]
                output_text = self.processor.batch_decode(
                    generated_ids_trimmed, 
                    skip_special_tokens=True, 
                    clean_up_tokenization_spaces=False
                )
            
            answer = output_text[0].strip()
            return answer
            
        except Exception as e:
            logger.error(f"\nERROR in Qwen agent.answer_question()!")
            logger.error(f"  Error Type: {type(e).__name__}")
            logger.error(f"  Error Message: {str(e)}")
            logger.error(f"  Model: {self.model_name}")
            traceback.print_exc()
            # Do NOT silently return an "Error: ..." string as the answer: surface
            # the failure loudly so a broken model never yields a misleading score.
            raise _inference_error("answer_question", self.attn_implementation, e) from e
        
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
            possible_actions: List of possible actions for this step
            step: Current step number (0-indexed, where 0 is the initial state)
            target_pixel_coords: Pixel coordinates (x, y) of target object in current view
        """
        try:
            if self.random_action:
                if self.action_chunk > 1:
                    return {"reasoning": "Random actions", "actions": [random.choice(possible_actions) for _ in range(self.action_chunk)], "error": False}
                else:
                    return {"reasoning": "Random action", "action": random.choice(possible_actions), "error": False}
            
            # Build text parts using common method
            system_prompt = self.navigation_prompt_builder.build_system_prompt(possible_actions=possible_actions)
            user_prompt = self.navigation_prompt_builder.build_user_prompt(
                obs=observation, question=question, history=history, step=step, target_pixel_coords=target_pixel_coords
            )
            # Get observation images using common method
            observations_to_include, image_descriptions = self._get_observation_images(observation, observation_history)
            
            # Build messages for Qwen VL
            content_parts = [{"type": "text", "text": user_prompt}]
            
            # Add all images
            imgs = []
            for i, (obs, desc) in enumerate(zip(observations_to_include, image_descriptions)):
                if len(image_descriptions) > 1:
                    content_parts.append({"type": "text", "text": desc})
                content_parts.append({"type": "image", "image": obs.image})
                imgs.append(obs.image)

            messages = [
                {
                    "role": "system",
                    "content": [
                        {"type": "text", "text": system_prompt}
                    ]
                },
                {
                    "role": "user",
                    "content": content_parts,
                }
            ]
            if self.verbose:
                logger.debug(f"system_prompt: {system_prompt}")
                logger.debug(f"user_prompt: {user_prompt}")

            if self.is_qwen35:
                # Qwen 3.5-VL processing
                text = self.processor.apply_chat_template(
                    messages, tokenize=False, add_generation_prompt=True
                )
                image_inputs, video_inputs = self.process_vision_info(messages)

                # Debug: Check if images are empty
                if not image_inputs and not video_inputs:
                    logger.warning("WARNING: No image or video inputs found!")
                    logger.warning(f"Number of observations: {len(observations_to_include)}")
                    logger.warning(f"Messages structure: {messages}")
                    error_result = {"reasoning": "Error: No image inputs", "action": "move_forward", "error": True}
                    return error_result

                inputs = self.processor(
                    text=[text],
                    images=image_inputs,
                    videos=video_inputs,
                    padding=True,
                    return_tensors="pt",
                )
                inputs = inputs.to(self.model.device)

                # Generate
                do_sample = self.temperature > 0
                generate_kwargs = {
                    "max_new_tokens": self.thinking_budget + self.max_output_tokens,
                    "do_sample": do_sample,
                }
                if do_sample:
                    generate_kwargs["temperature"] = self.temperature

                generated_ids = self.model.generate(**inputs, **generate_kwargs)
                generated_ids_trimmed = [
                    out_ids[len(in_ids):] for in_ids, out_ids in zip(inputs.input_ids, generated_ids)
                ]
                output_text = self.processor.batch_decode(
                    generated_ids_trimmed,
                    skip_special_tokens=False,
                    clean_up_tokenization_spaces=False
                )
            elif self.is_qwen25:
                # Qwen 2.5-VL processing
                text = self.processor.apply_chat_template(
                    messages, tokenize=False, add_generation_prompt=True
                )
                image_inputs, video_inputs = self.process_vision_info(messages)
                
                # Debug: Check if images are empty
                if not image_inputs and not video_inputs:
                    logger.warning("WARNING: No image or video inputs found!")
                    logger.warning(f"Number of observations: {len(observations_to_include)}")
                    logger.warning(f"Messages structure: {messages}")
                    error_result = {"reasoning": "Error: No image inputs", "action": "move_forward", "error": True}
                    return error_result

                inputs = self.processor(
                    text=[text],
                    images=image_inputs,
                    videos=video_inputs,
                    padding=True,
                    return_tensors="pt",
                )
                inputs = inputs.to(self.model.device)

                # Generate
                do_sample = self.temperature > 0
                generate_kwargs = {
                    "max_new_tokens": self.thinking_budget + self.max_output_tokens,
                    "do_sample": do_sample,
                }
                if do_sample:
                    generate_kwargs["temperature"] = self.temperature

                generated_ids = self.model.generate(**inputs, **generate_kwargs)
                generated_ids_trimmed = [
                    out_ids[len(in_ids):] for in_ids, out_ids in zip(inputs.input_ids, generated_ids)
                ]
                output_text = self.processor.batch_decode(
                    generated_ids_trimmed,
                    # skip_special_tokens=True,
                    skip_special_tokens=False,
                    clean_up_tokenization_spaces=False
                )
            else:
                text = self.processor.apply_chat_template(
                    messages,
                    tokenize=False,
                    add_generation_prompt=True
                )
                
                # Process inputs with images
                inputs = self.processor(text=[text], images=imgs, padding=True, return_tensors="pt")
                inputs = {k: v.to(self.model.device) for k, v in inputs.items()}
                # Debug: Check input_ids size
                if 'input_ids' in inputs and inputs['input_ids'].numel() == 0:
                    logger.error("ERROR: input_ids is empty!")
                    logger.error(f"Number of observations: {len(observations_to_include)}")
                    logger.error(f"Messages: {messages}")
                    error_result = {"reasoning": "Error: Empty input_ids", "action": "move_forward", "error": True}
                    return error_result
                # Generate
                do_sample = self.temperature > 0
                generate_kwargs = {
                    "max_new_tokens": self.max_output_tokens,
                    "do_sample": do_sample,
                }
                if do_sample:
                    generate_kwargs["temperature"] = self.temperature
                
                generated_ids = self.model.generate(**inputs, **generate_kwargs)
                generated_ids_trimmed = [
                    out_ids[len(in_ids):] for in_ids, out_ids in zip(inputs["input_ids"], generated_ids)
                ]
                output_text = self.processor.batch_decode(
                    generated_ids_trimmed,
                    # skip_special_tokens=True,
                    skip_special_tokens=False,
                    clean_up_tokenization_spaces=False
                )

            response_text = output_text[0].strip()
            if self.verbose:
                logger.debug(f"Response: {response_text}")

            # Count output tokens (number of tokens in generated text)
            output_tokens = len(generated_ids_trimmed[0]) if generated_ids_trimmed else 0

            if VERBOSE:
                logger.debug(f"Output tokens: {output_tokens}")

            if not response_text:
                error_msg = "Empty response after generation"
                logger.error(f"\nERROR in Qwen agent.decide_action()!")
                logger.error(f"  Error Type: EmptyResponseError")
                logger.error(f"  Error Message: {error_msg}")
                logger.error(f"  Model: {self.model_name}")
                error_result = {"reasoning": f"Error: {error_msg}", "action": "stop", "error": True, "output_tokens": output_tokens}
                return error_result
            
            # Use appropriate parsing method based on action_chunk
            if self.action_chunk > 1:
                action_data = self._parse_action_chunk_response(response_text)
                action_data["output_tokens"] = output_tokens
            else:
                action_data = self._parse_response_to_action(response_text)
                action_data["output_tokens"] = output_tokens
            action_data["reasoning"] = response_text  # Optionally include full response as reasoning for better interpretability

            return action_data
        
        except AgentInferenceError:
            raise
        except Exception as e:
            logger.error(f"\nERROR in Qwen agent.decide_action()!")
            logger.error(f"  Error Type: {type(e).__name__}")
            logger.error(f"  Error Message: {str(e)}")
            logger.error(f"  Model: {self.model_name}")
            traceback.print_exc()
            # Previously this silently returned action="stop", so any inference
            # failure (e.g. flash-attn on an unsupported GPU) looked like the agent
            # choosing to stop and still produced a score. Surface it loudly instead.
            raise _inference_error("decide_action", self.attn_implementation, e) from e
    
