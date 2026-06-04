from .base_agent import BaseAgent
from e3vs.environments import Observation
from openai import OpenAI
import os
import random
from typing import List, Dict, Optional, Tuple
import io
from PIL import Image
import base64
import traceback
import logging

logger = logging.getLogger(__name__)

def convert_pil_image2_base64(image: Image.Image) -> str:
    """Convert PIL Image to base64-encoded PNG string."""
    buffer = io.BytesIO()
    image.save(buffer, format="JPEG")
    img_bytes = buffer.getvalue()

    # --- 4. Base64-encode into a Data URL ---
    base64_image = base64.b64encode(img_bytes).decode("utf-8")
    image_url = f"data:image/jpeg;base64,{base64_image}"
    return image_url

class OpenAIGPTAgent(BaseAgent):
    """Agent that uses OpenAI models (gpt) to make navigation decisions."""

    def __init__(
        self,
        config
    ):
        super().__init__(config)
        api_key = os.environ.get("OPENAI_API_KEY")
        if not api_key:
            raise ValueError(
                "OpenAI API key not found. Please set OPENAI_API_KEY environment variable "
                "or pass it via --api_key argument."
            )
        
        self.client = OpenAI(api_key=api_key)
        self.temperature = self.config["temperature"]
        self.max_output_tokens = self.config["max_output_tokens"]
        self.thinking_budget = self.config["thinking_budget"]
        self.reasoning_effort = self.config.get("reasoning_effort", "medium")
    
    def answer_question(self, observation: Observation, question: str) -> str:
        """
        Answer a question about the current observation using Vertex AI models.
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
        
        if self.config["verbose"]:
            logger.info("---- VLM VQA Prompt ----")
            logger.info(f"System: {system_prompt}")
            logger.info(f"User: {user_prompt}")

        content_items = [
            {"type": "input_text", "text": user_prompt},
            {
                "type": "input_image",
                "image_url": f"{convert_pil_image2_base64(image=observation.image)}",
            }
        ]
        try:
            if "5" in self.config["model"]:
                response = self.client.responses.create(
                    model=self.config["model"],
                    reasoning={"effort": self.reasoning_effort},
                    input=[
                        {
                            "role": "system",
                            "content": [
                                {"type": "input_text", "text": system_prompt}
                            ]
                        },
                        {
                            "role": "user",
                            "content": content_items
                        }
                    ]
                )
            else:
                response = self.client.responses.create(
                    model=self.config["model"],
                    reasoning={"effort": self.reasoning_effort},
                    input=[
                        {
                            "role": "system",
                            "content": [
                                {"type": "input_text", "text": system_prompt}
                            ]
                        },
                        {
                            "role": "user",
                            "content": content_items
                        }
                    ],
                    temperature=0.0,  # deterministic
                    top_p=1.0,        # set explicitly just to be safe
                )
            
            if not response or not response.text:
                error_msg = "Empty response from VLM"
                logger.error(f"\nERROR in OpenAI agent.answer_question()!")
                logger.error(f"  Error Type: EmptyResponseError")
                logger.error(f"  Error Message: {error_msg}")
                logger.error(f"  Model: {self.config['model']}")
                return f"Error: {error_msg}"

            # Track token usage
            self.total_prompt_tokens += response.usage.input_tokens
            self.total_output_tokens += response.usage.output_tokens
            self.total_thinking_tokens += response.usage.output_tokens_details.reasoning_tokens

            # Parse JSON response
            answer = response.output_text.strip()
            if self.config["verbose"]:
                logger.info("---- VQA Answer ----")
                logger.info(answer)
            return answer

        except:
            try:
                if "5" in self.config["model"]:
                    response = self.client.responses.create(
                        model=self.config["model"],
                        reasoning={"effort": self.reasoning_effort},
                        input=[
                            {
                                "role": "system",
                                "content": [
                                    {"type": "input_text", "text": system_prompt}
                                ]
                            },
                            {
                                "role": "user",
                                "content": content_items
                            }
                        ]
                    )
                else:
                    response = self.client.responses.create(
                        model=self.config["model"],
                        reasoning={"effort": self.reasoning_effort},
                        input=[
                            {
                                "role": "system",
                                "content": [
                                    {"type": "input_text", "text": system_prompt}
                                ]
                            },
                            {
                                "role": "user",
                                "content": content_items
                            }
                        ],
                        temperature=0.0,  # deterministic
                        top_p=1.0,        # set explicitly just to be safe
                    )
                
                if not response or not response.text:
                    error_msg = "Empty response from VLM"
                    logger.error(f"\nERROR in OpenAI agent.answer_question()!")
                    logger.error(f"  Error Type: EmptyResponseError")
                    logger.error(f"  Error Message: {error_msg}")
                    logger.error(f"  Model: {self.config['model']}")
                    return f"Error: {error_msg}"

                # Track token usage
                self.total_prompt_tokens += response.usage.input_tokens
                self.total_output_tokens += response.usage.output_tokens
                self.total_thinking_tokens += response.usage.output_tokens_details.reasoning_tokens

                # Parse JSON response
                answer = response.output_text.strip()
                if self.config["verbose"]:
                    logger.info("---- VQA Answer ----")
                    logger.info(answer)
                return answer
            except Exception as e:
                logger.error(f"\nERROR in OpenAI agent.answer_question()!")
                logger.error(f"  Error Type: {type(e).__name__}")
                logger.error(f"  Error Message: {str(e)}")
                logger.error(f"  Model: {self.config['model']}")
                traceback.print_exc()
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
            possible_actions: List of possible actions for this step
            step: Current step number (0-indexed, where 0 is the initial state)
            target_pixel_coords: Pixel coordinates (x, y) of target object in current view
        """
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
        if self.config["verbose"]:
            logger.info("---- VLM Prompt ----")
            logger.info(f"System: {system_prompt}")
            logger.info(f"User: {user_prompt}")

        # Get observation images using common method
        observations_to_include, image_descriptions = self._get_observation_images(observation, observation_history)
        
        # Build messages for gpt
        content_parts = [{"type": "input_text", "text": user_prompt}]
        # Add all images
        for i, (obs, desc) in enumerate(zip(observations_to_include, image_descriptions)):
            if obs.image is None:
                logger.warning(f"WARNING: Observation {i} has None image!")
            else:
                if len(image_descriptions) > 1:
                    content_parts.append({"type": "input_text", "text": desc})
                content_parts.append({"type": "input_image", "image_url": convert_pil_image2_base64(image=obs.image)})

        try:
            try:
                if "5" in self.config["model"]:
                    if self.config["verbose"]:
                        logger.info("Using OpenAI model 5.x for response generation. Reasoning effort: %s", self.reasoning_effort)
                    response = self.client.responses.create(
                        model=self.config["model"],
                        reasoning={"effort": self.reasoning_effort},
                        input=[
                            {
                                "role": "system",
                                "content": [
                                    {"type": "input_text", "text": system_prompt}
                                ]
                            },
                            {
                                "role": "user",
                                "content": content_parts
                            }
                        ]
                    )
                else:
                    response = self.client.responses.create(
                        model=self.config["model"],
                        reasoning={"effort": self.reasoning_effort},
                        input=[
                            {
                                "role": "system",
                                "content": [
                                    {"type": "input_text", "text": system_prompt}
                                ]
                            },
                            {
                                "role": "user",
                                "content": content_parts
                            }
                        ],
                        temperature=0.0,  # deterministic
                        top_p=1.0,        # set explicitly just to be safe
                    )
                
                if not response or not response.text:
                    error_msg = "Empty response from VLM"
                    logger.error(f"\nERROR in OpenAI agent.decide_action()!")
                    logger.error(f"  Error Type: EmptyResponseError")
                    logger.error(f"  Error Message: {error_msg}")
                    logger.error(f"  Model: {self.config['model']}")
                    return {"reasoning": f"Error: {error_msg}", "action": "stop", "error": True}

            except Exception as e:
                logger.error(f"\nERROR in OpenAI initial generation!")
                logger.error(f"  Error Type: {type(e).__name__}")
                logger.error(f"  Error Message: {str(e)}")
                logger.error(f"  Model: {self.config['model']}")
                traceback.print_exc()
                logger.info(f"Retrying...")
                if "5" in self.config["model"]:
                    response = self.client.responses.create(
                        model=self.config["model"],
                        reasoning={"effort": self.reasoning_effort},
                        input=[
                            {
                                "role": "system",
                                "content": [
                                    {"type": "input_text", "text": system_prompt}
                                ]
                            },
                            {
                                "role": "user",
                                "content": content_parts
                            }
                        ]
                    )
                else:
                    response = self.client.responses.create(
                        model=self.config["model"],
                        reasoning={"effort": self.reasoning_effort},
                        input=[
                            {
                                "role": "system",
                                "content": [
                                    {"type": "input_text", "text": system_prompt}
                                ]
                            },
                            {
                                "role": "user",
                                "content": content_parts
                            }
                        ],
                        temperature=0.0,  # deterministic
                        top_p=1.0,        # set explicitly just to be safe
                    )
                
                if not response or not response.text:
                    error_msg = "Empty response from VLM after retry"
                    logger.error(f"\nERROR in OpenAI agent.decide_action()!")
                    logger.error(f"  Error Type: EmptyResponseError")
                    logger.error(f"  Error Message: {error_msg}")
                    logger.error(f"  Model: {self.config['model']}")
                    return {"reasoning": f"Error: {error_msg}", "action": "stop", "error": True}


            if not response or not response.text:
                error_msg = "Empty response from VLM"
                logger.error(f"\nERROR in OpenAI agent.decide_action()!")
                logger.error(f"  Error Type: EmptyResponseError")
                logger.error(f"  Error Message: {error_msg}")
                logger.error(f"  Model: {self.config['model']}")
                return {"reasoning": f"Error: {error_msg}", "action": "stop", "error": True}
            # Extract response text
            response_text = response.output_text.strip()

            # Track token usage
            self.total_prompt_tokens += response.usage.input_tokens
            self.total_output_tokens += response.usage.output_tokens
            self.total_thinking_tokens += response.usage.output_tokens_details.reasoning_tokens

            # Extract thoughts if thinking was used
            thoughts_text = ""

            # Combine thoughts and response for full reasoning
            if thoughts_text:
                full_response = f"=== THOUGHTS ===\n{thoughts_text}\n\n=== RESPONSE ===\n{response_text}"
            else:
                full_response = response_text

            if self.config["verbose"]:
                logger.info("---- VLM Response ----")
                logger.info(full_response)

            if not response_text:
                error_msg = "Empty response after cleaning"
                logger.error(f"\nERROR in OpenAI agent.decide_action()!")
                logger.error(f"  Error Type: EmptyResponseError")
                logger.error(f"  Error Message: {error_msg}")
                logger.error(f"  Model: {self.config['model']}")
                return {"reasoning": f"Error: {error_msg}", "action": "stop", "error": True, "output_tokens": 0}

            # Use appropriate parsing method based on action_chunk
            # Parse actions from the response text, but use full_response (including thoughts) as reasoning
            if self.action_chunk > 1:
                action_data = self._parse_action_chunk_response(response_text)
                # Replace reasoning with full response including thoughts
                action_data["reasoning"] = full_response
                action_data["output_tokens"] = response.usage.output_tokens
            else:
                action_data = self._parse_response_to_action(response_text)
                # Replace reasoning with full response including thoughts
                action_data["reasoning"] = full_response
                action_data["output_tokens"] = response.usage.output_tokens
            return action_data

        except Exception as e:
            logger.error(f"\nERROR in OpenAI agent.decide_action()!")
            logger.error(f"  Error Type: {type(e).__name__}")
            logger.error(f"  Error Message: {str(e)}")
            logger.error(f"  Model: {self.config['model']}")
            traceback.print_exc()
            return {"reasoning": f"Error: {e}", "action": "stop", "error": True}
