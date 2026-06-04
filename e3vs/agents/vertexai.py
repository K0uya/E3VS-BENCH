from typing import List, Dict, Optional, Tuple
import os
import random
import logging
from e3vs.agents.base_agent import BaseAgent
from e3vs.environments import Observation
from google import genai
from google.genai import types
import traceback

logger = logging.getLogger(__name__)

mapping_thinking_level = {
    "minimal": types.ThinkingLevel.MINIMAL,
    "low": types.ThinkingLevel.LOW,
    "medium": types.ThinkingLevel.MEDIUM,
    "high": types.ThinkingLevel.HIGH,
}

class VertexAIAgent(BaseAgent):
    """Agent that uses Vertex AI models (Gemini) to make navigation decisions."""

    def __init__(
        self,
        config,
    ):
        super().__init__(config)
        # Resolve the GCP project: prefer the config value, but fall back to the
        # GOOGLE_CLOUD_PROJECT env var when it is unset or left as the placeholder.
        project_id = config.get("project_id")
        if not project_id or project_id == "YOUR_GCP_PROJECT_ID":
            project_id = os.environ.get("GOOGLE_CLOUD_PROJECT")
        if not project_id:
            raise ValueError(
                "No GCP project configured. Set `project_id` in the agent config "
                "or the GOOGLE_CLOUD_PROJECT environment variable."
            )
        self.vertexai_client = genai.Client(vertexai=True, project=project_id, location=config["location"])
        if self.thinking_level not in mapping_thinking_level:
            raise ValueError(f"Invalid thinking_level: {self.thinking_level}")
        self.thinking_level_type = mapping_thinking_level[self.thinking_level]
        if self.verbose:
            logger.info(f"Initialized VertexAIAgent with model: {self.model_name}" + f", thinking_level: {self.thinking_level_type}")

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
        if not self.vertexai_client:
            return "Error: Vertex AI client not available"
        
        system_prompt = self.vqa_prompt_builder.build_system_prompt()
        user_prompt = self.vqa_prompt_builder.build_user_prompt(observation, question)
        
        # User content includes text and image
        user_contents = [
            user_prompt,
            observation.image,
        ]
        
        try:
            if self.model_name.startswith("gemini-3"):
                response = self.vertexai_client.models.generate_content(
                    model=self.model_name,
                    contents=user_contents,
                    config=types.GenerateContentConfig(
                        system_instruction=system_prompt,
                        temperature=0.0,
                        thinking_config=types.ThinkingConfig(
                            thinking_level=self.thinking_level_type,
                        )
                    )
                )

            else:
                response = self.vertexai_client.models.generate_content(
                    model=self.model_name,
                    contents=user_contents,
                    config=types.GenerateContentConfig(
                        system_instruction=system_prompt,
                        temperature=0.0,
                        thinking_config=types.ThinkingConfig(
                            thinking_budget=self.thinking_budget,
                        )
                    )
                )
            
            if not response or not response.text:
                error_msg = "Empty response from VLM"
                logger.error(f"\nERROR in VertexAI agent.answer_question()!")
                logger.error(f"  Error Type: EmptyResponseError")
                logger.error(f"  Error Message: {error_msg}")
                logger.error(f"  Model: {self.model_name}")
                return f"Error: {error_msg}"
            # Track token usage
            if hasattr(response, 'usage_metadata') and response.usage_metadata:
                self.total_prompt_tokens += response.usage_metadata.prompt_token_count or 0
                self.total_output_tokens += response.usage_metadata.candidates_token_count or 0
                self.total_thinking_tokens += response.usage_metadata.thoughts_token_count or 0
            
            answer = response.text.strip()
            return answer
            
        except Exception as e:
            logger.error(f"\nERROR in VertexAI agent.answer_question()!")
            logger.error(f"  Error Type: {type(e).__name__}")
            logger.error(f"  Error Message: {str(e)}")
            logger.error(f"  Model: {self.model_name}")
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
        if not self.vertexai_client:
            return {"reasoning": "Vertex AI client not available", "action": "stop", "error": True}

        # Build text parts using common method
        system_prompt = self.navigation_prompt_builder.build_system_prompt(possible_actions=possible_actions)
        user_prompt = self.navigation_prompt_builder.build_user_prompt(
            obs=observation, question=question, history=history, step=step, target_pixel_coords=target_pixel_coords
        )
        
        # Get observation images using common method
        observations_to_include, image_descriptions = self._get_observation_images(observation, observation_history)
        
        # Build user content with text and images
        user_contents = [user_prompt]
        
        # Add image descriptions and images
        for i, (obs, desc) in enumerate(zip(observations_to_include, image_descriptions)):
            if len(image_descriptions) > 1:
                user_contents.append(desc)
            user_contents.append(obs.image)
        
        if self.verbose:
            logger.debug("---- VLM Prompt ----")
            logger.debug(f"System: {system_prompt}")
            logger.debug(f"User: {user_prompt}")
            logger.debug("--------------------")

        try:
            try:
                if self.model_name.startswith("gemini-3"):
                    response = self.vertexai_client.models.generate_content(
                        model=self.model_name,
                        contents=user_contents,
                        config=types.GenerateContentConfig(
                            system_instruction=system_prompt,
                            max_output_tokens=self.max_output_tokens,
                            temperature=self.temperature,
                            thinking_config=types.ThinkingConfig(
                                thinking_level=self.thinking_level_type,
                            )
                        )
                    )
                else:
                    response = self.vertexai_client.models.generate_content(
                        model=self.model_name,
                        contents=user_contents,
                        config=types.GenerateContentConfig(
                            system_instruction=system_prompt,
                            max_output_tokens=self.max_output_tokens,
                            temperature=self.temperature,
                            thinking_config=types.ThinkingConfig(
                                thinking_budget=self.thinking_budget,
                                include_thoughts=True if self.thinking_budget > 0 else False,
                            )
                        )
                    )
            except Exception as e:
                logger.error(f"\nERROR in VertexAI initial generation!")
                logger.error(f"  Error Type: {type(e).__name__}")
                logger.error(f"  Error Message: {str(e)}")
                logger.error(f"  Model: {self.model_name}")
                traceback.print_exc()
                logger.warning(f"Retrying without thinking...")
                if self.model_name.startswith("gemini-3"):
                    response = self.vertexai_client.models.generate_content(
                        model=self.model_name,
                        contents=user_contents,
                        config=types.GenerateContentConfig(
                            system_instruction=system_prompt,
                            max_output_tokens=self.max_output_tokens,
                            temperature=self.temperature,
                            thinking_config=types.ThinkingConfig(
                                thinking_level=self.thinking_level_type,
                            )
                        )
                    )
                else:
                    response = self.vertexai_client.models.generate_content(
                        model=self.model_name,
                        contents=user_contents,
                        config=types.GenerateContentConfig(
                            system_instruction=system_prompt,
                            max_output_tokens=self.max_output_tokens,
                            temperature=self.temperature,
                            thinking_config=types.ThinkingConfig(
                                thinking_budget=self.thinking_budget,
                                include_thoughts=True if self.thinking_budget > 0 else False,
                            )
                        )
                    )

            if not response or not response.text:
                error_msg = "Empty response from VLM"
                logger.error(f"\nERROR in VertexAI agent.decide_action()!")
                logger.error(f"  Error Type: EmptyResponseError")
                logger.error(f"  Error Message: {error_msg}")
                logger.error(f"  Model: {self.model_name}")
                return {"reasoning": f"Error: {error_msg}", "action": "stop", "error": True}
            
            # Extract response text
            response_text = response.text.strip()
            
            # Extract output token count
            output_tokens = 0
            if response.usage_metadata and hasattr(response.usage_metadata, 'candidates_token_count'):
                output_tokens = response.usage_metadata.candidates_token_count
            
            # Track token usage
            if hasattr(response, 'usage_metadata') and response.usage_metadata:
                self.total_prompt_tokens += response.usage_metadata.prompt_token_count or 0
                self.total_output_tokens += response.usage_metadata.candidates_token_count or 0
                self.total_thinking_tokens += response.usage_metadata.thoughts_token_count or 0
            
            # Extract thoughts if thinking was used
            thoughts_text = ""
            if self.thinking_budget > 0 and response.candidates:
                try:
                    for part in response.candidates[0].content.parts:
                        if part and part.thought:
                            thoughts_text = part.text
                            break
                except Exception as e:
                    logger.warning(f"Could not extract thoughts: {e}")
            
            # Combine thoughts and response for full reasoning
            if thoughts_text:
                full_response = f"=== THOUGHTS ===\n{thoughts_text}\n\n=== RESPONSE ===\n{response_text}"
            else:
                full_response = response_text

            if self.config["verbose"]:
                logger.debug("---- VLM Response ----")
                logger.debug(full_response)
                logger.debug(f"Output tokens: {output_tokens}")

            if not response_text:
                error_msg = "Empty response after cleaning"
                logger.error(f"\nERROR in VertexAI agent.decide_action()!")
                logger.error(f"  Error Type: EmptyResponseError")
                logger.error(f"  Error Message: {error_msg}")
                logger.error(f"  Model: {self.model_name}")
                return {"reasoning": f"Error: {error_msg}", "action": "stop", "error": True, "output_tokens": output_tokens}

            # Use appropriate parsing method based on action_chunk
            # Parse actions from the response text, but use full_response (including thoughts) as reasoning
            if self.action_chunk > 1:
                action_data = self._parse_action_chunk_response(response_text)
                # Replace reasoning with full response including thoughts
                action_data["reasoning"] = full_response
                action_data["output_tokens"] = output_tokens
            else:
                action_data = self._parse_response_to_action(response_text)
                # Replace reasoning with full response including thoughts
                action_data["reasoning"] = full_response
                action_data["output_tokens"] = output_tokens
            action_data["reasoning"] = response_text  # Optionally include full response as reasoning for better interpretability
            return action_data

        except Exception as e:
            logger.error(f"\nERROR in VertexAI agent.decide_action()!")
            logger.error(f"  Error Type: {type(e).__name__}")
            logger.error(f"  Error Message: {str(e)}")
            logger.error(f"  Model: {self.model_name}")
            traceback.print_exc()
            return {"reasoning": f"Error: {e}", "action": "stop", "error": True}
