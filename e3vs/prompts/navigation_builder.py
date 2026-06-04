import jinja2
from . import templates # the static parts of the prompt (see below)
from typing import Dict, List, Optional, Tuple

from e3vs.environments import Observation
from .thinking_steps_definition import ALL_STEPS_DETAILS 


# Initialize the template engine
# (in practice this is done in the Builder's __init__)
env = jinja2.Environment(
    loader=jinja2.FileSystemLoader('e3vs/prompts/templates/'),
    trim_blocks=True, # automatically remove the newline after a tag
    lstrip_blocks=True # automatically remove whitespace before a tag
)

class NavigationPromptBuilder:
    
    def __init__(self, agent_config):
        self.agent_config = agent_config
        self.system_template = env.get_template('navigation_system.j2')
        
        # Delegate the complex logic to smaller "component builders"
        self.obs_builder = _ObservationDescriptionBuilder(self.agent_config)
        # self.move_builder = _MovementDescriptionBuilder(self.agent_config)
        self.action_builder = _ActionInstructionBuilder(self.agent_config, env)
        self.input_observation_builder = _InputObservationBuilder(self.agent_config)

    def build_system_prompt(self, possible_actions: Optional[List[str]] = None) -> str:
        """
        Assemble the main system prompt.
        
        Args:
            possible_actions: List of possible actions for this step (if action_setting != "default")
        """
        # 1. Each component builder runs its logic based on config and
        #    produces the corresponding text "component"
        obs_desc = self.obs_builder.build()
        action_inst = self.action_builder.build(possible_actions)
        
        # 2. Insert the components into the Jinja2 template and render the final prompt
        return self.system_template.render(
            observation_description=obs_desc,
            action_instruction=action_inst,
            mention_step0_target_centered=self.agent_config["mention_step0_target_centered"]
        )
    
    def build_user_prompt(self, obs, question, history, step: int = None, target_pixel_coords: Optional[Tuple[int, int]] = None) -> str:
        """
        Build the user prompt.
        Also includes the past action history.
        """
        input_obs_desc = self.input_observation_builder.build(question, obs, history, step, target_pixel_coords)
        return input_obs_desc


# --- Component builder implementations ---

class _MovementDescriptionBuilder:
    def __init__(self, config):
        self.config = config
        # (the Jinja2 template could also be loaded here)

    def build(self) -> str:
        # Handles only "this part" of the original code
        if self.config["action_coordinate"] == "world":
            return templates.WORLD_MOVEMENT_DESC # (the string defined in templates.py)
        elif self.config["action_coordinate"] == "camera":
            return templates.CAMERA_MOVEMENT_DESC
        else:
            raise ValueError(f"Unknown action_coordinate: {self.config['action_coordinate']}")

class _ActionInstructionBuilder:
    
    def __init__(self, agent_config, jinja_env: jinja2.Environment=env):
        """
        Receives the Jinja2 environment and the config object,
        and loads the template to use only once.
        """
        self.agent_config = agent_config
        self.template = jinja_env.get_template('action_instruction.j2')
        self.move_builder = _MovementDescriptionBuilder(self.agent_config)

    def build(self, possible_actions: Optional[List[str]] = None) -> str:
        """
        Passes the data the Jinja2 template needs to process its logic.
        
        Args:
            possible_actions: List of possible actions for this step (if action_setting != "default")
        """
        
        # --- 1. On the Python side, filter the "enabled steps" into the "correct order" ---
        # (doing this in Jinja2 is complex, so prepare only the data in Python)
        
        # Get the list of enabled steps from config (e.g. ["SceneUnderstanding", "SpatialPlanning"])
        enabled_steps_in_order = self.agent_config["thinking_process"]

        
        move_desc = self.move_builder.build()

        # --- 2. Build the "context" dict passed to the template ---
        context = {
            # --- Static settings from Config ---
            'use_cot': self.agent_config["use_cot"],
            'action_chunk': self.agent_config["action_chunk"],
            'uses_think_tags': self.agent_config["uses_think_tags"],
            
            # --- Values from the Environment config ---
            # 'action_step_size': self.env_config.action_step_size,
            # 'angle_step_size': self.env_config.rotation_step_size,
            'action_step_size': self.agent_config["action_step_size"],
            'angle_step_size': self.agent_config["rotation_step_size"],
            
            # --- List of available actions ---
            'available_actions': self.agent_config["available_actions"],
            'possible_actions': possible_actions,  # Possible actions for this step
            
            # To build the thinking process, pass the following two things to Jinja2
            
            # 1. the filtered "list of enabled steps (order preserved)"
            'enabled_steps': enabled_steps_in_order, 
            
            # 2. the "details of all steps" dict
            'all_steps_details': ALL_STEPS_DETAILS,
            "thinking_process": self.agent_config["thinking_process"],
            "action_setting": self.agent_config["action_setting"],

            "movement_description": move_desc,
            "combined_thinking": self.agent_config["combined_thinking"],
        }
        
        # 3. Render the template and return the string
        return self.template.render(context)

class _InputObservationBuilder:
    def __init__(self, config, jinja_env: jinja2.Environment=env):
        self.config = config
        self.template = jinja_env.get_template('input_observation_instruction.j2')

        # Action to alphabet mapping for visual prompting mode
        self.action_to_alphabet = {
            'move_forward': 'a',
            'move_backward': 'b',
            'move_left': 'c',
            'move_right': 'd',
            'turn_left': 'e',
            'turn_right': 'f',
            'move_up': 'g',
            'move_down': 'h',
            'look_up': 'i',
            'look_down': 'j',
        }

    def build(self, question: str, observation: Observation, history: Optional[List[Dict]], step: int = None, target_pixel_coords: Optional[Tuple[int, int]] = None) -> str:
        """
        Construct the input observation instruction based on configuration.
        
        Args:
            question: The question to answer
            observation: Current observation with position and rotation info
            history: History of actions and reasoning
            step: Current step number (for special handling at step 0)
            target_pixel_coords: Pixel coordinates (x, y) of target object in current view
            
        Returns:
            Rendered input observation instruction string
        """
        # Extract last action and collision info from history
        last_action = None
        collision_occurred = False
        if history and len(history) > 0:
            last_step = history[-1]
            last_action = last_step.get('action')
            collision_occurred = last_step.get('collision', False)
        
        # Prepare context for the template
        context = {
            'question': question,
            'pos': observation.position,
            'rot': observation.rotation_rpy,  # [roll, pitch, yaw]
            'include_translation_info': self.config["include_translation_info"],
            'include_rotation_info': self.config["include_rotation_info"],
            'history': history,
            'num_past_reasoning': self.config["num_past_reasoning"],
            'num_past_actions': self.config["num_past_actions"],
            'step': step,
            'target_pixel_coords': target_pixel_coords,
            'action_setting': self.config["action_setting"],
            'last_action': last_action,
            'collision_occurred': collision_occurred,
            'action_to_alphabet': self.action_to_alphabet,
        }

        # Render the template
        return self.template.render(context)

class _ObservationDescriptionBuilder:
    def __init__(self, config):
        self.config = config

    def build(self) -> str:
        """
        Construct the observation description based on configuration.
        """
        desc = "You will be given "
        description_parts = []
        if self.config["include_translation_info"] and self.config["include_rotation_info"]:
            description_parts.append("your current state (position and rotation)")
        elif self.config["include_translation_info"]:
            description_parts.append("your current position")
        elif self.config["include_rotation_info"]:
            description_parts.append("your current rotation")
        
        if self.config["num_past_observations"] == 0:
            description_parts.append("the current observation image only")
        else:
            description_parts.append(f"up to {self.config['num_past_observations']} recent observation frames (including the current frame)")
        
        if self.config["num_past_reasoning"] > 0 and self.config["num_past_actions"] > 0:
            description_parts.append("your previous reasoning and actions")
        elif self.config["num_past_reasoning"] > 0:
            description_parts.append("your previous reasoning")
        elif self.config["num_past_actions"] > 0:
            description_parts.append("your previous actions")

        desc += ", ".join(description_parts) + "."
        if self.config["num_past_observations"] > 0 or self.config["num_past_reasoning"] > 0 or self.config["num_past_actions"] > 0:
            desc += " The information is shown in chronological order."
        return desc
