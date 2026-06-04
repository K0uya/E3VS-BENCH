from .base_agent import BaseAgent, AgentConfig, AgentInferenceError
from .openai import OpenAIGPTAgent
from .qwen import QwenVLAgent
from .vertexai import VertexAIAgent
from .internvl import InternVLAgent
from .step3vl import Step3VLAgent
from .constrain import *
from typing import Dict, Any, Optional

# Mapping of agent name to class (registry)
AGENT_REGISTRY = {
    'openai': OpenAIGPTAgent,
    'qwen': QwenVLAgent,
    'vertexai': VertexAIAgent,
    'gpt': OpenAIGPTAgent,
    'internvl': InternVLAgent,
    'step3vl': Step3VLAgent,
}

def create_agent(config: Optional[Dict[str, Any]]) -> BaseAgent:
    """
    Factory function that creates an agent instance corresponding to the given agent name.
    """
    agent_model_type = config.get('type')
    if agent_model_type not in AGENT_REGISTRY:
        raise ValueError(f"Unknown agent: {agent_model_type}. Available: {list(AGENT_REGISTRY.keys())}")
    
    AgentClass = AGENT_REGISTRY[agent_model_type]
    return AgentClass(config)


# What this package exports
__all__ = [
    'BaseAgent',
    'QwenVLAgent',
    'VertexAIAgent',
    "OpenAIGPTAgent",
    'InternVLAgent',
    'Step3VLAgent',
    'create_agent',  # also export the factory function
    'AGENT_REGISTRY', # also export the registry
    "AgentConfig",
    "AgentInferenceError",
]
