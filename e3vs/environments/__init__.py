from .base import Environment3D as DisceteEnv
from typing import Dict, Any, Optional
from .types import Observation
from .camera import DiscreteCamera
from . import camera_geometry




ENVIRONMENT_REGISTRY = {
    "discrete_env": DisceteEnv,
    # "continuous_env": ContinuousEnv, # TODO: not implemented yet
}

def create_env(config: Optional[Dict[str, Any]]) -> DisceteEnv:
    env_type = config.get('type')
    if env_type not in ENVIRONMENT_REGISTRY:
        raise ValueError(f"Unknown environment: {env_type}. Available: {list(ENVIRONMENT_REGISTRY.keys())}")
    
    EnvironmentClass = ENVIRONMENT_REGISTRY[env_type]
    return EnvironmentClass(config)

# What this package exports
__all__ = [
    "Observation",
    "ENVIRONMENT_REGISTRY",
    "create_env",
    "DiscreteCamera",
    "camera_geometry",
]
