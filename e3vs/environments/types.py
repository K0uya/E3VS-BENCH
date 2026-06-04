import numpy as np
from PIL import Image
from dataclasses import dataclass

@dataclass
class Observation:
    """Observation returned by the environment."""
    image: Image.Image
    position: np.ndarray  # [x, y, z]
    rotation_rpy: np.ndarray  # [roll, pitch, yaw] in degrees
    rotation_quaternion: np.ndarray  # [x, y, z, w] quaternion
    c2w: np.ndarray  # 4x4 camera-to-world matrix
