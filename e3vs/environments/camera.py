import numpy as np
from scipy.spatial.transform import Rotation
from typing import Optional

from . import camera_geometry as cg

ACTION_STEP_SIZE = 0.25  # Meters per movement action
ANGLE_STEP_SIZE = 30.0   # Degrees per rotation action


class DiscreteCamera:
    """Standalone camera with discrete keyboard-style movements.

    All pose math is delegated to :mod:`camera_geometry`, the single source of
    truth for the camera convention (+X right, +Y down, +Z forward; world Z-up).
    Used as a lightweight, GPU-free pose helper outside the rendering env.
    """

    def __init__(
        self,
        initial_position: Optional[np.ndarray] = None,
        initial_rotation_rpy: Optional[np.ndarray] = None,
        action_step_size: float = ACTION_STEP_SIZE,
        angle_step_size: float = ANGLE_STEP_SIZE,
        action_coordinate: str = "camera",
    ):
        self.R_zero = cg.R_ZERO
        self.R_zero_T = cg.R_ZERO_T
        self.action_step_size = action_step_size
        self.angle_step_size = angle_step_size
        self.action_coordinate = action_coordinate

        self.c2w = np.eye(4)
        self.reset(initial_position, initial_rotation_rpy)

    def reset(
        self,
        position: Optional[np.ndarray] = None,
        rotation_rpy: Optional[np.ndarray] = None,
    ):
        """Reset camera to the given (or default) pose."""
        if position is None:
            # Default position: slightly away from origin.
            position = np.array([3.0, 3.0, 1.5])
        if rotation_rpy is None:
            # Default rotation: yaw = -180 degrees (facing negative X direction).
            rotation_rpy = np.array([0.0, 0.0, -180.0])
        self.c2w = cg.c2w_from_position_rpy(position, rotation_rpy)

    def set_pose(self, c2w: np.ndarray):
        """Directly set the camera-to-world matrix."""
        if c2w.shape != (4, 4):
            raise ValueError("Pose matrix must be 4x4")
        self.c2w = c2w.copy()

    def get_position(self) -> np.ndarray:
        """Current camera position."""
        return self.c2w[:3, 3].copy()

    def get_rotation_rpy(self) -> np.ndarray:
        """Current rotation as (roll, pitch, yaw) in degrees.

        Note: this uses the legacy forward-vector method for pitch/yaw (kept for
        backward compatibility of this standalone helper). The canonical,
        rendering-consistent RPY is :func:`camera_geometry.rpy_from_c2w`.
        """
        rot_matrix = self.c2w[:3, :3]
        forward = rot_matrix[:, 2]  # camera +Z = view direction (world coords)

        horizontal_dist = np.sqrt(forward[0] ** 2 + forward[1] ** 2)
        pitch = np.degrees(np.arctan2(-forward[2], horizontal_dist))
        yaw = np.degrees(np.arctan2(forward[1], forward[0]))

        R_user = self.R_zero_T @ rot_matrix
        _, _, roll = Rotation.from_matrix(R_user).as_euler("zyx", degrees=True)

        return np.array([roll, pitch, yaw])

    def get_rotation_quaternion(self) -> np.ndarray:
        """Current rotation as a quaternion [w, x, y, z]."""
        x, y, z, w = cg.quat_from_c2w(self.c2w)  # scipy order [x, y, z, w]
        return np.array([w, x, y, z])

    def get_view_direction(self) -> np.ndarray:
        """Unit view direction (camera +Z) in world coordinates."""
        return cg.view_forward(self.c2w)

    def execute_action(self, action: str):
        """Execute a discrete action and update the camera pose."""
        self.c2w = cg.apply_action(
            self.c2w, action,
            action_step_size=self.action_step_size,
            angle_step_size=self.angle_step_size,
            action_coordinate=self.action_coordinate,
        )
