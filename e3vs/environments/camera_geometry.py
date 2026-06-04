"""Single source of truth for the camera coordinate system and pose transforms.

Coordinate conventions
======================

World frame
    Right-handed, **Z up** (gravity-aligned, as ScanNet++ meshes are).

Camera frame (OpenCV / gsplat convention)
    +X = right, +Y = down, +Z = forward (the viewing direction).

The camera-to-world matrix ``c2w`` is 4x4. Its rotation columns are the three
camera axes expressed in world coordinates. "right/down/forward" below are the
camera-frame (image) roles; the actual world direction each maps to depends on
the pose::

    c2w[:, 0] = camera +X axis ("right" in the image), in world coords
    c2w[:, 1] = camera +Y axis ("down"  in the image), in world coords
    c2w[:, 2] = camera +Z axis (the forward / view direction), in world coords

Rendering uses ``viewmat = inv(c2w)`` with a pinhole ``K`` (positive focal),
which is exactly the OpenCV/gsplat convention where points with camera-frame
``z > 0`` are in front of the camera. ``is_point_in_fov`` below tests ``z > 0``
for "in front", consistent with this.

``R_ZERO`` is a canonical camera orientation for a Z-up world; a pose's rotation
is decomposed as ``R = R_ZERO @ R_user``. With ``R_user = I`` the bare ``R_ZERO``
maps the camera axes to world directions ``+X(right)->-Y``, ``+Y(down)->+Z``,
``+Z(forward)->-X`` -- i.e. it is gravity-inverted (its image-down points to
world-up); real poses carry a roll inside ``R_user`` that rights the image.

RPY note: the build and read-back paths use *different* scipy Euler orders, and
this asymmetry is intentional (preserved from the original code, not a typo):

    build:     c2w_from_position_rpy -> Rotation.from_euler("zyx", [yaw, pitch, roll])
    read-back: rpy_from_c2w          -> Rotation.from_quat(...).as_euler("xyz")

They are therefore not exact mutual inverses.

Note
----
This module deliberately preserves the *exact numerical behavior* of the
previous (scattered, double-negated) implementation; it only makes the
convention explicit and removes duplication. See
``e3vs/tests/`` for the regression tests that pin this down.
"""
import numpy as np
import torch
from scipy.spatial.transform import Rotation

WORLD_UP = np.array([0.0, 0.0, 1.0])


def _build_R_zero():
    """Canonical camera rotation for a Z-up world.

    With R_user = I, this basis maps the camera axes to world directions::
        +X (image right)  -> -Y
        +Y (image down)   -> +Z   (bare R_ZERO is gravity-inverted; real poses
                                   add a roll in R_user that rights the image)
        +Z (forward/view) -> -X

    Built exactly as historically so existing poses stay bit-identical.
    """
    forward = np.array([-1.0, 0.0, 0.0])  # camera +Z (view dir) in world, canonical
    up = WORLD_UP
    z = forward                    # camera +Z column
    x = np.cross(up, z)            # camera +X (image right) -> [0, -1, 0]
    y = np.cross(z, x)             # camera +Y (image down)  -> [0,  0, 1]
    return np.stack([x, y, z], axis=1)


R_ZERO = _build_R_zero()
R_ZERO_T = R_ZERO.T


# ----------------------------------------------------------------------------
# Direction helpers (world coordinates)
# ----------------------------------------------------------------------------
def view_forward(c2w):
    """Unit view direction (camera +Z) in world coordinates."""
    v = c2w[:3, 2]
    return v / np.linalg.norm(v)


def planar_forward(c2w):
    """View direction projected onto the world XY plane, unit length.

    Returns a zero vector when the camera looks straight up/down (degenerate
    horizontal projection).
    """
    pf = np.array([c2w[0, 2], c2w[1, 2], 0.0])
    norm = np.linalg.norm(pf)
    if norm > 1e-6:
        return pf / norm
    return np.zeros(3)


def planar_right(c2w):
    """Horizontal "right" direction (planar forward x world up)."""
    return np.cross(planar_forward(c2w), WORLD_UP)


def movement_directions(c2w, action_coordinate):
    """Forward/right directions used for translation actions.

    ``action_coordinate``:
        "camera" -> forward is the full 3D view direction (camera +Z).
        "world"  -> forward is the horizontal projection of the view direction.
    Right is always the horizontal ``planar_forward x world_up`` (roll-invariant).
    """
    pf = planar_forward(c2w)
    if action_coordinate == "world":
        forward = pf.copy()
    elif action_coordinate == "camera":
        forward = view_forward(c2w)
    else:
        raise ValueError(f"Unknown action_coordinate: {action_coordinate}")
    right = np.cross(pf, WORLD_UP)
    return forward, right


# ----------------------------------------------------------------------------
# Action application
# ----------------------------------------------------------------------------
def apply_action(c2w, action, *, action_step_size, angle_step_size,
                 action_coordinate):
    """Return a new c2w after applying a discrete navigation action.

    Translations move the camera position. ``turn_*`` rotate (yaw) about the
    world Z axis; ``look_*`` rotate (pitch) about the camera's own right axis
    (its world +X column). Rotations are applied in the world frame
    (pre-multiplication). ``c2w`` is not mutated.
    """
    c2w = c2w.copy()
    if not action or action == "stop":
        return c2w

    if action.startswith("move"):
        forward, right = movement_directions(c2w, action_coordinate)
        step = action_step_size
        delta = np.zeros(3)
        if action == "move_forward":
            delta = step * forward
        elif action == "move_backward":
            delta = -step * forward
        elif action == "move_left":
            delta = -step * right
        elif action == "move_right":
            delta = step * right
        elif action == "move_up":
            delta = np.array([0.0, 0.0, step])
        elif action == "move_down":
            delta = np.array([0.0, 0.0, -step])
        c2w[:3, 3] += delta
        return c2w

    if action.startswith("turn") or action.startswith("look"):
        rot_mat = None
        if action == "turn_left":
            rot_mat = Rotation.from_rotvec(
                np.deg2rad(angle_step_size) * WORLD_UP).as_matrix()
        elif action == "turn_right":
            rot_mat = Rotation.from_rotvec(
                -np.deg2rad(angle_step_size) * WORLD_UP).as_matrix()
        elif action == "look_up":
            right_dir = c2w[:3, 0]
            rot_mat = Rotation.from_rotvec(
                np.deg2rad(angle_step_size) * right_dir).as_matrix()
        elif action == "look_down":
            right_dir = c2w[:3, 0]
            rot_mat = Rotation.from_rotvec(
                -np.deg2rad(angle_step_size) * right_dir).as_matrix()
        if rot_mat is not None:
            c2w[:3, :3] = rot_mat @ c2w[:3, :3]
    return c2w


# ----------------------------------------------------------------------------
# Pose <-> RPY / quaternion / view matrix
# ----------------------------------------------------------------------------
def c2w_from_position_rpy(position, rotation_rpy):
    """Build a 4x4 c2w from a world position and (roll, pitch, yaw) in degrees."""
    c2w = np.eye(4)
    c2w[:3, 3] = position
    roll, pitch, yaw = rotation_rpy
    R_user = Rotation.from_euler("zyx", [yaw, pitch, roll], degrees=True).as_matrix()
    c2w[:3, :3] = R_ZERO @ R_user
    return c2w


def quat_from_c2w(c2w):
    """Rotation as a quaternion ``[x, y, z, w]`` (scipy order), of ``R_user``."""
    R_user = R_ZERO_T @ c2w[:3, :3]
    return Rotation.from_matrix(R_user).as_quat()


def rpy_from_c2w(c2w):
    """Rotation as (roll, pitch, yaw) in degrees.

    Computed via the quaternion (matrix -> quat -> euler 'xyz') to match the
    historical ``quaternion_to_rpy_scipy`` path exactly.
    """
    return Rotation.from_quat(quat_from_c2w(c2w)).as_euler("xyz", degrees=True)


def viewmat_and_K(c2w, width, height, device=None):
    """World-to-camera matrix and pinhole intrinsics for rendering.

    Mirrors the gsplat setup: ``viewmat = inv(c2w)`` and ``K`` with focal =
    ``width / 2`` and principal point at the image center. Returns torch tensors.
    """
    viewmat = torch.from_numpy(np.linalg.inv(c2w.copy())).float()
    focal = width / 2.0
    K = torch.tensor(
        [
            [focal, 0.0, width / 2.0],
            [0.0, focal, height / 2.0],
            [0.0, 0.0, 1.0],
        ],
        dtype=torch.float32,
    )
    if device is not None:
        viewmat = viewmat.to(device)
        K = K.to(device)
    return viewmat, K


def project_point_to_image(world_point, c2w, width, height):
    """Project a 3D world point to (x, y) image coordinates.

    Returns (None, None) if the point is behind the camera (camera-frame z <= 0).
    Output is normalized/aspect-corrected as in the historical implementation
    (note the x/y axes are swapped relative to the raw pixel grid).
    """
    w2c = np.linalg.inv(c2w)
    world_point_h = np.append(world_point, 1.0)
    cam_point = w2c @ world_point_h
    if cam_point[2] <= 0:
        return (None, None)
    focal = width / 2.0
    cx = width / 2.0
    cy = height / 2.0
    x = round((((focal * cam_point[1] / cam_point[2]) + cx) / height), 4)
    y = round(((focal * cam_point[0] / cam_point[2]) + cy) / width, 4)
    return (x, y)


# ----------------------------------------------------------------------------
# Field-of-view test
# ----------------------------------------------------------------------------
def is_point_in_fov(points, cam_pos, cam_c2w, fov_deg=90.0):
    """Whether any of ``points`` (world coords) is inside the camera FOV.

    The camera looks along its +Z axis (forward), so a point is in front when
    its camera-frame z > 0. Aspect ratio is assumed 1:1.

    Args:
        points: (N, 3) or (3,) world coordinates.
        cam_pos: (3,) camera world position.
        cam_c2w: (4, 4) camera-to-world matrix.
        fov_deg: full field of view in degrees.
    Returns:
        bool: True if at least one point is within the FOV.
    """
    if points.ndim == 1:
        points = points.reshape(1, -1)

    relative_vecs = points - cam_pos
    # world -> camera rotation (camera +Z is the view direction)
    R_w2c = cam_c2w[:3, :3].T
    points_in_cam = (R_w2c @ relative_vecs.T).T

    z_coords = points_in_cam[:, 2]
    forward_mask = z_coords > 0
    if not np.any(forward_mask):
        return False

    half_fov_rad = np.deg2rad(fov_deg / 2.0)
    z_forward = z_coords[forward_mask]
    x_forward = points_in_cam[forward_mask, 0]
    y_forward = points_in_cam[forward_mask, 1]
    limits = z_forward * np.tan(half_fov_rad)
    in_fov_mask = (np.abs(x_forward) <= limits) & (np.abs(y_forward) <= limits)
    return bool(np.any(in_fov_mask))
