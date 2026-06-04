import numpy as np
import torch
from pathlib import Path
from typing import Optional, Tuple, List
from PIL import Image
import open3d as o3d
from plyfile import PlyData
import cv2
import torch.nn.functional as F
import math
import os
import logging
from gsplat.rendering import rasterization

from .types import Observation
from . import camera_geometry as cg
from .camera_geometry import is_point_in_fov

logger = logging.getLogger(__name__)

os.environ["__GLX_VENDOR_LIBRARY_NAME"] = "nvidia"
os.environ['EGL_PLATFORM'] = 'surfaceless'


def load_ply_model(ply_path: Path, device: torch.device):
    """Load Gaussian Splatting model from PLY file."""
    plydata = PlyData.read(str(ply_path))
    ply_elems = plydata.elements[0]

    xyz = np.stack((np.asarray(ply_elems["x"]), np.asarray(ply_elems["y"]), np.asarray(ply_elems["z"])), axis=1)
    opacities_loaded = np.asarray(ply_elems["opacity"])[..., np.newaxis]
    if not opacities_loaded.flags["C_CONTIGUOUS"]:
        opacities_loaded = np.ascontiguousarray(opacities_loaded)

    features_dc = np.zeros((xyz.shape[0], 3, 1))
    features_dc[:, 0, 0] = np.asarray(ply_elems["f_dc_0"])
    features_dc[:, 1, 0] = np.asarray(ply_elems["f_dc_1"])
    features_dc[:, 2, 0] = np.asarray(ply_elems["f_dc_2"])

    extra_f_names = [p.name for p in ply_elems.properties if p.name.startswith("f_rest_")]
    extra_f_names = sorted(extra_f_names, key=lambda x: int(x.split("_")[-1]))

    if extra_f_names:
        features_extra = np.zeros((xyz.shape[0], len(extra_f_names)))
        for idx, attr_name in enumerate(extra_f_names):
            features_extra[:, idx] = np.asarray(ply_elems[attr_name])

        sh_coeffs_count_rest = len(extra_f_names) // 3
        features_extra = features_extra.reshape((xyz.shape[0], 3, sh_coeffs_count_rest))
        colors_precomp = np.concatenate((features_dc, features_extra), axis=2)
        sh_coeffs_count = sh_coeffs_count_rest + 1
        sh_degree = int(math.sqrt(sh_coeffs_count) - 1)
    else:
        colors_precomp = features_dc
        sh_degree = 0

    colors = torch.from_numpy(colors_precomp.transpose((0, 2, 1))).float().to(device)

    scale_names = [p.name for p in ply_elems.properties if p.name.startswith("scale_")]
    scale_names = sorted(scale_names, key=lambda x: int(x.split("_")[-1]))
    scales_loaded = np.zeros((xyz.shape[0], len(scale_names)))
    for idx, attr_name in enumerate(scale_names):
        scales_loaded[:, idx] = np.asarray(ply_elems[attr_name])

    rot_names = [p.name for p in ply_elems.properties if p.name.startswith("rot_")]
    rot_names = sorted(rot_names, key=lambda x: int(x.split("_")[-1]))
    rots_loaded = np.zeros((xyz.shape[0], len(rot_names)))
    for idx, attr_name in enumerate(rot_names):
        rots_loaded[:, idx] = np.asarray(ply_elems[attr_name])

    means = torch.from_numpy(xyz).float().to(device)
    opacities = torch.from_numpy(opacities_loaded).float().to(device)
    scales = torch.from_numpy(scales_loaded).float().to(device)
    quats = torch.from_numpy(rots_loaded).float().to(device)

    opacities = torch.sigmoid(opacities).squeeze(-1)
    scales = torch.exp(scales)
    quats = F.normalize(quats, p=2, dim=-1)

    logger.info(f"Loaded {xyz.shape[0]} Gaussians with SH degree {sh_degree}")
    return means, quats, scales, opacities, colors, sh_degree


class Environment3D:
    """
    3D environment for camera navigation.
    
    Manages the 3D scene, rendering, and camera pose updates.
    Given an action, returns observation and next pose.
    """

    def __init__(
        self,
        config: dict,
    ):
        self.config = config
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.current_scene_id = None
        self.target_instance_id = None
        self.action_coordinate = self.config["action_coordinate"]
        self.actions = config["available_actions"]
        # Canonical camera orientation for a Z-up world (see camera_geometry).
        self.R_zero = cg.R_ZERO
        self.R_zero_T = cg.R_ZERO_T
        self.width = config["image_width"]
        self.height = config["image_height"]
        self.action_step_size = config["action_step_size"]
        self.angle_step_size = config["rotation_step_size"]  # degrees
        # Initial pose for an episode. "unanswerable" (default) starts the agent at
        # the search-start viewpoint (target not yet in view); "answerable" starts
        # it at the goal viewpoint. See EpisodeEvaluator.reset_for_episode.
        self.start_viewpoint = config.get("start_viewpoint", "unanswerable")

        # Initialize camera pose
        self.c2w = np.eye(4)
        self.reset(position=None, rotation_rpy=None)
        
        # Load instance mesh data for IoU calculation
        self.instance_ply_path = self.config["instance_ply"]
        self.semantic_mesh = None
        self.instance_labels = None
        self.instance_meshes = {}

    def load_scene(self, scene_id: str):
        """Load a new scene by its ID."""
        if scene_id == self.current_scene_id:
            return  # Scene already loaded
        logger.info(f"Loading scene {scene_id}...")
        self.means, self.quats, self.scales, self.opacities, self.colors, self.sh_degree = load_ply_model(
            ply_path=Path(self.config["gs_path"].format(scene_id=scene_id)),
            device=self.device,
        )
        self.current_scene_id = scene_id
        # Clear instance mesh cache when scene changes
        self.instance_meshes.clear()
        self._load_instance_data(self.config["instance_ply"].format(scene_id=scene_id))

    def reset(self, target_scene_id: Optional[str] = None, position: Optional[np.ndarray] = None, rotation_rpy: Optional[np.ndarray] = None):
        """Reset environment to initial or specified pose."""
        if target_scene_id is not None:
            self.load_scene(target_scene_id)
        if position is not None:
            self.c2w[:3, 3] = position
        else:
            self.c2w[:3, 3] = np.array([3.0, 3.0, 3.0])

        if rotation_rpy is not None:
            self.c2w[:3, :3] = cg.c2w_from_position_rpy(self.c2w[:3, 3], rotation_rpy)[:3, :3]
        else:
            self.c2w[:3, :3] = cg.R_ZERO.copy()
    
    def reset_for_episode(self, target_instance_id: Optional[int] = None, target_scene_id: Optional[str] = None):
        """
        Reset environment for a new episode with a new target instance.
        
        Args:
            target_instance_id: ID of the target instance for this episode
        """
        # Update target instance ID
        self.target_instance_id = target_instance_id
        
        # Clear instance mesh cache for the new episode
        # (Keep the cache if same instance, clear if different)

        # Reset camera pose to default
        self.reset(target_scene_id=target_scene_id, position=None, rotation_rpy=None)
        self.target_instance_mesh = self._create_instance_mesh(self.target_instance_id)
        self.target_instance_mesh_sampled_pcd = self.target_instance_mesh.sample_points_uniformly(number_of_points=250) # TODO: hard coded
        self.target_pos = self.target_instance_mesh.get_center()
        logger.debug(f"{self.target_instance_id} {self.current_scene_id}")

    def set_pose(self, c2w: np.ndarray):
        """Directly set the camera-to-world matrix."""
        if c2w.shape != (4, 4):
            raise ValueError("Pose matrix must be 4x4")
        self.c2w = c2w.copy()

    def get_observation(self) -> Observation:
        """Get current observation (render image and return pose info)."""
        image = self._render_frame()
        position = self.c2w[:3, 3].copy()
        rotation_rpy = self._get_current_rpy()
        rotation_quaternion = self._get_current_quaternion()
        
        return Observation(
            image=image,
            position=position,
            rotation_rpy=rotation_rpy,
            rotation_quaternion=rotation_quaternion,
            c2w=self.c2w.copy(),
        )

    def step(self, action: str) -> Observation:
        """Execute action and return next observation."""
        self._execute_action(action)
        return self.get_observation()
    
    def get_directions(self) -> Tuple[np.ndarray, np.ndarray]:
        """Forward and right directions for translation, per action_coordinate.

        The camera's view direction is +c2w[:, 2] (camera +Z). See camera_geometry
        for the full convention.
        """
        return cg.movement_directions(self.c2w, self.action_coordinate)
    
    def get_possible_actions(self, action_setting: str="default") -> List[str]:
        """Get possible actions based on current camera position for 'easy_centroid' setting."""
        possible_actions = []
        if action_setting=="default":
            possible_actions = self.actions.copy()
        elif action_setting in ["easy_centroid", "easy_any_point"]:
            for action in self.actions:
                # Simulate the action with the exact transform the env uses.
                new_c2w = self.get_next_c2w(action)
                new_pos = new_c2w[:3, 3]
                # Check if target is in FOV
                if action_setting=="easy_any_point":
                    # Uniformly sample 100 points from mesh surface
                    sampled_pcd = self.target_instance_mesh_sampled_pcd
                    points = np.asarray(sampled_pcd.points)
                elif action_setting=="easy_centroid":
                    points = np.array([self.target_pos])
                visible = is_point_in_fov(points, new_pos, new_c2w, fov_deg=self.config["fov_degree"])
                if visible:
                    possible_actions.append(action)
        elif action_setting=="restrict_collision":
            possible_actions = self.actions.copy()

        return possible_actions
    
    def get_next_c2w(self, action: str) -> np.ndarray:
        """Camera-to-world matrix that would result from executing ``action``."""
        return cg.apply_action(
            self.c2w, action,
            action_step_size=self.action_step_size,
            angle_step_size=self.angle_step_size,
            action_coordinate=self.action_coordinate,
        )
    
    def _project_point_to_image(self, world_point: np.ndarray) -> tuple:
        """Project a 3D world point to (x, y) image coordinates.

        Returns (None, None) if the point is behind the camera.
        """
        return cg.project_point_to_image(
            world_point, self.c2w,
            self.config["image_width"], self.config["image_height"],
        )

    def _execute_action(self, action: str):
        """Update the camera's c2w matrix based on the chosen action."""
        self.c2w = cg.apply_action(
            self.c2w, action,
            action_step_size=self.action_step_size,
            angle_step_size=self.angle_step_size,
            action_coordinate=self.action_coordinate,
        )

    def _get_camera_params(self):
        """View matrix (world-to-camera) and pinhole intrinsics for rendering."""
        return cg.viewmat_and_K(self.c2w, self.width, self.height, self.device)

    @torch.no_grad()
    def _render_frame(self) -> Image.Image:
        """Renders the current view and returns it as a PIL Image."""
        viewmat, K = self._get_camera_params()

        render_colors, _, _ = rasterization(
            self.means,
            self.quats,
            self.scales,
            self.opacities,
            self.colors,
            viewmat[None],
            K[None],
            self.width,
            self.height,
            sh_degree=self.sh_degree,
            render_mode="RGB",
            packed=False,
        )

        render_colors = render_colors[0, ..., 0:3].clamp(0, 1)
        renders_np = (render_colors.cpu().numpy() * 255).astype(np.uint8)
        return Image.fromarray(renders_np)

    def _get_current_rpy(self) -> np.ndarray:
        """Current rotation as (roll, pitch, yaw) in degrees."""
        return cg.rpy_from_c2w(self.c2w)

    def _get_current_quaternion(self) -> np.ndarray:
        """Current rotation as a quaternion [x, y, z, w]."""
        return cg.quat_from_c2w(self.c2w)
    
    def _load_instance_data(self, instance_ply_path: Path):
        """Load instance mesh data for IoU calculation."""
        try:
            self.semantic_mesh = o3d.io.read_triangle_mesh(str(instance_ply_path))
            
            # Load instance labels from PLY
            plydata = PlyData.read(str(instance_ply_path))
            vertices = plydata['vertex']
            self.instance_labels = np.asarray(vertices['instance_id'])
            
            logger.info(f"Loaded instance mesh with {len(self.instance_labels)} vertices")
        except Exception as e:
            logger.warning(f"Warning: Could not load instance data: {e}")
            self.semantic_mesh = None
            self.instance_labels = None
    
    def _create_instance_mesh(self, target_instance_id: int) -> Optional[o3d.geometry.TriangleMesh]:
        """Create a mesh containing only the target instance."""
        if target_instance_id in self.instance_meshes:
            return self.instance_meshes[target_instance_id]
        
        if self.instance_labels is None or self.semantic_mesh is None:
            return None
        
        try:
            # Create mask for target instance
            instance_mask = self.instance_labels == target_instance_id
            if not np.any(instance_mask):
                return None
            
            # Read PLY file to get face information
            plydata = PlyData.read(str(self.instance_ply_path).format(scene_id=self.current_scene_id))
            vertices = plydata['vertex']
            
            # Extract vertex coordinates
            vertex_coords = np.column_stack([
                np.asarray(vertices['x']),
                np.asarray(vertices['y']),
                np.asarray(vertices['z'])
            ])
            
            # Find vertices belonging to target instance
            target_vertex_indices = np.where(instance_mask)[0]
            
            if len(target_vertex_indices) < 3:
                return None
            
            # Create mapping from original to new vertex indices
            old_to_new_vertex_map = {old_idx: new_idx for new_idx, old_idx in enumerate(target_vertex_indices)}
            new_vertices = vertex_coords[target_vertex_indices]
            
            # Extract faces if available
            target_faces = []
            if 'face' in [elem.name for elem in plydata.elements]:
                faces_elem = plydata['face']
                for face_data in faces_elem.data:
                    face_vertices = face_data[0]
                    if hasattr(face_vertices, '__len__') and len(face_vertices) >= 3:
                        if all(vertex_idx in old_to_new_vertex_map for vertex_idx in face_vertices):
                            new_face = [old_to_new_vertex_map[vertex_idx] for vertex_idx in face_vertices]
                            if len(new_face) == 3:
                                target_faces.append(new_face)
                            elif len(new_face) > 3:
                                for i in range(1, len(new_face) - 1):
                                    target_faces.append([new_face[0], new_face[i], new_face[i + 1]])
            
            if len(target_faces) > 0:
                mesh = o3d.geometry.TriangleMesh()
                mesh.vertices = o3d.utility.Vector3dVector(new_vertices)
                mesh.triangles = o3d.utility.Vector3iVector(target_faces)
                mesh.remove_degenerate_triangles()
                mesh.remove_duplicated_triangles()
                mesh.remove_duplicated_vertices()
                mesh.paint_uniform_color([1.0, 1.0, 1.0])
                
                self.instance_meshes[target_instance_id] = mesh
                logger.info(f"Created mesh for instance {target_instance_id} with {len(target_faces)} triangles")
                return mesh

        except Exception as e:
            logger.error(f"Error creating instance mesh: {e}")
        
        return None
    
    def _create_binary_scene_mesh(self, target_instance_id: int) -> Optional[o3d.geometry.TriangleMesh]:
        """Create binary colored mesh where target=white, others=black."""
        if self.instance_labels is None or self.semantic_mesh is None:
            return None
        
        try:
            binary_mesh = o3d.geometry.TriangleMesh(self.semantic_mesh)
            num_vertices = len(binary_mesh.vertices)
            colors = np.zeros((num_vertices, 3))
            
            target_mask = self.instance_labels == target_instance_id
            colors[target_mask] = [1.0, 1.0, 1.0]
            
            binary_mesh.vertex_colors = o3d.utility.Vector3dVector(colors)
            if not binary_mesh.has_vertex_normals():
                binary_mesh.compute_vertex_normals()
            
            return binary_mesh
        except Exception as e:
            logger.error(f"Error creating binary scene mesh: {e}")
            return None
    
    def _calculate_iou_score(self, target_only_mask: np.ndarray, target_in_full_scene_mask: np.ndarray) -> float:
        """Calculate IoU score between two binary masks."""
        if target_only_mask.ndim == 3:
            target_only_mask = np.mean(target_only_mask, axis=2)
        if target_in_full_scene_mask.ndim == 3:
            target_in_full_scene_mask = np.mean(target_in_full_scene_mask, axis=2)
        
        mask1 = (target_only_mask > 0.5).astype(np.uint8) * 255
        mask2 = (target_in_full_scene_mask > 0.5).astype(np.uint8) * 255
        
        kernel = np.ones((3,3), np.uint8)
        mask1 = cv2.morphologyEx(mask1, cv2.MORPH_OPEN, kernel)
        mask2 = cv2.morphologyEx(mask2, cv2.MORPH_OPEN, kernel)
        
        mask1 = (mask1 > 0).astype(np.uint8)
        mask2 = (mask2 > 0).astype(np.uint8)
        
        intersection = np.logical_and(mask1, mask2).sum()
        union = np.logical_or(mask1, mask2).sum()
        
        if union == 0:
            return 0.0
        
        return float(intersection / union)
    
    def calculate_distance_to_target(self) -> float:
        """
        Calculate Euclidean distance from current camera position to target instance centroid.
        
        Returns:
            distance: Euclidean distance in 3D space, or -1.0 if target not available
        """
        if self.target_instance_id is None or self.instance_labels is None:
            logger.warning("Warning: No target instance specified or instance data not loaded")
            return -1.0

        if self.target_instance_mesh is None:
            logger.warning(f"Warning: Could not create mesh for instance {self.target_instance_id}")
            return -1.0
    
        # Get centroid of target instance mesh
        target_centroid = np.asarray(self.target_instance_mesh.get_center())
        
        # Get current camera position
        camera_position = self.c2w[:3, 3]
        
        # Calculate Euclidean distance
        distance = np.linalg.norm(camera_position - target_centroid)
        
        return float(distance)
    
    def calculate_instance_iou(self, save_dir: Optional[Path] = None) -> float:
        """
        Calculate IoU for target instance at current pose.
        
        Returns:
            iou_score
        """
        if self.target_instance_id is None or self.instance_labels is None:
            logger.warning("Warning: No target instance specified or instance data not loaded")
            return 0.0

        if self.target_instance_mesh is None:
            logger.warning(f"Warning: Could not create mesh for instance {self.target_instance_id}")
            return 0.0
        
        renderer = None
        try:
            width = self.width
            height = self.height
            
            renderer = o3d.visualization.rendering.OffscreenRenderer(width, height)
            
            # Use same focal length as in _get_camera_params for consistency
            focal = width / 2.0 # TODO: hard coded
            cx = width / 2.0 # TODO: hard coded
            cy = height / 2.0 # TODO: hard coded
            intrinsics = o3d.camera.PinholeCameraIntrinsic(width, height, focal, focal, cx, cy)
            
            c2w_corrected = self.c2w.copy()
            w2c = np.linalg.inv(c2w_corrected)
            
            material = o3d.visualization.rendering.MaterialRecord()
            material.shader = "defaultUnlit"
            
            # Render target instance only
            renderer.scene.add_geometry("target_instance", self.target_instance_mesh, material)
            renderer.scene.set_background(np.array([0, 0, 0, 1], dtype=np.float32))
            renderer.setup_camera(intrinsics, w2c)
            
            target_only_image = renderer.render_to_image()
            target_only_mask = np.asarray(target_only_image)[:, :, 0] > 0.5
            
            if save_dir:
                o3d.io.write_image(str(save_dir / "target_only.png"), target_only_image)
            
            renderer.scene.clear_geometry()
            
            # Render full scene with binary coloring
            binary_scene_mesh = self._create_binary_scene_mesh(self.target_instance_id)
            if binary_scene_mesh is None:
                return 0.0
            
            renderer.scene.add_geometry("binary_scene", binary_scene_mesh, material)
            renderer.scene.set_background(np.array([0, 0, 0, 1], dtype=np.float32))
            renderer.setup_camera(intrinsics, w2c)
            
            full_scene_image = renderer.render_to_image()
            target_in_full_scene_mask = np.asarray(full_scene_image)[:, :, 0] > 0.5
            
            if save_dir:
                o3d.io.write_image(str(save_dir / "full_scene.png"), full_scene_image)
            
            # Calculate metrics
            iou_score = self._calculate_iou_score(target_only_mask, target_in_full_scene_mask)          

            return iou_score
            
        except Exception as e:
            logger.error(f"Error calculating IoU: {e}")
            return 0.0
        finally:
            if renderer is not None:
                del renderer
