import logging
import numpy as np
import open3d as o3d
from pathlib import Path
from typing import Union, Optional

logger = logging.getLogger(__name__)

class Metrics:
    pass

class Collisions(Metrics):
    """
    Class that determines whether a trajectory collides with the mesh (Open3D version).
    Runs efficiently on Apple Silicon Macs.
    """
    
    def __init__(self, mesh_path_template: Optional[Union[str, Path]] = None):
        self.scene = None
        self.mesh_path = None
        self.mesh_path_template = mesh_path_template
        self.collisions = []
        self.collision_count = 0
        self.total_steps = 0
    
    def reset_stats(self):
        self.collision_count = 0
        self.total_steps = 0
        self.collisions = []

    def load_scene_mesh(self, scene_id):
        mesh_path = self.mesh_path_template.format(scene_id=scene_id)
        if self.mesh_path == Path(mesh_path):
            logger.info(f"Mesh already loaded, skipping:  {self.mesh_path}")
            # Reset the statistics even if the same mesh is already loaded
            self.reset_stats()
            return
        self.mesh_path = Path(mesh_path)
        self.scene = None
        
        # Preload the mesh and build the RaycastingScene
        if self.mesh_path.exists():
            logger.info(f"Loading mesh for collision detection: {self.mesh_path}")
            
            # 1. Load in the legacy format
            mesh_legacy = o3d.io.read_triangle_mesh(str(self.mesh_path))
            
            # 2. Convert to a fast Tensor-based mesh
            mesh_t = o3d.t.geometry.TriangleMesh.from_legacy(mesh_legacy)
            
            # 3. Build the RaycastingScene
            self.scene = o3d.t.geometry.RaycastingScene()
            _ = self.scene.add_triangles(mesh_t)
            logger.info("Open3D RaycastingScene initialized (using Embree/OptiX backend)")
        else:
            logger.warning(f"Warning: Mesh file not found: {self.mesh_path}")

        # initialization of collision stats
        self.reset_stats()
    
    def check_trajectory_collision(
        self, 
        start_points: np.ndarray, 
        end_points: np.ndarray,
        tolerance: float = 1e-4
    ) -> np.ndarray:
        """
        Quickly determine whether a trajectory (line segment) collides with the mesh.
        """
        if self.scene is None:
            logger.warning("Warning: No mesh loaded, skipping collision detection")
            return np.zeros(len(start_points), dtype=bool)
        
        # 1. Compute the ray direction vector and distance (the line-segment length)
        directions = end_points - start_points
        distances = np.linalg.norm(directions, axis=1)
        
        # Normalize (avoiding division by zero)
        unit_directions = directions / (distances[:, np.newaxis] + 1e-8)
        
        # 2. Create the Ray Tensor for Open3D [N, 6] (origin_x, y, z, dir_x, y, z)
        rays = np.concatenate([start_points, unit_directions], axis=1).astype(np.float32)
        rays_t = o3d.core.Tensor(rays, dtype=o3d.core.Dtype.Float32)
        
        # 3. Run raycasting
        # ans['t_hit'] holds the distance to the collision point (inf if there is no collision)
        ans = self.scene.cast_rays(rays_t)
        t_hit = ans['t_hit'].numpy()
        
        # 4. Decision logic:
        # A collision occurs when the hit distance is greater than the small tolerance and shorter than the line-segment length (distances)
        # Note: Open3D returns inf when there is no collision, so the comparison handles it correctly
        is_collided = (t_hit > tolerance) & (t_hit < (distances - tolerance))
        
        return is_collided
    
    def check_poses_collision(self, poses: np.ndarray) -> dict:
        """
        Perform collision detection at each step from a list of camera poses (N, 4, 4).
        """
        if len(poses) < 2:
            return {
                "collisions": np.array([], dtype=bool).tolist(),
                "collision_count": 0,
                "collision_rate": 0.0,
                "total_steps": 0
            }
        
        # Extract positions (N, 3)
        positions = poses[:, :3, 3]
        
        start_points = positions[:-1]
        end_points = positions[1:]
        
        # Collision detection
        is_collided = self.check_trajectory_collision(start_points, end_points)
        
        collision_count = int(np.sum(is_collided))
        total_steps = len(is_collided)
        collision_rate = collision_count / total_steps if total_steps > 0 else 0.0
        
        return {
            "collisions": is_collided.tolist(),
            "collision_count": collision_count,
            "collision_rate": collision_rate,
            "total_steps": total_steps
        }
    
    def update_collision_stats(self, collided: bool):
        if not hasattr(self, 'collision_count'):
            self.reset_stats()
        self.total_steps += 1
        self.collisions.append(collided)
        if collided:
            self.collision_count += 1
    
    def get_collision_info(self) -> dict:
        return {
            "collisions": None,
            "collision_count": self.collision_count,
            "total_steps": self.total_steps,
            "collision_rate": (self.collision_count / self.total_steps) if self.total_steps > 0 else 0.0
        }


class PathLength(Metrics):
    pass


class LLMScore(Metrics):
    pass


class AverageSteps(Metrics):
    pass

