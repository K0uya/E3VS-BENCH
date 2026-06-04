import json
import numpy as np
import open3d as o3d
import os
from plyfile import PlyData, PlyElement
import tqdm
import argparse

def annotate_ply_with_instances(semantic_ply_path, segments_anno_path, output_dir):
    # Load the segments annotation file
    with open(segments_anno_path, 'r') as f:
        segments_anno = json.load(f)
    
    # Load the original PLY file
    mesh = o3d.io.read_triangle_mesh(semantic_ply_path)
    vertices = np.asarray(mesh.vertices)
    
    # Create a mapping from vertex to instance ID
    vertex_instance_labels = np.zeros(len(vertices), dtype=np.int32)
    
    # Map segments to instances
    
    for seg_group in segments_anno['segGroups']:
        instance_id = seg_group['id']
        label = seg_group['label']
        segments = seg_group['segments']
        
        # For each segment in this instance
        for segment_id in segments:
            # Assuming segment_id directly corresponds to vertex indices
            if segment_id < len(vertices):  # Add bounds check
                vertex_instance_labels[segment_id] = instance_id
    
    # # Create a new colored point cloud
    # pcd = o3d.geometry.PointCloud()
    # pcd.points = o3d.utility.Vector3dVector(vertices)
    
    # # Note: Custom attributes not supported in all Open3D versions
    # # The instance_id information is preserved through the coloring
    
    # # Generate random colors for instances
    # unique_instances = np.unique(vertex_instance_labels)
    # color_map = {instance_id: np.random.rand(3) for instance_id in unique_instances}
    
    # # Assign colors based on instance IDs
    # colors = np.array([color_map[label] for label in vertex_instance_labels])
    # pcd.colors = o3d.utility.Vector3dVector(colors)
    
    # # Extract scene_id from path
    # scene_id = os.path.basename(os.path.dirname(os.path.dirname(semantic_ply_path)))
    
    # # Save the colored point cloud
    # output_path = os.path.join(output_dir, f"{scene_id}_instance.ply")
    # os.makedirs(output_dir, exist_ok=True)
    # o3d.io.write_point_cloud(output_path, pcd)
    
    # print(f"Saved instance-colored point cloud to: {output_path}")
    # print(f"Found {len(unique_instances)} unique instances")
    
    return vertex_instance_labels  # Return the instance labels for potential further use

def annotate_ply_with_instances_plyfile(semantic_ply_path, segments_anno_path, segments_path, output_dir, add_random_colors=False, color_seed=42, background_color=[128, 128, 128]):
    """Alternative approach using plyfile library to save instance IDs directly to PLY"""
    # Load the segments annotation file
    with open(segments_anno_path, 'r') as f:
        segments_anno = json.load(f)

    # Optional vertex->segment map. ScanNet++ exports differ: some store each
    # segGroup's "segments" as segment ids (which need segments.json's segIndices
    # to map to vertices); others store them as vertex indices directly. Support
    # both -- use segments.json when present, else treat "segments" as vertices.
    vertex2segment = None
    if segments_path and os.path.exists(segments_path):
        with open(segments_path, 'r') as f:
            vertex2segment = np.array(json.load(f)["segIndices"])

    # Load the original PLY file using plyfile
    plydata = PlyData.read(semantic_ply_path)
    vertices = plydata['vertex']

    # Extract vertex data
    x = np.asarray(vertices['x'])
    y = np.asarray(vertices['y'])
    z = np.asarray(vertices['z'])
    label = np.asarray(plydata.elements[0]["label"])

    # Create a mapping from vertex to instance ID
    vertex_instance_labels = np.zeros(len(x), dtype=np.int32)

    # Map segments to instances
    for seg_group in segments_anno['segGroups']:
        instance_id = seg_group['id']
        segments = np.array(seg_group['segments'])

        if vertex2segment is not None:
            # "segments" are segment ids -> map via segIndices to vertices.
            segments_mask = np.isin(vertex2segment, segments)
            vertex_instance_labels[segments_mask] = instance_id
        else:
            # "segments" are vertex indices directly.
            valid = segments[(segments >= 0) & (segments < len(vertex_instance_labels))]
            vertex_instance_labels[valid] = instance_id
    
    # Generate random colors for instances if requested
    vertex_colors = None
    if add_random_colors:
        unique_instances = np.unique(vertex_instance_labels)
        # Set random seed for reproducible colors
        np.random.seed(color_seed)
        color_map = {}
        for instance_id in unique_instances:
            if instance_id == 0:
                # Background/no instance gets gray color
                color_map[instance_id] = background_color
            else:
                # Random RGB colors for instances (0-255 range)
                color_map[instance_id] = [
                    np.random.randint(0, 256),
                    np.random.randint(0, 256), 
                    np.random.randint(0, 256)
                ]
        
        # Assign colors based on instance IDs
        vertex_colors = np.array([color_map[label] for label in vertex_instance_labels], dtype=np.uint8)
        print(f"Generated random colors for {len(unique_instances)} unique instances")
    
    # Handle faces if they exist in the PLY file
    elements = [vertices]  # Start with vertices
    face_instance_labels = None
    face_colors = None
    
    if 'face' in plydata:
        faces = plydata['face']
        face_indices = np.asarray([list(f) for f in faces['vertex_indices']])
        num_faces = len(face_indices)
        
        # Create a mapping from face to instance ID
        face_instance_labels = np.zeros(num_faces, dtype=np.int32)
        
        # For each face, determine its instance ID based on constituent vertices
        for face_idx, face_vertices in enumerate(face_indices):
            # Get instance IDs of the vertices that make up this face
            vertex_instances = vertex_instance_labels[face_vertices]
            
            # Check if all vertices have the same instance ID
            unique_instances = np.unique(vertex_instances[vertex_instances != 0])  # Exclude 0 (no instance)
            
            if len(unique_instances) == 1:
                # All vertices belong to the same instance
                face_instance_labels[face_idx] = unique_instances[0]
            elif len(unique_instances) > 1:
                # Vertices belong to different instances - use the most common one
                instance_counts = {}
                for inst in vertex_instances:
                    if inst != 0:  # Exclude 0 (no instance)
                        instance_counts[inst] = instance_counts.get(inst, 0) + 1
                if instance_counts:
                    face_instance_labels[face_idx] = max(instance_counts, key=instance_counts.get)
                else:
                    face_instance_labels[face_idx] = 0  # No valid instance
            else:
                # No valid instances among vertices
                face_instance_labels[face_idx] = 0
        
        # Generate random colors for faces if requested
        if add_random_colors:
            # Use the same color map as vertices
            face_colors = np.array([color_map[label] for label in face_instance_labels], dtype=np.uint8)
        
        # Create face array with instance IDs and optionally colors
        if add_random_colors:
            face_array = np.array([(face_indices[i], face_instance_labels[i], face_colors[i][0], face_colors[i][1], face_colors[i][2]) 
                                  for i in range(num_faces)],
                                 dtype=[('vertex_indices', 'i4', (3,)), ('instance_id', 'i4'), ('red', 'u1'), ('green', 'u1'), ('blue', 'u1')])
        else:
            face_array = np.array([(face_indices[i], face_instance_labels[i]) 
                                  for i in range(num_faces)],
                                 dtype=[('vertex_indices', 'i4', (3,)), ('instance_id', 'i4')])
        
        face_element = PlyElement.describe(face_array, 'face')
        elements.append(face_element)
    
    # Create new PLY data with instance IDs and optionally colors
    if add_random_colors:
        vertex_array = np.array([(x[i], y[i], z[i], label[i], vertex_instance_labels[i], 
                                vertex_colors[i][0], vertex_colors[i][1], vertex_colors[i][2]) 
                                for i in range(len(x))],
                               dtype=[('x', 'f4'), ('y', 'f4'), ('z', 'f4'), ('label', 'i4'), ('instance_id', 'i4'),
                                     ('red', 'u1'), ('green', 'u1'), ('blue', 'u1')])
    else:
        vertex_array = np.array([(x[i], y[i], z[i], label[i], vertex_instance_labels[i]) 
                                for i in range(len(x))],
                               dtype=[('x', 'f4'), ('y', 'f4'), ('z', 'f4'), ('label', 'i4'), ('instance_id', 'i4')])
    
    vertex_element = PlyElement.describe(vertex_array, 'vertex')
    elements[0] = vertex_element  # Replace the first element (vertices)
    
    # Extract scene_id from path
    scene_id = os.path.basename(os.path.dirname(os.path.dirname(semantic_ply_path)))
    
    # Save the PLY file with instance IDs and optionally colors
    if add_random_colors:
        output_path = os.path.join(output_dir, f"{scene_id}_instance_colored.ply")
    else:
        output_path = os.path.join(output_dir, f"{scene_id}_instance.ply")
    os.makedirs(output_dir, exist_ok=True)
    PlyData(elements).write(output_path)
    
    print(f"Saved PLY with instance IDs{' and colors' if add_random_colors else ''} to: {output_path}")
    print(f"Found {len(np.unique(vertex_instance_labels))} unique vertex instances")
    if face_instance_labels is not None:
        print(f"Found {len(np.unique(face_instance_labels))} unique face instances")
    
    return vertex_instance_labels, face_instance_labels

def create_colored_point_cloud(semantic_ply_path, segments_anno_path, output_dir, color_seed=42, background_color=[128, 128, 128]):
    """Create a colored point cloud based on instance IDs using Open3D"""
    # Load the segments annotation file
    with open(segments_anno_path, 'r') as f:
        segments_anno = json.load(f)
    
    # Load the original PLY file
    mesh = o3d.io.read_triangle_mesh(semantic_ply_path)
    vertices = np.asarray(mesh.vertices)
    
    # Create a mapping from vertex to instance ID
    vertex_instance_labels = np.zeros(len(vertices), dtype=np.int32)
    
    # Map segments to instances
    for seg_group in segments_anno['segGroups']:
        instance_id = seg_group['id']
        segments = seg_group['segments']
        
        # For each segment in this instance
        for segment_id in segments:
            if segment_id < len(vertices):  # Add bounds check
                vertex_instance_labels[segment_id] = instance_id
    
    # Create a new colored point cloud
    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(vertices)
    
    # Generate random colors for instances
    unique_instances = np.unique(vertex_instance_labels)
    np.random.seed(color_seed)  # For reproducible colors
    color_map = {}
    # Convert background color from 0-255 range to 0-1 range for Open3D
    bg_color_normalized = [c / 255.0 for c in background_color]
    
    for instance_id in unique_instances:
        if instance_id == 0:
            # Background/no instance gets specified background color
            color_map[instance_id] = bg_color_normalized
        else:
            # Random RGB colors for instances (0-1 range for Open3D)
            color_map[instance_id] = np.random.rand(3)
    
    # Assign colors based on instance IDs
    colors = np.array([color_map[label] for label in vertex_instance_labels])
    pcd.colors = o3d.utility.Vector3dVector(colors)
    
    # Extract scene_id from path
    scene_id = os.path.basename(os.path.dirname(os.path.dirname(semantic_ply_path)))
    
    # Save the colored point cloud
    output_path = os.path.join(output_dir, f"{scene_id}_instance_colored_pcd.ply")
    os.makedirs(output_dir, exist_ok=True)
    o3d.io.write_point_cloud(output_path, pcd)
    
    print(f"Saved instance-colored point cloud to: {output_path}")
    print(f"Found {len(unique_instances)} unique instances")
    
    return vertex_instance_labels

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Annotate PLY files with instance IDs and optionally add random colors")
    parser.add_argument("--target_dir", type=str, default="/opt/raw/data/ScanNetPP/data/data", 
                       help="Directory containing scene data")
    parser.add_argument("--output_dir", type=str, default="/opt/processed/data/ScanNetPP/instance_ply",
                       help="Output directory for processed PLY files")
    parser.add_argument("--scene_ids", nargs="+", default=None,
                       help="Specific scene IDs to process (default: process all)")
    parser.add_argument("--add_colors", action="store_true", default=False,
                       help="Add random colors based on instance IDs")
    parser.add_argument("--create_point_cloud", action="store_true", default=False,
                       help="Create colored point cloud using Open3D")
    parser.add_argument("--color_seed", type=int, default=42,
                       help="Random seed for color generation (default: 42)")
    parser.add_argument("--background_color", nargs=3, type=int, default=[128, 128, 128],
                       help="RGB color for background/no-instance vertices (default: 128 128 128)")
    
    args = parser.parse_args()
    
    target_dir = args.target_dir
    output_dir = args.output_dir
    
    # Check if target directory exists
    if not os.path.exists(target_dir):
        print(f"Error: Target directory does not exist: {target_dir}")
        exit(1)
    
    # Get scene IDs to process
    if args.scene_ids:
        scene_ids = args.scene_ids
        print(f"Processing specified scenes: {scene_ids}")
    else:
        scene_ids = sorted([f.name for f in os.scandir(target_dir) if f.is_dir()])
        print(f"Found {len(scene_ids)} scenes to process")

    for scene_id in tqdm.tqdm(scene_ids):
        print(f"\nProcessing scene: {scene_id}")
        semantic_ply_path = os.path.join(target_dir, scene_id, "scans", "mesh_aligned_0.05_semantic.ply")
        segments_anno_path = os.path.join(target_dir, scene_id, "scans", "segments_anno.json")
        segments_path = os.path.join(target_dir, scene_id, "scans", "segments.json")
        # segments.json is optional (only needed when segGroups store segment ids
        # rather than vertex indices); pass None when absent.
        if not os.path.exists(segments_path):
            segments_path = None

        if not os.path.exists(semantic_ply_path):
            print(f"  Warning: Semantic PLY not found: {semantic_ply_path}")
            continue

        if not os.path.exists(segments_anno_path):
            print(f"  Warning: Segments annotation not found: {segments_anno_path}")
            continue
        
        try:
            # Use the plyfile approach (PLY with instance IDs and optionally colors)
            print(f"  Creating PLY with instance IDs{' and colors' if args.add_colors else ''}...")
            vertex_labels, face_labels = annotate_ply_with_instances_plyfile(
                semantic_ply_path, segments_anno_path, segments_path, output_dir, add_random_colors=args.add_colors, color_seed=args.color_seed, background_color=args.background_color
            )
            
            # Optionally create colored point cloud using Open3D
            if args.create_point_cloud:
                print(f"  Creating colored point cloud...")
                create_colored_point_cloud(semantic_ply_path, segments_anno_path, output_dir, color_seed=args.color_seed, background_color=args.background_color)
                
        except Exception as e:
            print(f"  Error processing scene {scene_id}: {str(e)}")
            continue

    print(f"\nProcessing completed. Results saved to: {output_dir}")
    print(f"\nUsage examples:")
    print(f"  # Basic processing without colors:")
    print(f"  python {__file__} --target_dir /path/to/data --output_dir /path/to/output")
    print(f"  # With random colors:")
    print(f"  python {__file__} --target_dir /path/to/data --output_dir /path/to/output --add_colors")
    print(f"  # With custom color seed and background color:")
    print(f"  python {__file__} --add_colors --color_seed 123 --background_color 64 64 64")
    print(f"  # Also create point cloud:")
    print(f"  python {__file__} --target_dir /path/to/data --output_dir /path/to/output --add_colors --create_point_cloud")
    print(f"  # Process specific scenes:")
    print(f"  python {__file__} --scene_ids 0cf2e9402d 1a2b3c4d5e --add_colors")
    print(f"  # Full example with all options:")
    print(f"  python {__file__} --target_dir ./data --output_dir ./output --scene_ids 0cf2e9402d --add_colors --create_point_cloud --color_seed 100 --background_color 0 0 0")
