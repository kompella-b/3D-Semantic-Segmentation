'''
CS 5330 : Pattern Recognition and Computer Vision
Final Project
Team Members:
    Anish Yalavarthi
    Bhuvan Nallamothu
    Bhanu Sreemayi Kompella
'''

import os
import numpy as np
from PIL import Image
from tqdm import tqdm

# Define KITTI dataset directories
image_dir = "C:/Users/sreek/OneDrive/Documents/PatternRecognitionAndComputerVision/Final Project/KITTI/data_object_image_2/training/image_2"
lidar_dir = "C:/Users/sreek/OneDrive/Documents/PatternRecognitionAndComputerVision/Final Project/KITTI/data_object_velodyne/training/velodyne"
calib_dir = "C:/Users/sreek/OneDrive/Documents/PatternRecognitionAndComputerVision/Final Project/KITTI/data_object_calib/training/calib"
label_dir = "C:/Users/sreek/OneDrive/Documents/PatternRecognitionAndComputerVision/Final Project/KITTI/data_object_label_2/training/label_2"

# Define output directories for processed data
output_input_dir = "C:/Users/sreek/OneDrive/Documents/PatternRecognitionAndComputerVision/Final Project/Fused_inputs"
output_label_dir = "C:/Users/sreek/OneDrive/Documents/PatternRecognitionAndComputerVision/Final Project/labels"
# Create output directories if they don't exist
os.makedirs(output_input_dir, exist_ok=True)
os.makedirs(output_label_dir, exist_ok=True)

# Define class mappings and number of classes
CLASS_NAMES = {'Car': 1, 'Pedestrian': 2, 'Cyclist': 3}
NUM_CLASSES = len(CLASS_NAMES) + 1  # Include background class (0)

def load_kitti_calib(calib_path):
    """Load calibration matrices from KITTI calibration file."""
    def read_matrix(line):
        # Parse a line from the calibration file into a matrix
        return np.array([float(x) for x in line.split()[1:]]).reshape(3, -1)
    with open(calib_path, 'r') as f:
        lines = f.readlines()
    # Extract projection matrix (P2), rectification matrix (R0), and transformation matrix (Tr)
    P2 = read_matrix(lines[2])
    R0 = np.eye(4)
    R0[:3, :3] = read_matrix(lines[4])
    Tr = np.eye(4)
    Tr[:3, :] = read_matrix(lines[5])
    return P2, R0[:3, :3], Tr[:3]

def read_kitti_labels(label_file):
    """Read object labels from KITTI label file."""
    boxes = []
    with open(label_file, 'r') as f:
        for line in f.readlines():
            parts = line.strip().split()
            cls = parts[0]
            if cls in CLASS_NAMES:
                # Extract dimensions, position, and rotation
                h, w, l = map(float, parts[8:11])
                x, y, z = map(float, parts[11:14])
                ry = float(parts[14])
                boxes.append({'class': CLASS_NAMES[cls], 'center': (x, y, z), 'size': (l, w, h), 'ry': ry})
    return boxes

def check_point_in_box(pt, center, size, ry):
    """Check if a 3D point lies within a rotated 3D bounding box."""
    l, w, h = size
    x, y, z = pt - center
    # Rotate point to align with box orientation
    cosa, sina = np.cos(-ry), np.sin(-ry)
    x_rot = cosa * x - sina * z
    z_rot = sina * x + cosa * z
    # Check if point is within box boundaries
    return (
        abs(x_rot) <= l / 2 and
        abs(y) <= h / 2 and
        abs(z_rot) <= w / 2
    )

def project_lidar_to_image(lidar_points, P2, R0_rect, Tr_velo_to_cam):
    """Project LiDAR points onto the image plane."""
    # Convert LiDAR points to homogeneous coordinates
    pts_hom = np.hstack((lidar_points[:, :3], np.ones((lidar_points.shape[0], 1))))
    # Transform to camera coordinates
    pts_cam = (Tr_velo_to_cam @ pts_hom.T).T
    # Apply rectification
    pts_cam = (R0_rect @ pts_cam[:, :3].T).T
    # Filter points in front of the camera
    mask = pts_cam[:, 2] > 0
    pts_cam = pts_cam[mask]
    lidar_points = lidar_points[mask]
    # Project to image plane
    img_pts = (P2 @ np.hstack((pts_cam, np.ones((pts_cam.shape[0], 1)))).T).T
    img_pts = img_pts[:, :2] / img_pts[:, 2, None]
    return img_pts, lidar_points

def generate_fused_input_label(frame_id):
    """Generate fused input and label grids for a single frame."""
    # Load RGB image
    image = Image.open(os.path.join(image_dir, f"{frame_id}.png")).convert("RGB")
    # Load LiDAR point cloud
    lidar = np.fromfile(os.path.join(lidar_dir, f"{frame_id}.bin"), dtype=np.float32).reshape(-1, 4)
    # Load calibration data
    P2, R0, Tr = load_kitti_calib(os.path.join(calib_dir, f"{frame_id}.txt"))
    # Load object labels
    boxes = read_kitti_labels(os.path.join(label_dir, f"{frame_id}.txt"))

    # Define grid dimensions
    H, W = 64, 512
    # Initialize fused input (8 channels: x, y, z, intensity, distance, R, G, B)
    fused = np.zeros((H, W, 8), dtype=np.float32)
    # Initialize label grid
    label_grid = np.zeros((H, W), dtype=np.int32)

    # Project LiDAR points to image
    img_pts, valid_lidar = project_lidar_to_image(lidar, P2, R0, Tr)

    # Extract LiDAR features
    x, y, z, intensity = valid_lidar[:, 0], valid_lidar[:, 1], valid_lidar[:, 2], valid_lidar[:, 3]
    # Calculate distance, azimuth, and elevation
    d = np.sqrt(x**2 + y**2 + z**2)
    az = np.degrees(np.arctan2(y, x))
    el = np.degrees(np.arcsin(z / d))
    # Map to grid indices
    az_idx = ((az + 45) / 90 * W).astype(int)
    el_idx = ((el + 15) / 30 * H).astype(int)

    # Load RGB image as numpy array
    rgb = np.array(image)

    # Populate fused input and label grids
    for i in range(len(az_idx)):
        if 0 <= az_idx[i] < W and 0 <= el_idx[i] < H:
            # Assign LiDAR features (x, y, z, intensity, distance)
            fused[el_idx[i], az_idx[i], :5] = [x[i], y[i], z[i], intensity[i], d[i]]

            # Assign RGB values from image
            u, v = img_pts[i].astype(int)
            if 0 <= u < rgb.shape[1] and 0 <= v < rgb.shape[0]:
                fused[el_idx[i], az_idx[i], 5:] = rgb[v, u] / 255.0

            # Assign class labels based on 3D bounding boxes
            pt = np.array([x[i], y[i], z[i]])
            for box in boxes:
                if check_point_in_box(pt, np.array(box['center']), box['size'], box['ry']):
                    label_grid[el_idx[i], az_idx[i]] = box['class']
                    break

    # Save fused input and label grids
    np.save(os.path.join(output_input_dir, f"{frame_id}_input.npy"), fused)
    np.save(os.path.join(output_label_dir, f"{frame_id}_label.npy"), label_grid)

# Process all frames in the dataset
all_files = [f.split('.')[0] for f in os.listdir(image_dir) if f.endswith('.png')]
for frame_id in tqdm(all_files):
    try:
        generate_fused_input_label(frame_id)
    except Exception as e:
        # Log errors during processing
        print(f"Error processing {frame_id}: {e}")