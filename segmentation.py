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
import torch
from PIL import Image
from torchvision import models, transforms as T
from tqdm import tqdm

# Set device to GPU if available, otherwise CPU
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# Define paths for input and output data
image_folder = "C:/Users/sreek/OneDrive/Documents/PatternRecognitionAndComputerVision/Final Project/KITTI/data_object_image_2/testing/image_2"
lidar_folder = "C:/Users/sreek/OneDrive/Documents/PatternRecognitionAndComputerVision/Final Project/KITTI/data_object_velodyne/training/velodyne"
calib_folder = "C:/Users/sreek/OneDrive/Documents/PatternRecognitionAndComputerVision/Final Project/KITTI/data_object_calib/training/calib"
output_folder = "C:/Users/sreek/OneDrive/Documents/PatternRecognitionAndComputerVision/Final Project/Segmentations"

# Define custom DeepLabV3 model for segmentation
class FusedDeepLab(torch.nn.Module):
    def __init__(self, input_channels=8, num_classes=4):
        super().__init__()
        # Initialize DeepLabV3 with ResNet101 backbone
        self.model = models.segmentation.deeplabv3_resnet101(pretrained=False, num_classes=num_classes)
        # Modify first conv layer to accept custom input channels
        self.model.backbone.conv1 = torch.nn.Conv2d(input_channels, 64, kernel_size=7, stride=2, padding=3, bias=False)
    
    def forward(self, x):
        # Forward pass through the model
        return self.model(x)['out']

# Initialize model and set to evaluation mode
model = FusedDeepLab().to(device)
model.eval()

# Define normalization transform for input data
normalize = T.Normalize(mean=[0.485]*8, std=[0.229]*8)  # Placeholder normalization, adjust based on actual channel statistics

# Function to load KITTI calibration data
def load_kitti_calib(calib_path):
    """Load calibration matrices from KITTI calibration file."""
    def read_matrix(line):
        # Parse a line into a matrix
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

# Function to project LiDAR points to image plane
def project_lidar_to_image(lidar_points, P2, R0_rect, Tr_velo_to_cam):
    """Project LiDAR points onto the image plane."""
    # Convert LiDAR points to homogeneous coordinates
    pts_hom = np.hstack((lidar_points[:, :3], np.ones((lidar_points.shape[0], 1))))  # [N, 4]

    # Transform LiDAR points to camera coordinates
    pts_cam = (Tr_velo_to_cam @ pts_hom.T).T  # [N, 4]
    pts_cam = (R0_rect @ pts_cam[:, :3].T).T  # [N, 3]

    # Filter points in front of the camera
    mask = pts_cam[:, 2] > 0
    pts_cam = pts_cam[mask]
    lidar_points = lidar_points[mask]

    # Project to 2D image plane
    img_pts = (P2 @ np.hstack((pts_cam, np.ones((pts_cam.shape[0], 1)))).T).T
    img_pts = img_pts[:, :2] / img_pts[:, 2, None]
    return img_pts, lidar_points

# Function to fuse LiDAR and RGB data into a polar grid
def fuse_lidar_rgb(lidar_points, rgb_img, P2, R0_rect, Tr, H=64, W=512):
    """Create a fused input grid combining LiDAR and RGB data."""
    # Initialize grid with 8 channels (x, y, z, intensity, distance, R, G, B)
    grid = np.zeros((H, W, 8), dtype=np.float32)
    # Extract LiDAR features
    x, y, z, intensity = lidar_points[:, 0], lidar_points[:, 1], lidar_points[:, 2], lidar_points[:, 3]
    # Calculate distance, azimuth, and elevation
    d = np.sqrt(x**2 + y**2 + z**2)
    az = np.degrees(np.arctan2(y, x))
    el = np.degrees(np.arcsin(z / d))
    # Map to grid indices
    az_idx = ((az + 45) / 90 * W).astype(int)
    el_idx = ((el + 15) / 30 * H).astype(int)

    # Project LiDAR points to image
    img_pts, valid_lidar = project_lidar_to_image(lidar_points, P2, R0_rect, Tr)
    # Filter valid grid indices
    valid = (az_idx >= 0) & (az_idx < W) & (el_idx >= 0) & (el_idx < H)
    az_idx = az_idx[valid]
    el_idx = el_idx[valid]
    # Convert RGB image to numpy array
    rgb_img = np.array(rgb_img)

    # Populate grid with LiDAR and RGB data
    for i in range(len(az_idx)):
        u, v = img_pts[i].astype(int)
        if 0 <= u < rgb_img.shape[1] and 0 <= v < rgb_img.shape[0]:
            # Assign LiDAR features and normalized RGB values
            grid[el_idx[i], az_idx[i], :5] = [x[i], y[i], z[i], intensity[i], d[i]]
            grid[el_idx[i], az_idx[i], 5:] = rgb_img[v, u] / 255.0
    return grid

# Main processing loop
image_files = [f for f in os.listdir(image_folder) if f.endswith('.png')]

print(f"Processing {len(image_files)} images")
for file in tqdm(image_files):
    # Extract frame ID from filename
    frame_id = os.path.splitext(file)[0]

    # Define paths for image, LiDAR, and calibration files
    img_path = os.path.join(image_folder, f"{frame_id}.png")
    lidar_path = os.path.join(lidar_folder, f"{frame_id}.bin")
    calib_path = os.path.join(calib_folder, f"{frame_id}.txt")

    # Skip if LiDAR or calibration files are missing
    if not os.path.exists(lidar_path) or not os.path.exists(calib_path):
        continue

    # Load image and LiDAR data
    image = Image.open(img_path).convert('RGB')
    lidar = np.fromfile(lidar_path, dtype=np.float32).reshape(-1, 4)
    # Load calibration matrices
    P2, R0, Tr = load_kitti_calib(calib_path)
    
    # Generate fused input grid
    grid = fuse_lidar_rgb(lidar, image, P2, R0, Tr)  # [64, 512, 8]
    # Convert grid to tensor and prepare for model input
    input_tensor = torch.tensor(grid.transpose(2, 0, 1)).unsqueeze(0).float().to(device)
    input_tensor = normalize(input_tensor[0]).unsqueeze(0)  # Apply normalization

    # Perform inference
    with torch.no_grad():
        output = model(input_tensor)
        # Get predicted segmentation map
        prediction = torch.argmax(output, dim=1).cpu().numpy()[0]

    # Save segmentation output
    np.save(os.path.join(output_folder, f"{frame_id}.npy"), prediction)
    print(f"Saved {frame_id}")

print("Done.")