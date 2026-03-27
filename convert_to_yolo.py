'''
CS 5330 : Pattern Recognition and Computer Vision
Final Project
Team Members: 
    - Bhanu Sreemayi Kompella
    - Bhuvan Nallamothu
    - Anish Yalavarthi
'''


import os
import json
from pathlib import Path
from cityscapesscripts.helpers.labels import labels, name2label
from PIL import Image
import numpy as np

def convert_poly_to_yolo(poly, img_width, img_height):
    """
    Convert polygon points to YOLO format (normalized x, y coordinates).
    
    Args:
        poly (list): List of [x, y] coordinates representing the polygon.
        img_width (int): Width of the image in pixels.
        img_height (int): Height of the image in pixels.
    
    Returns:
        list: Flattened list of normalized coordinates in YOLO format.
    """
    # Converting polygon to numpy array and ensure float64 for precision
    poly = np.array(poly, dtype=np.float64).reshape(-1, 2)
    # Normalize x coordinates by image width
    poly[:, 0] /= img_width
    # Normalize y coordinates by image height
    poly[:, 1] /= img_height
    # Flatten to a single list of coordinates
    return poly.flatten().tolist()

def create_yolo_annotations(cityscapes_root, split='train', output_dir='yolo_cityscapes'):
    """
    Convert Cityscapes annotations to YOLO format and saves them.
    
    Args:
        cityscapes_root (str): Root directory of the Cityscapes dataset.
        split (str): Dataset split to process ('train', 'val', etc.).
        output_dir (str): Directory to save YOLO annotations and images.
    """
    # Define paths for images and annotations
    img_dir = Path(cityscapes_root) / 'leftImg8bit' / split
    ann_dir = Path(cityscapes_root) / 'gtFine' / split
    out_dir = Path(output_dir) / split
    # Create output directory if it doesn't exist
    out_dir.mkdir(parents=True, exist_ok=True)

    # Define class mapping for relevant categories
    class_map = {
        'car': 0,        # Class ID for cars
        'person': 1,     # Class ID for pedestrians
        'bicycle': 2,    # Class ID for cyclists
    }

    # Iterate through each city directory in annotations
    for city in ann_dir.iterdir():
        if not city.is_dir():
            continue
        # Process each annotation file in the city directory
        for ann_file in city.glob('*_gtFine_polygons.json'):
            # Load annotation JSON
            with open(ann_file, 'r') as f:
                ann = json.load(f)
            
            # Derive image name from annotation file
            img_name = ann_file.name.replace('_gtFine_polygons.json', '_leftImg8bit.png')
            img_path = img_dir / city.name / img_name
            # Skip if corresponding image doesn't exist
            if not img_path.exists():
                continue

            # Getting mage dimensions for normalization
            img = Image.open(img_path)
            img_width, img_height = img.size

            # YOLO annotation file
            yolo_file = out_dir / city.name / ann_file.name.replace('_gtFine_polygons.json', '.txt')
            yolo_file.parent.mkdir(parents=True, exist_ok=True)

            # Write annotations in YOLO format
            with open(yolo_file, 'w') as f:
                for obj in ann['objects']:
                    label = obj['label']
                    # Skip objects not in class_map
                    if label not in class_map:
                        continue
                    class_id = class_map[label]
                    # Convert polygon to YOLO format
                    poly = convert_poly_to_yolo(obj['polygon'], img_width, img_height)
                    # Write class ID and normalized coordinates
                    f.write(f"{class_id} {' '.join(map(str, poly))}\n")

            # Copy image to output directory
            (out_dir / city.name).mkdir(exist_ok=True)
            os.system(f"cp {img_path} {out_dir / city.name / img_name}")

if __name__ == "__main__":
    # Root directory for Cityscapes dataset
    CITYSCAPES_ROOT = "/cityscapes"

    # Convert annotations for training split
    create_yolo_annotations(CITYSCAPES_ROOT, split='train', output_dir='yolo_cityscapes')

    # Convert annotations for validation split
    create_yolo_annotations(CITYSCAPES_ROOT, split='val', output_dir='yolo_cityscapes')