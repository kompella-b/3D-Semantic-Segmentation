'''
CS 5330 : Pattern Recognition and Computer Vision
Final Project
Team Members: 
    - Bhanu Sreemayi Kompella
    - Bhuvan Nallamothu
    - Anish Yalavarthi
'''

import os
import cv2
import numpy as np
from pathlib import Path
from ultralytics import YOLO
import matplotlib.pyplot as plt
from cityscapesscripts.evaluation.evalPixelLevelSemanticLabeling import evaluateImgLists

# Setting paths for dataset, model, and output directory
CITYSCAPES_ROOT = "/cityscapes" 
MODEL_PATH = "runs/train/cityscapes_exp/weights/best.pt"  # Path to trained YOLOv8 model
OUTPUT_DIR = "segmentation_outputs"  # Directory to save segmentation results
os.makedirs(OUTPUT_DIR, exist_ok=True)  # Create output directory if it doesn't exist

# Load the YOLOv8 model
model = YOLO(MODEL_PATH)

# Define class mapping for Cityscapes dataset
CLASS_MAP = {
    0: 26,  # YOLO class 0 maps to Cityscapes car (ID 26)
    1: 24,  # YOLO class 1 maps to Cityscapes person (ID 24)
    2: 25   # YOLO class 2 maps to Cityscapes bicycle (ID 25)
}
CLASS_NAMES = {26: 'car', 24: 'person', 25: 'bicycle'}  # Human-readable class names

def preprocess_image(image_path):
    """
    Preprocess an image for inference by loading and converting to RGB.
    
    Args:
        image_path (str): Path to the input image.
    
    Returns:
        numpy.ndarray: Preprocessed image in RGB format.
    """
    # Loading image in BGR format
    img = cv2.imread(image_path)
    # Convert to RGB for consistency with model input
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    return img_rgb

def compute_iou_per_class(pred_map, gt_map, class_ids):
    """
    Compute Intersection over Union (IoU) for each class.
    
    Args:
        pred_map (numpy.ndarray): Predicted segmentation map.
        gt_map (numpy.ndarray): Ground truth segmentation map.
        class_ids (iterable): List of class IDs to evaluate.
    
    Returns:
        dict: IoU scores for each class ID.
    """

    iou_scores = {}
    for class_id in class_ids:
        # Create binary masks for the class
        pred_mask = (pred_map == class_id).astype(np.uint8)
        gt_mask = (gt_map == class_id).astype(np.uint8)
        
        # Compute intersection and union
        intersection = np.logical_and(pred_mask, gt_mask).sum()
        union = np.logical_or(pred_mask, gt_mask).sum()
        
        # Handle case where there is no prediction or ground truth
        iou_scores[class_id] = intersection / union if union > 0 else 0.0
    return iou_scores

def segment_image(image_path, output_path, gt_path):
    """
    Perform segmentation on an image, save results, and compute IoU.
    
    Args:
        image_path (str): Path to the input image.
        output_path (str): Path to save the visualization output.
        gt_path (str): Path to the ground truth segmentation map.
    
    Returns:
        tuple: (overlay image, segmentation map, IoU scores)
    """
    # Preprocess the image
    img = preprocess_image(image_path)
    # Run inference with YOLOv8
    results = model(img, imgsz=1024)
    
    if results[0].masks is not None:
        # Extract masks and class IDs from results
        masks = results[0].masks.data.cpu().numpy()
        classes = results[0].boxes.cls.cpu().numpy()
        
        # Initialize segmentation map
        seg_map = np.zeros((img.shape[0], img.shape[1]), dtype=np.uint8)
        # Populate segmentation map with class IDs
        for i, mask in enumerate(masks):
            # Resize mask to match image dimensions
            mask = cv2.resize(mask, (img.shape[1], img.shape[0]), interpolation=cv2.INTER_NEAREST)
            class_id = int(classes[i])
            seg_map[mask > 0] = CLASS_MAP[class_id]
        
        # Save predicted segmentation map
        cv2.imwrite(output_path.replace('.png', '_pred.png'), seg_map)
        
        # Load ground truth segmentation map
        gt_map = cv2.imread(gt_path, cv2.IMREAD_GRAYSCALE)
        
        # Compute IoU for each class
        iou_scores = compute_iou_per_class(seg_map, gt_map, CLASS_MAP.values())
        
        # Create colored visualization
        colored_seg = np.zeros_like(img)
        colors = {26: [0, 0, 255], 24: [255, 0, 0], 25: [0, 255, 0]}  # BGR: car=red, person=blue, bicycle=green
        for cid, color in colors.items():
            colored_seg[seg_map == cid] = color
        # Blend original image with segmentation overlay
        overlay = cv2.addWeighted(img, 0.7, colored_seg, 0.3, 0)
        
        # Save visualization
        cv2.imwrite(output_path, cv2.cvtColor(overlay, cv2.COLOR_RGB2BGR))
        return overlay, seg_map, iou_scores
    else:
        print(f"No objects detected in {image_path}")
        return img, None, None

def process_validation_images(image_dir, max_images=10):
    """
    Process a set of validation images and compute average IoU metrics.
    
    Args:
        image_dir (str): Directory containing validation images.
        max_images (int): Maximum number of images to process. Default is 10.
    
    Returns:
        tuple: (list of prediction files, list of ground truth files, average IoU per class, mIoU)
    """
    # Collecting image paths
    image_paths = list(Path(image_dir).glob("**/*.png"))[:max_images]
    pred_files = []
    gt_files = []
    iou_results = {26: [], 24: [], 25: []}  # Store IoU scores for each class
    
    for img_path in image_paths:
        print(f"Processing {img_path}")
        output_path = os.path.join(OUTPUT_DIR, f"seg_{img_path.name}")
        # Derive ground truth path from image path
        gt_path = str(img_path).replace('leftImg8bit', 'gtFine').replace('_leftImg8bit.png', '_gtFine_labelIds.png')
        
        # Perform segmentation and get results
        overlay, seg_map, iou_scores = segment_image(str(img_path), output_path, gt_path)
        
        if seg_map is not None:
            # Store prediction and ground truth file paths
            pred_files.append(output_path.replace('.png', '_pred.png'))
            gt_files.append(gt_path)
            
            # Log IoU scores
            if iou_scores:
                print(f"IoU for {img_path.name}:")
                for class_id, iou in iou_scores.items():
                    print(f"  {CLASS_NAMES[class_id]}: {iou:.4f}")
                    iou_results[class_id].append(iou)
                mIoU = np.mean(list(iou_scores.values()))
                print(f"  mIoU: {mIoU:.4f}")
        
        # Visualize and save plot
        plt.figure(figsize=(12, 8))
        plt.imshow(overlay)
        plt.axis('off')
        plt.title(f"Segmentation: {img_path.name}")
        plt.savefig(os.path.join(OUTPUT_DIR, f"plot_{img_path.name}"))
        plt.close()
    
    # Compute average IoU per class
    avg_iou = {}
    for class_id in iou_results:
        avg_iou[class_id] = np.mean(iou_results[class_id]) if iou_results[class_id] else 0.0
    # Compute mean IoU (mIoU) across classes with non-zero IoU
    mIoU = np.mean([avg_iou[cid] for cid in avg_iou if avg_iou[cid] > 0])
    
    print("\nAverage IoU per class:")
    for class_id, iou in avg_iou.items():
        print(f"  {CLASS_NAMES[class_id]}: {iou:.4f}")
    print(f"Average mIoU: {mIoU:.4f}")
    
    return pred_files, gt_files, avg_iou, mIoU

def evaluate_miou(pred_files, gt_files):
    """
    Evaluate mIoU using the Cityscapes evaluation script.
    
    Args:
        pred_files (list): List of predicted segmentation map file paths.
        gt_files (list): List of ground truth segmentation map file paths.
    """
    from cityscapesscripts.evaluation.evalPixelLevelSemanticLabeling import main as eval_main
    import sys
    # Pass prediction and ground truth lists to Cityscapes evaluation script
    sys.argv = ['evalPixelLevelSemanticLabeling', '--prediction_list', ','.join(pred_files), '--groundTruth_list', ','.join(gt_files)]
    eval_main()

if __name__ == "__main__":
    # Define directory for validation images
    image_dir = os.path.join(CITYSCAPES_ROOT, "leftImg8bit", "val")
    # Process validation images and compute metrics
    pred_files, gt_files, avg_iou, mIoU = process_validation_images(image_dir, max_images=10)
    if pred_files and gt_files:
        print("\nRunning Cityscapes evaluation script...")
        # Run Cityscapes evaluation
        evaluate_miou(pred_files, gt_files)