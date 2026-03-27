'''
CS 5330 : Pattern Recognition and Computer Vision
Final Project
Team Members: 
    - Bhanu Sreemayi Kompella
    - Bhuvan Nallamothu
    - Anish Yalavarthi
'''

# Import the YOLO class from the ultralytics library
from ultralytics import YOLO

# Load the model
# Initialize a YOLO model with the pretrained 'yolov8n-seg.pt' weights
model = YOLO('yolov8n-seg.pt')

# Training the model
model.train(
    data='cityscapes.yaml',  
    epochs=50,               # (50 iterations over the dataset)
    imgsz=1024,              # Input image size (downscaled from Cityscapes' 2048x1024 for faster training)
    batch=8,                 # Batch size
    device='cpu',            # Using CPU
    patience=5,              # Early stopping patience
    project='runs/train',    
    name='cityscapes_exp'    
)