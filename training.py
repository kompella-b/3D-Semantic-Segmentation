'''
CS 5330 : Pattern Recognition and Computer Vision
Final Project
Team Members:
    Anish Yalavarthi
    Bhuvan Nallamothu
    Bhanu Sreemayi Kompella
'''

import os
import torch
from torch.utils.data import DataLoader, random_split
from torchvision.models.segmentation import deeplabv3_resnet101
import torch.nn.functional as F
from torch import nn, optim
import numpy as np
from torch.utils.data import Subset

# Custom dataset class for loading fused KITTI data
class FusedKITTIDataset(torch.utils.data.Dataset):
    def __init__(self, input_dir, label_dir, transform=None):
        # Initialize dataset with directories and optional transform
        self.input_dir = input_dir
        self.label_dir = label_dir
        self.transform = transform
        # Collect frame IDs where both input and label files exist
        self.frame_ids = [
            f.replace("_input.npy", "")
            for f in os.listdir(input_dir)
            if f.endswith("_input.npy") and os.path.exists(os.path.join(label_dir, f.replace("_input", "_label")))
        ]

    def __len__(self):
        # Return the total number of samples
        return len(self.frame_ids)

    def __getitem__(self, idx):
        # Load and preprocess a single sample
        frame_id = self.frame_ids[idx]
        input_path = os.path.join(self.input_dir, f"{frame_id}_input.npy")
        label_path = os.path.join(self.label_dir, f"{frame_id}_label.npy")

        try:
            # Load input and label numpy arrays
            x = np.load(input_path)
            y = np.load(label_path)
            # Convert to tensors and adjust dimensions (C, H, W)
            x = torch.tensor(x.transpose(2, 0, 1), dtype=torch.float32)
            y = torch.tensor(y, dtype=torch.long)
            return x, y

        except Exception as e:
            # Handle file loading errors
            raise FileNotFoundError(f"Skipping {frame_id} due to load error: {e}")

# Custom DeepLabV3 model with modified input channels
class FusedDeepLab(nn.Module):
    def __init__(self, in_channels=8, num_classes=3):
        super().__init__()
        # Initialize DeepLabV3 with ResNet101 backbone
        self.model = deeplabv3_resnet101(weights=None, num_classes=num_classes)
        # Modify the first conv layer to accept custom input channels
        self.model.backbone.conv1 = nn.Conv2d(in_channels, 64, kernel_size=7, stride=2, padding=3, bias=False)

    def forward(self, x):
        # Forward pass through the model
        return self.model(x)["out"]

# Function to compute Intersection over Union (IoU) metric
def compute_iou(preds, targets, num_classes):
    ious = []
    for cls in range(num_classes):
        # Calculate IoU for each class
        pred_mask = (preds == cls)
        true_mask = (targets == cls)
        intersection = (pred_mask & true_mask).sum().item()
        union = (pred_mask | true_mask).sum().item()
        iou = intersection / union if union > 0 else 0
        ious.append(iou)
    return ious

# Main training block
if __name__ == "__main__":
    # Configuration settings
    INPUT_DIR = "C:/Users/sreek/OneDrive/Documents/PatternRecognitionAndComputerVision/Final Project/Fused_inputs"
    LABEL_DIR = "C:/Users/sreek/OneDrive/Documents/PatternRecognitionAndComputerVision/Final Project/labels"
    NUM_CLASSES = 3  # Classes: Car (0), Pedestrian (1), Cyclist (2)
    EPOCHS = 4  # Number of training epochs
    BATCH_SIZE = 4  # Batch size for training
    VAL_SPLIT = 0.1  # Fraction of data for validation
    SAVE_PATH = "C:/Users/sreek/OneDrive/Documents/PatternRecognitionAndComputerVision/Final Project/fused_deeplab_3class.pth"

    # Initialize dataset and split into train/validation
    full_dataset = FusedKITTIDataset(INPUT_DIR, LABEL_DIR)
    # Limit dataset to 100 samples for faster processing
    full_dataset = Subset(full_dataset, range(100))
    val_size = int(VAL_SPLIT * len(full_dataset))
    train_size = len(full_dataset) - val_size
    train_ds, val_ds = random_split(full_dataset, [train_size, val_size])

    # Create data loaders for training and validation
    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True, num_workers=2)
    val_loader = DataLoader(val_ds, batch_size=1, shuffle=False)

    # Set up model, optimizer, and loss function
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = FusedDeepLab().to(device)
    optimizer = optim.Adam(model.parameters(), lr=1e-4)
    criterion = nn.CrossEntropyLoss()

    # Training loop
    for epoch in range(EPOCHS):
        model.train()  # Set model to training mode
        total_loss = 0
        for x, y in train_loader:
            # Move data to device
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()  # Clear gradients
            output = model(x)  # Forward pass
            loss = criterion(output, y)  # Compute loss
            loss.backward()  # Backward pass
            optimizer.step()  # Update weights
            total_loss += loss.item()

        # Print average loss for the epoch
        print(f"Epoch {epoch+1}/{EPOCHS} - Loss: {total_loss / len(train_loader):.4f}")

        # Validation loop
        model.eval()  # Set model to evaluation mode
        total_iou = []
        with torch.no_grad():  # Disable gradient computation
            for x_val, y_val in val_loader:
                x_val, y_val = x_val.to(device), y_val.to(device)
                output = model(x_val)  # Forward pass
                # Apply softmax and get predictions
                preds = torch.argmax(F.softmax(output, dim=1), dim=1)
                # Compute IoU for the batch
                ious = compute_iou(preds[0].cpu(), y_val[0].cpu(), NUM_CLASSES)
                total_iou.append(ious)

        # Calculate and print mean IoU per class
        mean_ious = torch.tensor(total_iou).mean(dim=0)
        print("Val IoU per class:")
        for i, cls_name in enumerate(["Car", "Pedestrian", "Cyclist"]):
            print(f"  {cls_name}: {mean_ious[i].item() * 100:.2f}%")
        print(f"Val Mean IoU: {mean_ious.mean().item() * 100:.2f}%")

        # Save the trained model
        torch.save(model.state_dict(), SAVE_PATH)
        print(f"Model saved to {SAVE_PATH}")