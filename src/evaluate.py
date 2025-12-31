import torch
from sklearn.metrics import classification_report, confusion_matrix
import seaborn as sns
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np
from torch.utils.data import DataLoader
import os
import config
from dataset import DiabeticRetinopathyDataset, get_transforms
from model import get_model

def evaluate():
    if not os.path.exists(config.MODEL_SAVE_PATH):
        print(f"No model found at {config.MODEL_SAVE_PATH}")
        return

    device = config.DEVICE
    model = get_model(pretrained=False) # Load structure
    model.load_state_dict(torch.load(config.MODEL_SAVE_PATH, map_location=device))
    model.to(device)
    model.eval()

    # Use validation or test set
    csv_file = os.path.join(config.DATA_DIR, 'trainLabels.csv') # Using train for demo split if test not available
    # Ideally should use a separate test csv
    
    dataset = DiabeticRetinopathyDataset(
        csv_file=csv_file,
        root_dir=os.path.join(config.DATA_DIR, 'train'),
        transform=get_transforms(split='val')
    )
    
    loader = DataLoader(dataset, batch_size=config.BATCH_SIZE, shuffle=False, num_workers=2)

    all_preds = []
    all_labels = []

    print("Running evaluation...")
    with torch.no_grad():
        for images, labels in loader:
            images = images.to(device)
            outputs = model(images)
            _, predicted = outputs.max(1)
            
            all_preds.extend(predicted.cpu().numpy())
            all_labels.extend(labels.numpy())

    # Metrics
    print("\nClassification Report:")
    report = classification_report(all_labels, all_preds, target_names=list(config.CLASS_LABELS.values()))
    print(report)

    # Confusion Matrix
    cm = confusion_matrix(all_labels, all_preds)
    plt.figure(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt='d', xticklabels=list(config.CLASS_LABELS.values()), yticklabels=list(config.CLASS_LABELS.values()))
    plt.xlabel('Predicted')
    plt.ylabel('True')
    plt.title('Confusion Matrix')
    plt.savefig('confusion_matrix.png')
    print("Confusion matrix saved as 'confusion_matrix.png'")

if __name__ == '__main__':
    evaluate()
