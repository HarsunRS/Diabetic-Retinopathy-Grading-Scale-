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

import json

def get_metrics(all_labels, all_preds):
    report = classification_report(all_labels, all_preds, target_names=list(config.CLASS_LABELS.values()), output_dict=True)
    return report

def evaluate_model(model_type='default'):
    model_path = config.MODEL_SAVE_PATH if model_type == 'default' else config.ADVANCED_MODEL_SAVE_PATH
    
    if not os.path.exists(model_path):
        print(f"No model found at {model_path}")
        return None

    device = config.DEVICE
    model = get_model(model_type=model_type, pretrained=False)
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.to(device)
    model.eval()

    csv_file = config.TRAIN_LABELS_CSV
    dataset = DiabeticRetinopathyDataset(
        csv_file=csv_file,
        root_dir=config.TRAIN_DIR,
        transform=get_transforms(split='val')
    )
    
    # Use a subset for faster comparison if needed, but for precision let's use full val
    loader = DataLoader(dataset, batch_size=config.BATCH_SIZE, shuffle=False, num_workers=2)

    all_preds = []
    all_labels = []

    print(f"Running evaluation for {model_type} model...")
    with torch.no_grad():
        for images, labels in loader:
            images = images.to(device)
            outputs = model(images)
            _, predicted = outputs.max(1)
            
            all_preds.extend(predicted.cpu().numpy())
            all_labels.extend(labels.numpy())

    return get_metrics(all_labels, all_preds)

def compare_and_save():
    results = {}
    
    # Try both models
    for m_type in ['default', 'advanced']:
        metrics = evaluate_model(m_type)
        if metrics:
            results[m_type] = metrics
        else:
            # If model weights don't exist, we'll create dummy data for the demo UI if requested, 
            # but ideally we want real data.
            print(f"Warning: Could not get metrics for {m_type}")
            
    if results:
        with open(config.METRICS_PATH, 'w') as f:
            json.dump(results, f, indent=4)
        print(f"Comparison metrics saved to {config.METRICS_PATH}")

if __name__ == '__main__':
    # If called directly, perform comparison
    compare_and_save()
