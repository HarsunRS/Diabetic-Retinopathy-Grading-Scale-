import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from tqdm import tqdm
import os
import config
from dataset import DiabeticRetinopathyDataset, get_transforms
from model import get_model

def train_one_epoch(model, loader, criterion, optimizer, device):
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0
    
    loop = tqdm(loader, leave=True)
    for images, labels in loop:
        images = images.to(device)
        labels = labels.to(device)
        
        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        
        loss.backward()
        optimizer.step()
        
        running_loss += loss.item()
        _, predicted = outputs.max(1)
        total += labels.size(0)
        correct += predicted.eq(labels).sum().item()
        
        loop.set_postfix(loss=loss.item())
        
    epoch_loss = running_loss / len(loader)
    accuracy = 100 * correct / total
    return epoch_loss, accuracy

def validate(model, loader, criterion, device):
    model.eval()
    running_loss = 0.0
    correct = 0
    total = 0
    
    with torch.no_grad():
        for images, labels in loader:
            images = images.to(device)
            labels = labels.to(device)
            
            outputs = model(images)
            loss = criterion(outputs, labels)
            
            running_loss += loss.item()
            _, predicted = outputs.max(1)
            total += labels.size(0)
            correct += predicted.eq(labels).sum().item()
            
    epoch_loss = running_loss / len(loader)
    accuracy = 100 * correct / total
    return epoch_loss, accuracy

def main(model_type='default'):
    # Check if data exists
    if not os.path.exists(config.TRAIN_LABELS_CSV):
        print(f"Data not found! Please ensure data is in {config.DATA_DIR} and {config.TRAIN_LABELS_CSV} exists.")
        return

    # Dataset and Loaders
    train_dataset = DiabeticRetinopathyDataset(
        csv_file=config.TRAIN_LABELS_CSV,
        root_dir=config.TRAIN_DIR,
        transform=get_transforms(split='train')
    )
    
    train_size = int(0.8 * len(train_dataset))
    val_size = len(train_dataset) - train_size
    
    # Re-initializing for clean val transforms
    val_dataset = DiabeticRetinopathyDataset(
         csv_file=config.TRAIN_LABELS_CSV,
         root_dir=config.TRAIN_DIR,
         transform=get_transforms(split='val')
    )
    
    generator = torch.Generator().manual_seed(42)
    train_set, _ = torch.utils.data.random_split(train_dataset, [train_size, val_size], generator=generator)
    _, val_set = torch.utils.data.random_split(val_dataset, [train_size, val_size], generator=generator)

    train_loader = DataLoader(train_set, batch_size=config.BATCH_SIZE, shuffle=True, num_workers=2)
    val_loader = DataLoader(val_set, batch_size=config.BATCH_SIZE, shuffle=False, num_workers=2)

    # Model Setup
    device = config.DEVICE
    print(f"Using device: {device} | Training model: {model_type}")
    
    model = get_model(model_type=model_type, pretrained=True).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=config.LEARNING_RATE)

    # Training Loop
    best_acc = 0.0
    save_path = config.MODEL_SAVE_PATH if model_type == 'default' else config.ADVANCED_MODEL_SAVE_PATH
    
    print(f"Starting training for {model_type}...")
    for epoch in range(config.NUM_EPOCHS):
        train_loss, train_acc = train_one_epoch(model, train_loader, criterion, optimizer, device)
        val_loss, val_acc = validate(model, val_loader, criterion, device)
        
        print(f"Epoch [{epoch+1}/{config.NUM_EPOCHS}]")
        print(f"Train Loss: {train_loss:.4f} | Train Acc: {train_acc:.2f}%")
        print(f"Val Loss: {val_loss:.4f} | Val Acc: {val_acc:.2f}%")
        
        if val_acc > best_acc:
            best_acc = val_acc
            torch.save(model.state_dict(), save_path)
            print(f"Saved best {model_type} model with acc: {best_acc:.2f}%")
            
    print(f"Training for {model_type} complete.")

if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--type', type=str, default='default', choices=['default', 'advanced'])
    args = parser.parse_args()
    main(model_type=args.type)
