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

def main():
    # Check if data exists
    if not os.path.exists(os.path.join(config.DATA_DIR, 'trainLabels.csv')):
        print(f"Data not found! Please ensure data is in {config.DATA_DIR} and 'trainLabels.csv' exists.")
        return

    # Dataset and Loaders
    train_dataset = DiabeticRetinopathyDataset(
        csv_file=os.path.join(config.DATA_DIR, 'trainLabels.csv'),
        root_dir=os.path.join(config.DATA_DIR, 'train'),
        transform=get_transforms(split='train')
    )
    
    # Simple split for demo purposes (in reality, you should have a separate validation set/csv)
    # Here we just use the same dataset for demo if no val csv exists
    # Or split it:
    train_size = int(0.8 * len(train_dataset))
    val_size = len(train_dataset) - train_size
    train_set, val_set = torch.utils.data.random_split(train_dataset, [train_size, val_size])
    
    # We need to update transform for val_set to use validation transforms (no augmentation)
    # This is a bit tricky with random_split, so for strictness we might want to implement a custom split or separate csvs.
    # For this MVP, we will accept that val_set keeps the train transforms or just create a new dataset instance for val if we had indices.
    # To keep it simple: just use raw standard split, data augmentation on val is not fatal for a demo, but let's try to do it right.
    # A cleaner way using indices:
    # indices = list(range(len(train_dataset)))
    # ... split indices ...
    # train_sub = torch.utils.data.Subset(train_dataset, train_idx)
    # val_sub = torch.utils.data.Subset(DiabeticRetinopathyDataset(..., transform=val_transform), val_idx)
    
    # Re-initializing for clean val transforms
    val_dataset = DiabeticRetinopathyDataset(
         csv_file=os.path.join(config.DATA_DIR, 'trainLabels.csv'),
         root_dir=os.path.join(config.DATA_DIR, 'train'),
         transform=get_transforms(split='val')
    )
    
    # Seed for reproducibility of split
    generator = torch.Generator().manual_seed(42)
    train_set, _ = torch.utils.data.random_split(train_dataset, [train_size, val_size], generator=generator)
    _, val_set = torch.utils.data.random_split(val_dataset, [train_size, val_size], generator=generator)

    train_loader = DataLoader(train_set, batch_size=config.BATCH_SIZE, shuffle=True, num_workers=2)
    val_loader = DataLoader(val_set, batch_size=config.BATCH_SIZE, shuffle=False, num_workers=2)

    # Model Setup
    device = config.DEVICE
    print(f"Using device: {device}")
    
    model = get_model(pretrained=True).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=config.LEARNING_RATE)

    # Training Loop
    best_acc = 0.0
    
    print("Starting training...")
    for epoch in range(config.NUM_EPOCHS):
        train_loss, train_acc = train_one_epoch(model, train_loader, criterion, optimizer, device)
        val_loss, val_acc = validate(model, val_loader, criterion, device)
        
        print(f"Epoch [{epoch+1}/{config.NUM_EPOCHS}]")
        print(f"Train Loss: {train_loss:.4f} | Train Acc: {train_acc:.2f}%")
        print(f"Val Loss: {val_loss:.4f} | Val Acc: {val_acc:.2f}%")
        
        if val_acc > best_acc:
            best_acc = val_acc
            torch.save(model.state_dict(), config.MODEL_SAVE_PATH)
            print(f"Saved best model with acc: {best_acc:.2f}%")
            
    print("Training complete.")

if __name__ == '__main__':
    main()
