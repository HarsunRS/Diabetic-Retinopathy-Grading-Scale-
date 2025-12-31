import os
import pandas as pd
from PIL import Image
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
import torch
import config

class DiabeticRetinopathyDataset(Dataset):
    def __init__(self, csv_file, root_dir, transform=None):
        """
        Args:
            csv_file (string): Path to the csv file with annotations.
            root_dir (string): Directory with all the images.
            transform (callable, optional): Optional transform to be applied
                on a sample.
        """
        self.data_frame = pd.read_csv(csv_file)
        self.root_dir = root_dir
        self.transform = transform

    def __len__(self):
        return len(self.data_frame)

    def __getitem__(self, idx):
        if torch.is_tensor(idx):
            idx = idx.tolist()

        img_name = os.path.join(self.root_dir, self.data_frame.iloc[idx, 0] + '.jpg')
        # Handle case where extension might be included in csv or different
        if not os.path.exists(img_name):
             img_name = os.path.join(self.root_dir, self.data_frame.iloc[idx, 0] + '.jpeg')

        try:
            image = Image.open(img_name).convert('RGB')
        except FileNotFoundError:
             # Fallback or error handling
             print(f"File not found: {img_name}")
             # Return a black image or handle appropriately. 
             # For now, let's create a dummy image to avoid crashing the loader, 
             # but in real training, this data point should be cleaned.
             image = Image.new('RGB', config.IMAGE_SIZE)
        
        label = int(self.data_frame.iloc[idx, 1])

        if self.transform:
            image = self.transform(image)

        return image, label

def get_transforms(split='train'):
    if split == 'train':
        return transforms.Compose([
            transforms.Resize(config.IMAGE_SIZE),
            transforms.RandomHorizontalFlip(),
            transforms.RandomRotation(10),
            transforms.ColorJitter(brightness=0.2, contrast=0.2),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ])
    else:
        return transforms.Compose([
            transforms.Resize(config.IMAGE_SIZE),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ])

if __name__ == '__main__':
    # Test the dataset
    # Create dummy csv and directory for testing
    import shutil
    
    os.makedirs('temp_data', exist_ok=True)
    df = pd.DataFrame({'image': ['img1', 'img2'], 'level': [0, 1]})
    df.to_csv('temp_data/trainLabels.csv', index=False)
    Image.new('RGB', (100, 100)).save('temp_data/img1.jpeg')
    Image.new('RGB', (100, 100)).save('temp_data/img2.jpeg')

    dataset = DiabeticRetinopathyDataset(csv_file='temp_data/trainLabels.csv', root_dir='temp_data', transform=get_transforms())
    loader = DataLoader(dataset, batch_size=2, shuffle=True)

    for imgs, labels in loader:
        print(f"Batch shape: {imgs.shape}")
        print(f"Labels: {labels}")
        break
    
    # Cleanup
    shutil.rmtree('temp_data')
