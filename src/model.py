import torch.nn as nn
from torchvision import models
import config

def get_model(pretrained=True):
    # Using EfficientNet B0 as a starting point (good balance of speed/accuracy)
    model = models.efficientnet_b0(pretrained=pretrained)
    
    # Modify the classifier (EfficientNet puts it in 'classifier' block)
    # The last layer is '1' in the sequential block for EfficientNet B0
    num_ftrs = model.classifier[1].in_features
    
    model.classifier[1] = nn.Linear(num_ftrs, config.NUM_CLASSES)
    
    return model

if __name__ == '__main__':
    model = get_model()
    print(model)
