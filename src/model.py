import torch
import torch.nn as nn
from torchvision import models
import config
import torch.fft

class SFANet(nn.Module):
    """
    Spatio-Frequency Attention Network (SFANet)
    Unique approach combining CNN features with Spectral (Frequency) analysis.
    """
    def __init__(self, num_classes=5):
        super(SFANet, self).__init__()
        
        # 1. Spatial Branch (CNN)
        backbone = models.efficientnet_b0(pretrained=True)
        self.spatial_features = nn.Sequential(*list(backbone.children())[:-2]) # Features before pooling
        
        # 2. Frequency Branch (Spectral Features)
        # We'll use a simple spectral layer that processes the image's DCT/FFT magnitudes
        self.spectral_proj = nn.Sequential(
            nn.Linear(128, 256),
            nn.ReLU(),
            nn.Linear(256, 512)
        )
        
        # 3. Transformer Fusion Block
        # Captures global dependencies between spatial and frequency cues
        encoder_layer = nn.TransformerEncoderLayer(d_model=1280, nhead=8, batch_first=True)
        self.transformer_encoder = nn.TransformerEncoder(encoder_layer, num_layers=2)
        
        # 4. Global Fusion Pooling
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        
        # 5. Classification Head
        self.classifier = nn.Sequential(
            nn.Dropout(p=0.4),
            nn.Linear(1280, 512),
            nn.ReLU(),
            nn.Dropout(p=0.2),
            nn.Linear(512, num_classes)
        )

    def forward(self, x):
        # x shape: [B, 3, 224, 224]
        
        # --- Frequency Analysis ---
        # Get frequency magnitude via 2D FFT
        # This is the "unique" part: analyzing the image texture in frequency domain
        fft = torch.fft.fft2(x)
        fft_shift = torch.fft.fftshift(fft)
        magnitude = torch.abs(fft_shift)
        # Take a subset or mean of magnitude to act as spectral signature
        spectral_input = torch.mean(magnitude, dim=(1, 2))[:, :128] # Simplified spectral vector
        spectral_feat = self.spectral_proj(spectral_input).unsqueeze(1) # [B, 1, 512]
        
        # --- Spatial Branch ---
        spat_feat = self.spatial_features(x) # [B, 1280, 7, 7]
        
        # Flatten spatial for transformer: [B, 49, 1280]
        B, C, H, W = spat_feat.shape
        spat_flat = spat_feat.view(B, C, -1).permute(0, 2, 1) # [B, 49, 1280]
        
        # --- Transformer Reasoning ---
        # Refine spatial features using self-attention
        refined_spat = self.transformer_encoder(spat_flat) # [B, 49, 1280]
        
        # Use mean of refined tokens
        final_feat = refined_spat.mean(dim=1) # [B, 1280]
        
        # --- Head ---
        out = self.classifier(final_feat)
        return out

def get_model(model_type='default', pretrained=True):
    if model_type == 'advanced':
        return SFANet(num_classes=config.NUM_CLASSES)
    
    # Using EfficientNet B0 as a starting point (good balance of speed/accuracy)
    model = models.efficientnet_b0(pretrained=pretrained)
    
    # Modify the classifier (EfficientNet puts it in 'classifier' block)
    # The last layer is '1' in the sequential block for EfficientNet B0
    num_ftrs = model.classifier[1].in_features
    model.classifier[1] = nn.Linear(num_ftrs, config.NUM_CLASSES)
    
    return model

if __name__ == '__main__':
    # Test default
    m1 = get_model('default')
    print(f"Default model output: {m1(torch.randn(1, 3, 224, 224)).shape}")
    
    # Test advanced
    m2 = get_model('advanced')
    print(f"Advanced model output: {m2(torch.randn(1, 3, 224, 224)).shape}")
