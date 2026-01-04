
import torch
import torch.nn as nn
from torchvision.models import mobilenet_v3_large

class DepthwiseSpatialAttention(nn.Module):
    def __init__(self, kernel_size=3):
        super().__init__()
        padding = kernel_size // 2
        self.dw_conv = nn.Conv2d(
            in_channels=1,
            out_channels=1,
            kernel_size=kernel_size,
            padding=padding,
            groups=1,
            bias=False
        )
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        # x: [B, C, H, W]
        # compress channel dimension
        spatial_map = torch.mean(x, dim=1, keepdim=True)  # [B, 1, H, W]
        attention = self.sigmoid(self.dw_conv(spatial_map))
        return x * attention



class MobileNetV3_DWSpatial(nn.Module):
    def __init__(self, num_classes):
        super().__init__()
        self.backbone = mobilenet_v3_large(weights="IMAGENET1K_V2")

        # spatial attention added AFTER features
        self.spatial_attn = DepthwiseSpatialAttention()

        # replace classifier if needed
        in_features = self.backbone.classifier[3].in_features
        self.backbone.classifier[3] = nn.Linear(in_features, num_classes)

    def forward(self, x):
        x = self.backbone.features(x)      # CNN + SE blocks
        x = self.spatial_attn(x)            # 🔥 spatial attention
        x = x.mean([2, 3])                  # global average pooling
        x = self.backbone.classifier(x)
        return x