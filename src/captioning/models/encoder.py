import torch
import torch.nn as nn
from torchvision.models import resnet18, ResNet18_Weights


class EncoderCNN(nn.Module):
    """
    CNN encoder that outputs spatial feature maps for attention.
    """

    def __init__(self, embed_dim=256, fine_tune=False):
        super().__init__()
        resnet = resnet18(weights=ResNet18_Weights.DEFAULT)

        # Remove the classification head
        self.backbone = nn.Sequential(*list(resnet.children())[:-2])

        self.adaptive_pool = nn.AdaptiveAvgPool2d((14, 14))
        self.conv = nn.Conv2d(512, embed_dim, kernel_size=1)

        self.fine_tune(fine_tune)

    def forward(self, images):
        """
        Args:
            images: [B, 3, H, W]
        Returns:
            encoder_out: [B, num_pixels, embed_dim]
        """
        features = self.backbone(images)
        features = self.adaptive_pool(features)
        features = self.conv(features)
        batch_size, channels, height, width = features.size()
        features = features.permute(0, 2, 3, 1).contiguous()
        features = features.view(batch_size, -1, channels)
        return features

    def fine_tune(self, fine_tune=True):
        for param in self.backbone.parameters():
            param.requires_grad = fine_tune