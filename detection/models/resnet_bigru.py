import torch
import torch.nn as nn
import torchvision.models as models


class ResNet18BiGRU(nn.Module):
    def __init__(self, hidden_size=128, num_layers=2, num_classes=2, in_channels=2):
        super(ResNet18BiGRU, self).__init__()

        # Load ResNet18 backbone
        resnet = models.resnet18(weights=None)  # set weights="IMAGENET1K_V1" if you want pretrained

        # ✅ Fix: change first conv layer to accept in_channels (default = 2 for your checkpoint)
        resnet.conv1 = nn.Conv2d(
            in_channels=in_channels,
            out_channels=resnet.conv1.out_channels,
            kernel_size=resnet.conv1.kernel_size,
            stride=resnet.conv1.stride,
            padding=resnet.conv1.padding,
            bias=resnet.conv1.bias is not None
        )

        # Remove avgpool & fc, keep convolutional backbone
        modules = list(resnet.children())[:-2]
        self.backbone = nn.Sequential(*modules)

        # GRU on top of extracted features
        self.bigru = nn.GRU(
            input_size=512,      # ResNet18 last conv has 512 channels
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=True
        )

        # Classification head
        self.fc = nn.Linear(hidden_size * 2, num_classes)

    def forward(self, x):
        """
        x: [batch, channels, height, width]
        """
        # CNN feature maps
        features = self.backbone(x)  # [B, 512, H, W]

        # Flatten spatial -> sequence
        B, C, H, W = features.size()
        features = features.view(B, C, -1)        # [B, 512, H*W]
        features = features.permute(0, 2, 1)      # [B, seq_len, 512]

        # GRU
        out, _ = self.bigru(features)             # [B, seq_len, hidden*2]

        # Take last timestep
        out = out[:, -1, :]

        # Classifier
        out = self.fc(out)
        return out
