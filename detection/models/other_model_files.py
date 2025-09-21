import torch
import torch.nn as nn


class CNNGRU(nn.Module):
    def __init__(self, num_classes=2, hidden_size=64):
        super(CNNGRU, self).__init__()

        self.cnn = nn.Sequential(
            nn.Conv2d(1, 16, kernel_size=3, stride=1, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(16, 32, kernel_size=3, stride=1, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
        )

        self.gru = nn.GRU(
            input_size=32,
            hidden_size=hidden_size,
            num_layers=1,
            batch_first=True,
            bidirectional=True
        )

        self.fc = nn.Linear(hidden_size * 2, num_classes)

    def forward(self, x):
        """
        x: [B, 1, H, W]
        """
        # CNN feature extraction
        features = self.cnn(x)  # [B, 32, H/4, W/4]

        B, C, H, W = features.size()
        features = features.view(B, C, -1)       # [B, 32, seq_len]
        features = features.permute(0, 2, 1)     # [B, seq_len, 32]

        # GRU
        out, _ = self.gru(features)
        out = out[:, -1, :]  # last timestep

        # Classification
        out = self.fc(out)
        return out
