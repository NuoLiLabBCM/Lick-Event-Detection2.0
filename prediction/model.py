import torch
import torch.nn as nn
from torchvision import models


class TemporalModel(nn.Module):
    def __init__(self, sequence_length=21, hidden_size=128, num_layers=2, freeze_cnn=False, in_channels=1):
        super().__init__()
        base_model = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)

        if int(in_channels) == 1:
            old_conv = base_model.conv1
            new_conv = nn.Conv2d(
                1, old_conv.out_channels,
                kernel_size=old_conv.kernel_size,
                stride=old_conv.stride,
                padding=old_conv.padding,
                dilation=old_conv.dilation,
                groups=old_conv.groups,
                bias=(old_conv.bias is not None),
                padding_mode=old_conv.padding_mode,
            )
            with torch.no_grad():
                new_conv.weight.copy_(old_conv.weight.mean(dim=1, keepdim=True))
                if old_conv.bias is not None:
                    new_conv.bias.copy_(old_conv.bias)
            base_model.conv1 = new_conv

        self.feature_extractor = nn.Sequential(
            base_model.conv1, base_model.bn1, base_model.relu, base_model.maxpool,
            base_model.layer1, base_model.layer2, base_model.layer3,
            nn.AdaptiveAvgPool2d((1, 1))
        )
        if freeze_cnn:
            for p in self.feature_extractor.parameters():
                p.requires_grad = False

        self.cnn_output_size = 256
        self.hidden_size = hidden_size
        self.num_layers = num_layers

        self.lstm = nn.LSTM(
            input_size=self.cnn_output_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=0.2 if num_layers > 1 else 0.0
        )
        self.fc = nn.Sequential(
            nn.Linear(hidden_size, 32),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(32, 1)
        )

    def forward(self, x):
        raise RuntimeError("Use feature_extractor + head separately in this script.")

class LSTMHead(nn.Module):
    def __init__(self, hidden_size=128, num_layers=2):
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=256,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=0.2 if num_layers > 1 else 0.0
        )
        self.fc = nn.Sequential(
            nn.Linear(hidden_size, 32),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(32, 1)
        )

    def forward(self, feats):
        out, _ = self.lstm(feats)
        last = out[:, -1, :]
        return self.fc(last).squeeze(-1)

