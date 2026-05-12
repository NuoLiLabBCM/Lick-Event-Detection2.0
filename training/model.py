import torch
import torch.nn as nn
import torchvision.models as models

class TemporalModel(nn.Module):
    def __init__(self, sequence_length=10, hidden_size=128, num_layers=2, freeze_cnn=False, in_channels=3):
        super().__init__()
        base_model = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
        
        if int(in_channels) == 1:
            old_conv = base_model.conv1  # Conv2d(3, 64, ...)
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
        if int(in_channels) == 1:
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
        self.chunk_size = 10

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
        B, L, C, H, W = x.shape
        feats_list = []
        for i in range(0, L, self.chunk_size):
            j = min(i + self.chunk_size, L)
            xr = x[:, i:j].contiguous().view(B*(j-i), C, H, W)
            f = self.feature_extractor(xr)
            f = torch.flatten(f, 1)
            f = f.view(B, j-i, self.cnn_output_size)
            feats_list.append(f)
        feats = torch.cat(feats_list, dim=1)
        feats32 = feats.float()
        if torch.cuda.is_available():
            with torch.amp.autocast(device_type="cuda", enabled=False):
                out, _ = self.lstm(feats32)
                last = out[:, -1, :]
                logits = self.fc(last).squeeze(-1)
        else:
            out, _ = self.lstm(feats32)
            last = out[:, -1, :]
            logits = self.fc(last).squeeze(-1)
        return logits

