import torch.nn as nn

# ---------------------- Basic Residual Block ----------------------
class BasicBlock1D(nn.Module):
    def __init__(self, in_channels, out_channels, stride=1, downsample=None):
        super().__init__()
        self.conv1 = nn.Conv1d(in_channels, out_channels, kernel_size=3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm1d(out_channels)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv1d(out_channels, out_channels, kernel_size=3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm1d(out_channels)
        self.downsample = downsample

    def forward(self, x):
        identity = x

        out = self.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))

        if self.downsample is not None:
            identity = self.downsample(x)

        out += identity
        out = self.relu(out)

        return out

# ---------------------- ResNet1D Backbone ----------------------
class ResNet1D(nn.Module):
    def __init__(self, in_channels=64):
        super().__init__()
        self.in_channels = 64

        self.stem = nn.Sequential(
            nn.Conv1d(in_channels, 64, kernel_size=7, stride=2, padding=3, bias=False),
            nn.BatchNorm1d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool1d(kernel_size=3, stride=2, padding=1)
        )

        self.layer1 = self._make_layer(64, 2)
        self.layer2 = self._make_layer(128, 2, stride=2)
        self.layer3 = self._make_layer(256, 2, stride=2)
        self.layer4 = self._make_layer(512, 2, stride=2)

        self.global_pool = nn.AdaptiveAvgPool1d(1)
        self.fc = nn.Linear(512, 128)

    def _make_layer(self, out_channels, blocks, stride=1):
        downsample = None
        if stride != 1 or self.in_channels != out_channels:
            downsample = nn.Sequential(
                nn.Conv1d(self.in_channels, out_channels, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm1d(out_channels),
            )

        layers = [BasicBlock1D(self.in_channels, out_channels, stride, downsample)]
        self.in_channels = out_channels
        for _ in range(1, blocks):
            layers.append(BasicBlock1D(out_channels, out_channels))

        return nn.Sequential(*layers)

    def forward(self, x):
        # x: (B, T, C) → (B, C, T)
        x = x.permute(0, 2, 1)
        out = self.stem(x)
        out = self.layer1(out)
        out = self.layer2(out)
        out = self.layer3(out)
        out = self.layer4(out)

        out = self.global_pool(out).squeeze(-1)  # (B, 512)
        out = self.fc(out)                       # (B, 128)
        return out

# ---------------------- Model Wrapper ----------------------
class Model(nn.Module):
    def __init__(self, configs):
        super().__init__()
        self.input_dim = configs.input_dim
        self.seq_len = configs.seq_len
        self.num_class = configs.num_class
        self.feature = None

        self.Init_project = nn.Sequential(
            nn.Linear(self.input_dim, 64),
            nn.GELU()
        )

        self.backbone = ResNet1D(in_channels=64)

        self.Out_project = nn.Sequential(
            nn.Linear(128, self.num_class),
            nn.Tanh()
        )

    def extractor(self):
        return self.feature

    def forward(self, x):
        # x: (B, T, N)
        x = self.Init_project(x)     # (B, T, 64)
        out = self.backbone(x)       # (B, 128)
        self.feature = out.unsqueeze(1).clone()
        out = self.Out_project(out)  # (B, num_class)
        return out

