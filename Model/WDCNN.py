import torch
from torch import nn
import torch.nn.functional as F

# WDCNN
class WDCNN(nn.Module):
    def __init__(self, in_channel, out_channel):
        super(WDCNN, self).__init__()
        self.feature = None
        self.layer1 = nn.Sequential(
            nn.Conv1d(in_channel, 128, kernel_size=64,stride=16,padding=24),
            nn.BatchNorm1d(128),
            nn.ReLU(inplace=True),

            nn.MaxPool1d(kernel_size=2,stride=2)
            )

        self.layer2 = nn.Sequential(
            nn.Conv1d(128, 256, kernel_size=3,padding=1),
            nn.BatchNorm1d(256),
            nn.ReLU(inplace=True),
            nn.MaxPool1d(kernel_size=2, stride=2))

        self.layer3 = nn.Sequential(
            nn.Conv1d(256, 512, kernel_size=3,padding=1),
            nn.BatchNorm1d(512),
            nn.ReLU(inplace=True),
            nn.MaxPool1d(kernel_size=2, stride=2)
        )  # 32, 12,12     (24-2) /2 +1

        self.layer4 = nn.Sequential(
            nn.Conv1d(512, 256, kernel_size=3,padding=1),
            nn.BatchNorm1d(256),
            nn.ReLU(inplace=True),
            nn.MaxPool1d(kernel_size=2, stride=2)
        )  # 32, 12,12     (24-2) /2 +1

        self.layer5 = nn.Sequential(
            nn.Conv1d(256, 128, kernel_size=1),
            nn.BatchNorm1d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool1d(kernel_size=2, stride=2)
            # nn.AdaptiveMaxPool1d(4)
        )  # 32, 12,12     (24-2) /2 +1

        self.fc=nn.Sequential(
            nn.Linear(128, out_channel),
            nn.ReLU(inplace=True)
        )
    
    def forward(self, x):
        x = x.permute(0,2,1)
        # print(x.shape)
        x = self.layer1(x)
        # print(x.shape)
        x = self.layer2(x)
        # print(x.shape)
        x = self.layer3(x)
        # print(x.shape)
        x = self.layer4(x)
        # print(x.shape)
        x = self.layer5(x)
        # print(x.shape)
        x = x.view(x.size(0), -1)
        x = self.fc(x)
        return x


class Model(nn.Module):
    def __init__(self, configs):
        super().__init__()
        self.input_dim = configs.input_dim  # N
        self.seq_len = configs.seq_len      # T
        self.num_class = configs.num_class

        self.Init_project = nn.Sequential(
            nn.Linear(self.input_dim, 64),
            nn.GELU()
        )

        self.model = WDCNN(64, 128)

        self.Out_project = nn.Sequential(
            nn.Linear(128, self.num_class),
            nn.Tanh()
        )

        self.feature = None

    def extractor(self):
        return self.feature

    def forward(self, x):
        # x: B, T, N
        x = self.Init_project(x)
        out = self.model(x)        # B, L, C
        self.feature = out.unsqueeze(1).clone()
        out = self.Out_project(out)
        return out
