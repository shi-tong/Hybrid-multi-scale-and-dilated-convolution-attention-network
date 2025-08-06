import torch.nn as nn
import torch

class CNN(nn.Module):
    def __init__(self, in_channel, out_channel):
        super().__init__()

        self.conv1 = nn.Conv1d(in_channel, out_channel, kernel_size=3, padding=1)
        self.relu1 = nn.ReLU()
        self.dropout1 = nn.Dropout(0.1)
        self.bn1 = nn.BatchNorm1d(out_channel)

        self.conv2 = nn.Conv1d(out_channel, out_channel, kernel_size=3, padding=1)
        self.relu2 = nn.ReLU()
        self.dropout2 = nn.Dropout(0.1)
        self.bn2 = nn.BatchNorm1d(out_channel)

        self.cnn = nn.Sequential(self.conv1, self.bn1, self.relu1, self.dropout1,
                                 self.conv2, self.bn2, self.relu2, self.dropout2)

        self.max_pool = nn.MaxPool1d(kernel_size=2, stride=2)

        self.fc = nn.Sequential(
            nn.Linear(out_channel, out_channel),
            nn.ReLU()
        )
        self.init_weight()

    def init_weight(self):
        nn.init.kaiming_normal_(self.conv1.weight, mode='fan_out', nonlinearity='relu')
        nn.init.kaiming_normal_(self.conv2.weight, mode='fan_out', nonlinearity='relu')
        if self.conv1.bias is not None and self.conv2.bias is not None:
            nn.init.zeros_(self.conv1.bias)
            nn.init.zeros_(self.conv2.bias)
        nn.init.ones_(self.bn1.weight)
        nn.init.ones_(self.bn2.weight)
        nn.init.zeros_(self.bn1.bias)
        nn.init.zeros_(self.bn2.bias)
    
    def forward(self, x):
        # x: B, T, N
        x = x.permute(0,2,1)
        out = self.cnn(x)
        out = self.max_pool(out) # B, N, T//2
        out = torch.mean(out, dim=-1) # (B, C)
        out = self.fc(out)

        return out

class Model(nn.Module):
    def __init__(self, configs):
        super().__init__()
        self.feature = None
        self.input_dim = configs.input_dim
        self.seq_len = configs.seq_len
        self.num_class = configs.num_class
        self.Init_project = nn.Sequential(
            nn.Linear(self.input_dim, 128),
            nn.GELU()
        )
        self.model = CNN(128, 256)

        self.Out_project = nn.Sequential(
            nn.Linear(256, self.num_class),
            nn.Tanh()
        )
    def extractor(self):
        return self.feature

    def forward(self, x):
        # x: B, T, N
        out = self.Init_project(x)
        out = self.model(out)
        self.feature = out.unsqueeze(1).clone()
        out = out.reshape(out.shape[0], -1)
        out = self.Out_project(out)

        return out