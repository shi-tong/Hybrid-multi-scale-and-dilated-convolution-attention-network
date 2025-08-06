import torch
import torch.nn as nn
import torch.nn.functional as F

class MCNN_Encoder(nn.Module):
    def __init__(self, in_channel):
        super().__init__()
        # Path 1
        self.ec1 = nn.Sequential(
            nn.Conv1d(in_channel, 64, kernel_size=20, stride=2),
            nn.Tanh(),
            nn.Conv1d(64, 128, kernel_size=10, stride=2),
            nn.Tanh(),
            nn.MaxPool1d(kernel_size=2)
        )
        # Path 2
        self.ec2 = nn.Sequential(
            nn.Conv1d(in_channel, 64, kernel_size=6, stride=1),
            nn.Tanh(),
            nn.Conv1d(64, 128, kernel_size=6, stride=1),
            nn.Tanh(),
            nn.MaxPool1d(kernel_size=2),
            nn.Conv1d(128, 256, kernel_size=6, stride=1),
            nn.Tanh(),
            nn.Conv1d(256, 128, kernel_size=6, stride=2),
            nn.Tanh(),
            nn.MaxPool1d(kernel_size=2)
        )

    def forward(self, x):
        # x: B, T, N -> B, N, T
        x = x.permute(0, 2, 1)
        out1 = self.ec1(x)  # B, C, L
        out2 = self.ec2(x)  # B, C, L
        min_len = min(out1.shape[-1], out2.shape[-1])
        out1 = out1[..., :min_len]
        out2 = out2[..., :min_len]
        # Fusion
        out = out1 * out2  # B, C, L
        return out.permute(0, 2, 1)  # B, L, C → B, L, C


class Model(nn.Module):
    def __init__(self, configs):
        super().__init__()
        self.input_dim = configs.input_dim  # N
        self.seq_len = configs.seq_len      # T
        self.num_class = configs.num_class

        self.Init_project = nn.Sequential(
            nn.Linear(self.input_dim, 128),
            nn.GELU()
        )

        self.encoder = MCNN_Encoder(in_channel=128)

        self.LSTM_decoder = nn.LSTM(input_size=128, hidden_size=128, num_layers=2, batch_first=True)

        self.dropout = nn.Dropout(0.5)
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
        x = self.encoder(x)        # B, L, C
        out, _ = self.LSTM_decoder(x)
        self.feature = out.clone()
        # out = out[:, -1, :]
        out = F.adaptive_max_pool1d(out.permute(0,2,1), 1).squeeze(-1)
        out = self.Out_project(out)
        return out
