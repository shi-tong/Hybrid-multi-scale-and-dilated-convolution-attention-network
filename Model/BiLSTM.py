import torch
import torch.nn as nn
import torch.nn.functional as F

class BiLSTM(nn.Module):
    def __init__(self, in_channel, hidden_channel, out_channel, layers=2, batch_first=True):
        super().__init__()
        self.out_channel = out_channel
        self.hidden_channel = hidden_channel
        self.layers = layers
        self.bidirectional = True
        self.num_directions = 2  

        self.project = nn.Sequential(
            nn.Linear(in_channel, hidden_channel),
            nn.ReLU()
        )

        self.lstm = nn.LSTM(
            input_size=hidden_channel,
            hidden_size=hidden_channel,
            num_layers=layers,
            batch_first=batch_first,
            dropout=0.15 if layers > 1 else 0.0,
            bidirectional=self.bidirectional
        )

        self.fc = nn.Sequential(
            nn.Linear(hidden_channel * self.num_directions, out_channel),
            nn.ReLU()
        )
    
    def forward(self, x):
        out = self.project(x)
        B = x.size(0)
        device = x.device

        h0 = torch.zeros(self.layers * self.num_directions, B, self.hidden_channel, device=device)
        c0 = torch.zeros(self.layers * self.num_directions, B, self.hidden_channel, device=device)

        out, (hn, cn) = self.lstm(out, (h0, c0))  # out: (B, T, 2*out_channel)
        out = self.fc(out)                      # (B, T, out_channel)

        return out, (hn, cn)


class Model(nn.Module):
    def __init__(self, configs):
        super().__init__()
        self.feature = None
        self.input_dim = configs.input_dim
        self.seq_len = configs.seq_len
        self.num_class = configs.num_class

        self.Init_project = nn.Sequential(
            nn.Linear(self.input_dim, 128),
            nn.ReLU()
        )

        self.model = BiLSTM(128, 128, 128)

        self.Out_project = nn.Sequential(
            nn.Linear(128, self.num_class), 
            nn.Tanh()
        )

    def extractor(self):
        return self.feature

    def forward(self, x):
        out = self.Init_project(x)
        out, (hn , cn) = self.model(out)
        self.feature = out.clone()
        out = F.adaptive_max_pool1d(out.permute(0,2,1), 1).squeeze(-1)
        out = self.Out_project(out)  # (B, num_class)
        return out
