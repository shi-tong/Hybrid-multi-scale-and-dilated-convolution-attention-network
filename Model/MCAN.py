import torch
import torch.nn as nn

class BasicConv(nn.Module):
    def __init__(self, in_channel, out_channel, kernel_size=3, dilation=1):
        super().__init__()
        padding = ((kernel_size - 1) // 2) * dilation
        self.conv = nn.Conv1d(in_channel, out_channel, kernel_size=kernel_size, padding=padding, dilation=dilation)
        self.relu = nn.ReLU()
        self.bn = nn.BatchNorm1d(out_channel)
        self.dropout = nn.Dropout(0.1)

        self.net = nn.Sequential(self.conv, self.bn, self.relu, self.dropout)

    def init_weight(self):
        nn.init.kaiming_normal_(self.conv.weight, mode='fan_out', nonlinearity='relu')
        if self.conv.bias is not None:
            nn.init.zeros_(self.conv.bias)
        nn.init.ones_(self.bn.weight)
        nn.init.zeros_(self.bn.bias)

    def forward(self, x):
        # x: B, T, N -> B, N, T
        x = x.permute(0, 2, 1)
        out = self.net(x)
        return out

class Multi_scale_Conv(nn.Module):
    def __init__(self, in_channel, out_channel, kernel_sizes:list):
        super().__init__()
        self.in_channel = in_channel
        self.out_channel = out_channel
        self.kernel_sizes = kernel_sizes

        self.multi_conv = nn.ModuleList()
        for i in range(len(self.kernel_sizes)):
            kernel_size = kernel_sizes[i]
            self.multi_conv.append(
                BasicConv(
                    in_channel=self.in_channel,
                    out_channel=self.out_channel,
                    kernel_size=kernel_size
                )
            )
        self.fc = nn.Sequential(
            nn.Linear(out_channel*len(self.kernel_sizes), out_channel),
            nn.ReLU()
        )
    
    def forward(self, x):
        # x: B, T, N
        # return B, T, N, K
        conv_out = []
        for layer in self.multi_conv:
            out = layer(x)
            conv_out.append(out.permute(0,2,1))
        conv_out = torch.cat(conv_out, dim=-1) # B, T, N'
        out = self.fc(conv_out)

        return out

class Multi_dilation_conv(nn.Module):
    def __init__(self, in_channel, out_channel, kernel_size=3, dilations=[1, 2, 4]):
        super().__init__()
        self.in_channel = in_channel
        self.out_channel = out_channel
        self.kernel_size = kernel_size
        self.dilations = dilations

        self.multi_conv = nn.ModuleList([
            BasicConv(
                in_channel=self.in_channel,
                out_channel=self.out_channel,
                kernel_size=self.kernel_size,
                dilation=d
            )
            for d in self.dilations
        ])
        self.fc = nn.Sequential(
            nn.Linear(self.out_channel*len(self.dilations), self.out_channel),
            nn.ReLU()
        )

    def forward(self, x):
        # x: B, T, N
        conv_out = []
        for layer in self.multi_conv:
            out = layer(x)             # B, N, T
            conv_out.append(out.permute(0,2,1))
        out = torch.cat(conv_out, dim=-1)  # B, T, N'
        out = self.fc(out)
        return out

class AttentionBlock(nn.Module):
    def __init__(self, in_channel, hidden_channel, out_channel):
        super().__init__()
        self.in_channel = in_channel
        self.hidden_channel = hidden_channel
        self.out_channel = out_channel

        # Multiple scale convolution
        self.MSC = Multi_scale_Conv(self.in_channel, self.hidden_channel, kernel_sizes=[3, 5, 7])

        # Multiple dilation convoltion
        self.MDC = Multi_dilation_conv(self.in_channel, self.hidden_channel, dilations=[2, 4, 8])

        # Maxpool
        self.MP = nn.MaxPool1d(kernel_size=2, stride=2)

        # Avarge Pool
        self.AP = nn.AvgPool1d(kernel_size=2, stride=2)

        # attention
        self.Q = nn.Linear(self.hidden_channel, self.out_channel)
        self.K = nn.Linear(self.hidden_channel, self.out_channel)
        self.V = nn.Linear(self.hidden_channel, self.out_channel)
        self.d_k = self.out_channel
        # layernorm
        self.norm = nn.LayerNorm(out_channel)
    
    def forward(self, x):
        # x: B, T, N
        msc_out = self.MSC(x)
        mdc_out = self.MDC(x)
        # concatenate
        concat_out = torch.cat([msc_out, mdc_out], dim=-1)
        # MP and AP for different features
        mp_out = self.MP(concat_out)
        ap_out =  self.AP(concat_out)
        add_out = msc_out + mdc_out
        # attention
        Q = self.Q(mp_out)
        K = self.K(ap_out)
        V = self.V(add_out)
        # apply attention
        scores = torch.matmul(Q, K.transpose(-2, -1)) / (self.d_k ** 0.5)   # B, T, T
        attn = torch.softmax(scores, dim=-1)                          # B, T, T
        attention_out = torch.matmul(attn, V)                         # B, T, d_v

        out = self.norm(attention_out)
        return out, (attn, msc_out, mdc_out, attention_out)


class Model(nn.Module):
    def __init__(self, configs):
        super().__init__()
        self.feature = None
        self.input_dim = configs.input_dim
        self.seq_len = configs.seq_len
        self.num_class = configs.num_class
        self.Init_project = nn.Sequential(
            nn.Linear(self.input_dim, 64),
            nn.GELU()
        )
        self.model = AttentionBlock(64, 128, 64)

        self.Out_project = nn.Sequential(
            nn.Linear(self.seq_len*64, self.num_class),
            nn.Tanh()
        )
    def extractor(self):
        return self.feature

    def forward(self, x):
        # x: B, T, N
        out = self.Init_project(x)
        out, total = self.model(out)
        self.feature = out.clone()
        out = out.reshape(out.shape[0], -1)
        out = self.Out_project(out)

        return out, total