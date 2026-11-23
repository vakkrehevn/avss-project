import torch
from torch import nn
from torch.nn import functional as F


class DepthConv1d(nn.Module):
    def __init__(self, channels, hidden_channels, kernel_size, dilation):
        super().__init__()
        padding = dilation * (kernel_size - 1) // 2
        self.layers = nn.Sequential(
            nn.Conv1d(channels, hidden_channels, 1),
            nn.PReLU(),
            nn.GroupNorm(1, hidden_channels, eps=1e-8),
            nn.Conv1d(
                hidden_channels,
                hidden_channels,
                kernel_size,
                padding=padding,
                dilation=dilation,
                groups=hidden_channels
                ),
            nn.PReLU(),
            nn.GroupNorm(1, hidden_channels, eps=1e-8),
        )
        self.skip = nn.Conv1d(hidden_channels, channels, 1)
        self.residual = nn.Conv1d(hidden_channels, channels, 1)
    def forward(self, x):
        x = self.layers(x)
        return self.residual(x), self.skip(x)


class TCN(nn.Module):
    def __init__(
        self,
        encoder_channels,
        bottleneck_channels,
        hidden_channels,
        num_sources=2,
        num_layers=8,
        num_repeats=3,
        kernel_size=3,
    ):
        super().__init__()

        self.norm = nn.GroupNorm(1, encoder_channels, eps=1e-8)
        self.bottleneck = nn.Conv1d(encoder_channels, bottleneck_channels, 1)

        self.blocks = nn.ModuleList([
            DepthConv1d(
                bottleneck_channels,
                hidden_channels,
                kernel_size,
                dilation=2 ** i,
            )
            for _ in range(num_repeats)
            for i in range(num_layers)
        ])

        self.output = nn.Sequential(
            nn.PReLU(),
            nn.Conv1d(bottleneck_channels, num_sources * encoder_channels, 1),
        )

    def forward(self, x):
        x = self.bottleneck(self.norm(x))
        skip_sum = 0.0
        for block in self.blocks:
            residual, skip = block(x)
            x = x + residual
            skip_sum = skip_sum + skip
        return self.output(skip_sum)
