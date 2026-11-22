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


class ConvTasNet(nn.Module):
    def __init__(
        self,
        num_sources=2,
        encoder_channels=512,
        bottleneck_channels=128,
        hidden_channels=512,
        encoder_kernel_size=16,
        tcn_kernel_size=3,
        num_layers=8,
        num_repeats=3,
    ):
        super().__init__()
        self.num_sources = num_sources
        self.encoder_channels = encoder_channels
        self.encoder_kernel_size = encoder_kernel_size
        self.stride = encoder_kernel_size // 2

        self.encoder = nn.Conv1d(1, encoder_channels, kernel_size=encoder_kernel_size, stride=self.stride, bias=False)

        self.separator = TCN(
            encoder_channels=encoder_channels,
            bottleneck_channels=bottleneck_channels,
            hidden_channels=hidden_channels,
            num_sources=num_sources,
            num_layers=num_layers,
            num_repeats=num_repeats,
            kernel_size=tcn_kernel_size
        )

        self.decoder = nn.ConvTranspose1d(encoder_channels, 1, encoder_kernel_size, stride=self.stride, bias=False)

    def forward(self, **batch):
        x = batch['mix']
        batch_size, length = x.shape
        padded_length = max(length, self.encoder_kernel_size)
        padded_length += (self.stride - (padded_length - self.encoder_kernel_size) % self.stride) % self.stride
        x = F.pad(x.unsqueeze(1), (0, padded_length - length))
        
        encoded = self.encoder(x)
        mask = torch.sigmoid(self.separator(encoded).reshape(batch_size, self.num_sources, self.encoder_channels, -1))
        pred = (encoded.unsqueeze(1) * mask).reshape(batch_size * self.num_sources, self.encoder_channels, -1)
        pred = self.decoder(pred).reshape(batch_size, self.num_sources, -1)
    
        return {"predictions": pred[..., :length]}

    def __str__(self):
        total = sum(parameter.numel() for parameter in self.parameters())
        trainable = sum(
            parameter.numel()
            for parameter in self.parameters()
            if parameter.requires_grad
        )
        return (
            f"{super().__str__()}\n"
            f"All parameters: {total}\n"
            f"Trainable parameters: {trainable}"
        )