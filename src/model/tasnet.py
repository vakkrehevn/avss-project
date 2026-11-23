import torch
from torch import nn
from torch.nn import functional as F


class TasNet(nn.Module):
    def __init__(
        self,
        separator,
        num_sources=2,
        encoder_channels=512,
        encoder_kernel_size=16
    ):
        super().__init__()
        self.num_sources = num_sources
        self.encoder_channels = encoder_channels
        self.encoder_kernel_size = encoder_kernel_size
        self.stride = encoder_kernel_size // 2

        self.encoder = nn.Conv1d(1, encoder_channels, kernel_size=encoder_kernel_size, stride=self.stride, bias=False)

        self.separator = separator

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
