import torch
from torch import nn
from torch.nn import functional as F


class DPRNNBlock(nn.Module):
    def __init__(self, channels, hidden_size):
        super().__init__()

        self.intra_rnn = nn.LSTM(channels, hidden_size, batch_first=True, bidirectional=True)
        self.inter_rnn = nn.LSTM(channels, hidden_size, batch_first=True, bidirectional=True)

        self.intra_linear = nn.Linear(hidden_size * 2, channels)
        self.inter_linear = nn.Linear(hidden_size * 2, channels)

        self.intra_norm = nn.GroupNorm(1, channels, eps=1e-8)
        self.inter_norm = nn.GroupNorm(1, channels, eps=1e-8)

    def forward(self, x):
        batch_size, channels, chunk_size, num_chunks = x.shape

        intra = x.permute(0, 3, 2, 1).reshape(batch_size * num_chunks, chunk_size, channels)
        intra, _ = self.intra_rnn(intra)
        intra = self.intra_linear(intra)
        intra = intra.reshape(batch_size, num_chunks, chunk_size, channels).permute(0, 3, 2, 1)

        x = x + self.intra_norm(intra)

        inter = x.permute(0, 2, 3, 1).reshape(batch_size * chunk_size, num_chunks, channels)
        inter, _ = self.inter_rnn(inter)
        inter = self.inter_linear(inter)
        inter = inter.reshape(batch_size, chunk_size, num_chunks, channels).permute(0, 3, 1, 2)

        return x + self.inter_norm(inter)


class DPRNN(nn.Module):
    def __init__(
        self,
        encoder_channels=64,
        bottleneck_channels=128,
        hidden_size=128,
        num_sources=2,
        num_blocks=6,
        chunk_size=100,
    ):
        super().__init__()

        self.chunk_size = chunk_size
        self.hop = chunk_size // 2
        self.num_sources = num_sources
        self.bottleneck_channels = bottleneck_channels

        self.bottleneck = nn.Conv1d(encoder_channels, bottleneck_channels, 1)
        self.norm = nn.GroupNorm(1, encoder_channels, eps=1e-8)

        self.blocks = nn.ModuleList([
            DPRNNBlock(bottleneck_channels, hidden_size)
            for _ in range(num_blocks)
        ])

        self.output = nn.Sequential(
            nn.PReLU(),
            nn.Conv2d(bottleneck_channels,num_sources * bottleneck_channels, 1)
        )

        self.mask = nn.Sequential(
            nn.PReLU(),
            nn.Conv1d(bottleneck_channels, encoder_channels, 1)
        )

    def get_chunks(self, x):
        length = x.shape[-1]
        right_pad = (-length) % self.hop
        x = F.pad(x, (self.hop, self.hop + right_pad))

        chunks = x.unfold(-1, self.chunk_size, self.hop).permute(0, 1, 3, 2).contiguous()

        return chunks, length, x.shape[-1]

    def overlap_add(self, chunks, length, padded_length):
        batch_size, channels, chunk_size, num_chunks = chunks.shape
        merged = F.fold(
            chunks.reshape(batch_size * channels, chunk_size, num_chunks),
            output_size=(1, padded_length),
            kernel_size=(1, chunk_size),
            stride=(1, self.hop)
        )
        merged = merged.reshape(batch_size, channels, padded_length)
        return merged[..., self.hop:self.hop + length]

    def forward(self, x):
        batch_size, encoder_channels, length = x.shape

        x = self.bottleneck(self.norm(x))
        chunks, length, padded_length = self.get_chunks(x)

        for block in self.blocks:
            chunks = block(chunks)
        chunks = self.output(chunks)

        merged = self.overlap_add(chunks, length, padded_length)
        merged = merged.reshape(batch_size * self.num_sources, self.bottleneck_channels, length)
        mask = self.mask(merged)
        return mask.reshape(batch_size, self.num_sources * encoder_channels,length)



