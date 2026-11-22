import torch

from src.utils.audio import mask_audio


def si_snr(predictions, sources, lengths):
    predictions = mask_audio(predictions, lengths, zero_mean=True)
    sources = mask_audio(sources, lengths, zero_mean=True)
    eps = 1e-8
    alpha = (predictions @ sources.transpose(1, 2)) / (sources ** 2).sum(-1).unsqueeze(1).clamp_min(eps)
    projection = alpha.unsqueeze(-1) * sources.unsqueeze(1)
    return 10 * (torch.log10((projection ** 2).sum(-1) + eps) - torch.log10(((predictions.unsqueeze(2) - projection) ** 2).sum(-1) + eps))