import torch

from src.utils.audio import mask_audio


def si_snr(predictions, sources, lengths):
    predictions = mask_audio(predictions, lengths, zero_mean=True)
    sources = mask_audio(sources, lengths, zero_mean=True)
    eps = 1e-8
    projection = (predictions @ sources.transpose(1, 2)) ** 2 / (sources ** 2).sum(-1).unsqueeze(1).clamp_min(eps)
    error = ((predictions ** 2).sum(-1).unsqueeze(2) - projection).clamp_min(0)
    return 10 * (torch.log10(projection + eps) - torch.log10(error + eps))
