import torch


def mask_audio(audio, lengths, zero_mean=False):
    lengths = lengths.to(audio.device)
    mask = torch.arange(audio.shape[-1], device=audio.device) < lengths[:, None]
    mask = mask[:, None, :]
    audio = audio.float().masked_fill(~mask, 0)
    if zero_mean:
        mean = audio.sum(-1, keepdim=True) / lengths.reshape(-1, 1, 1)
        audio = (audio - mean).masked_fill(~mask, 0)
    return audio
