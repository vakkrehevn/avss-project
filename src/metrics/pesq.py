import torch
from torchmetrics.functional.audio.pesq import perceptual_evaluation_speech_quality

from src.metrics.base_metric import BaseMetric


class PESQ(BaseMetric):
    def __init__(self, sample_rate=16000, mode="wb", name=None):
        super().__init__(name)
        self.sample_rate = sample_rate
        self.mode = mode

    @torch.no_grad()
    def __call__(self, reodered_predictions, sources, lengths, **batch):
        if (lengths == lengths[0]).all():
            length = int(lengths[0])
            scores = perceptual_evaluation_speech_quality(
                reodered_predictions[:, :, :length], sources[:, :, :length],
                fs=self.sample_rate, mode=self.mode
            )
            return scores.mean().item()

        total = 0.0
        for index, length in enumerate(lengths):
            length = int(length)
            scores = perceptual_evaluation_speech_quality(
                reodered_predictions[index, :, :length], sources[index, :, :length],
                fs=self.sample_rate, mode=self.mode
            )
            total += scores.mean().item()
        return total / len(sources)
