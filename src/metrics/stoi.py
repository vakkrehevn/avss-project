import torch
from torchmetrics.functional.audio.stoi import short_time_objective_intelligibility

from src.metrics.base_metric import BaseMetric


class STOI(BaseMetric):
    def __init__(self, sample_rate=16000, name=None):
        super().__init__(name)
        self.sample_rate = sample_rate

    @torch.no_grad()
    def __call__(self, reodered_predictions, sources, lengths, **batch):
        if (lengths == lengths[0]).all():
            length = int(lengths[0])
            scores = short_time_objective_intelligibility(
                reodered_predictions[:, :, :length], sources[:, :, :length],
                fs=self.sample_rate, extended=False
            )
            return scores.mean().item()

        total = 0.0
        for index, length in enumerate(lengths):
            length = int(length)
            scores = short_time_objective_intelligibility(
                reodered_predictions[index, :, :length], sources[index, :, :length],
                fs=self.sample_rate, extended=False
            )
            total += scores.mean().item()
        return total / len(sources)
