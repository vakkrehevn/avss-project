import torch

from src.metrics.base_metric import BaseMetric


class SDR(BaseMetric):
    def __init__(self, name="SDR", improvement=False):
        super().__init__(name)
        self.improvement = improvement

    @torch.no_grad()
    def __call__(self, sdr, sdr_mix=None, **batch):
        value = sdr
        if self.improvement:
            value = value - sdr_mix
        return value.mean().item()
