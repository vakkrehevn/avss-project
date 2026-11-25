import torch

from src.metrics.base_metric import BaseMetric


class SISNR(BaseMetric):
    def __init__(self, name="SI-SNR", improvement=False):
        super().__init__(name)
        self.improvement = improvement

    @torch.no_grad()
    def __call__(self, si_snr, si_snr_mix=None, **batch):
        value = si_snr
        if self.improvement:
            value = value - si_snr_mix
        return value.mean().item()
