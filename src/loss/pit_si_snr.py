from torch import nn

from src.utils.pit import pit
from src.utils.scores import si_snr


class PITSiSNRLoss(nn.Module):
    def forward(self, predictions, sources, lengths, **batch):
        scores, permutation = pit(si_snr(predictions, sources, lengths))
        return {
            "loss": -scores.mean(),
            "si_snr": scores.detach(),
            "permutation": permutation,
        }
