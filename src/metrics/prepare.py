import torch
from torchmetrics.functional.audio.sdr import signal_distortion_ratio

from src.utils.pit import pit, reorder_sources
from src.utils.scores import si_snr


@torch.no_grad()
def prepare_metrics(batch, compute_sdr=True):
    predictions = batch["predictions"]
    sources = batch["sources"]
    lengths = batch["lengths"]

    if "si_snr" not in batch or "permutation" not in batch:
        scores, permutation = pit(si_snr(predictions, sources, lengths))
        batch.update(si_snr=scores, permutation=permutation)

    reodered = reorder_sources(predictions, batch["permutation"])
    batch["reodered_predictions"] = reodered
    batch["si_snr_mix"] = si_snr(batch["mix"][:, None, :], sources, lengths).squeeze(1)

    if not compute_sdr:
        return

    if (lengths == lengths[0]).all():
        length = int(lengths[0])
        target = sources[:, :, :length]
        batch["sdr"] = signal_distortion_ratio(reodered[:, :, :length], target)
        batch["sdr_mix"] = signal_distortion_ratio(
            batch["mix"][:, None, :length].expand_as(target), target
        )
    else:
        scores = []
        baselines = []
        for index, length in enumerate(lengths):
            length = int(length)
            target = sources[index, :, :length]
            scores.append(signal_distortion_ratio(reodered[index, :, :length], target))
            baselines.append(
                signal_distortion_ratio(
                    batch["mix"][index, :length].expand_as(target), target
                )
            )
        batch["sdr"] = torch.stack(scores)
        batch["sdr_mix"] = torch.stack(baselines)
