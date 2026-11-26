import argparse
import json
import math
from pathlib import Path

import soundfile as sf
import torch

from src.metrics import PESQ, SDR, SISNR, STOI
from src.utils.pit import pit, reorder_sources
from src.utils.scores import si_snr


METRICS = ("SI-SNR", "SI-SNRi", "SDR", "SDRi", "STOI", "PESQ")


def wav_files(folder):
    if not folder.is_dir():
        raise FileNotFoundError(f"Directory does not exist: {folder}")
    return {path.name: path for path in folder.iterdir()
            if path.is_file() and path.suffix.lower() == ".wav"}


def load_audio(path):
    audio, rate = sf.read(str(path), dtype="float32", always_2d=True)
    if audio.shape[1] != 1:
        raise ValueError(f"{path}: expected mono audio, got {audio.shape[1]} channels")
    if not len(audio):
        raise ValueError(f"{path}: empty audio")
    audio = torch.from_numpy(audio[:, 0].copy())
    if not torch.isfinite(audio).all():
        raise ValueError(f"{path}: non-finite audio values")
    return audio, rate


def calculate(reference_dir, prediction_dir, metrics):
    folders = {
        "mix": wav_files(reference_dir / "mix"),
        "reference s1": wav_files(reference_dir / "s1"),
        "reference s2": wav_files(reference_dir / "s2"),
        "prediction s1": wav_files(prediction_dir / "s1"),
        "prediction s2": wav_files(prediction_dir / "s2"),
    }
    names = set(folders["prediction s1"]) | set(folders["prediction s2"])
    if not names:
        raise ValueError("No prediction WAV files found")
    for label, files in folders.items():
        missing = sorted(names - files.keys())
        if missing:
            raise FileNotFoundError(f"Missing {label} WAV files: {', '.join(missing)}")

    records = {}
    with torch.no_grad():
        for name in sorted(names):
            loaded = {label: load_audio(files[name]) for label, files in folders.items()}
            mix, rate = loaded["mix"]
            for label, (audio, audio_rate) in loaded.items():
                if audio_rate != rate:
                    raise ValueError(f"{name}: {label} sample rate {audio_rate} differs from mix {rate}")
                if len(audio) != len(mix):
                    raise ValueError(f"{name}: {label} length {len(audio)} differs from mix {len(mix)}")
            sources = torch.stack([loaded["reference s1"][0], loaded["reference s2"][0]])[None]
            predictions = torch.stack([loaded["prediction s1"][0], loaded["prediction s2"][0]])[None]
            lengths = torch.tensor([len(mix)])
            scores, permutation = pit(si_snr(predictions, sources, lengths))
            batch = {
                "si_snr": scores,
                "si_snr_mix": si_snr(mix[None, None], sources, lengths).squeeze(1),
                "sources": sources,
                "lengths": lengths,
                "reodered_predictions": reorder_sources(predictions, permutation),
            }
            if any(metric in metrics for metric in ("SDR", "SDRi")):
                from torchmetrics.functional.audio.sdr import signal_distortion_ratio

                batch["sdr"] = signal_distortion_ratio(batch["reodered_predictions"], sources)
                batch["sdr_mix"] = signal_distortion_ratio(mix[None, None].expand_as(sources), sources)
            implementations = {
                "SI-SNR": SISNR(), "SI-SNRi": SISNR(improvement=True),
                "SDR": SDR(), "SDRi": SDR(improvement=True),
                "STOI": STOI(sample_rate=rate), "PESQ": PESQ(sample_rate=rate),
            }
            values = {metric: implementations[metric](**batch) for metric in metrics}
            if not all(math.isfinite(value) for value in values.values()):
                raise ValueError(f"{name}: non-finite metric value: {values}")
            records[name] = values
    return {
        "num_files": len(records),
        "average": {metric: sum(row[metric] for row in records.values()) / len(records)
                    for metric in metrics},
        "per_recording": records,
    }


def main():
    parser = argparse.ArgumentParser(description="Calculate separation metrics for saved WAV files")
    parser.add_argument("reference_dir", type=Path, help="Directory containing mix/, s1/, s2/")
    parser.add_argument("prediction_dir", type=Path, help="Directory containing predicted s1/, s2/")
    parser.add_argument("output", type=Path, help="Output JSON path")
    parser.add_argument("--metrics", nargs="+", choices=METRICS, default=["SI-SNR", "SI-SNRi"])
    args = parser.parse_args()
    if len(set(args.metrics)) != len(args.metrics):
        parser.error("Duplicate metrics are not allowed")
    result = calculate(args.reference_dir, args.prediction_dir, args.metrics)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
