from pathlib import Path

import soundfile as sf
import torch

from src.datasets.base_dataset import BaseDataset


class CustomDirDataset(BaseDataset):
    def __init__(
        self,
        audio_dir,
        require_targets=True,
        sample_rate=16000,
        limit=None,
        shuffle_index=False,
        augmentation=None,
    ):
        if augmentation is not None and not require_targets:
            raise ValueError("Augmentation requires reference signals")

        self.augmentation = augmentation
        self.require_targets = require_targets
        self.sample_rate = sample_rate

        root = Path(audio_dir).expanduser()
        if not (root / "mix").is_dir():
            root = root / "audio"

        if not (root / "mix").is_dir():
            raise FileNotFoundError(f"No mix folder in {audio_dir}")

        extensions = {".wav", ".flac", ".mp3"}
        files = sorted(
            p for p in (root / "mix").iterdir()
            if p.is_file() and p.suffix.lower() in extensions
        )

        index = []
        for path in files:
            entry = {"path": str(path)}

            if require_targets:
                for speaker in ("s1", "s2"):
                    target = root / speaker / path.name
                    if not target.is_file():
                        raise FileNotFoundError(target)
                    entry[f"{speaker}_path"] = str(target)

            index.append(entry)

        super().__init__(
            index,
            limit=limit,
            shuffle_index=shuffle_index,
        )

        if not self._index:
            raise ValueError("Empty dataset after applying limit")

    @staticmethod
    def _assert_index_is_valid(index):
        if not index:
            raise ValueError("No audio files found")

        for entry in index:
            if not Path(entry["path"]).is_file():
                raise FileNotFoundError(entry["path"])

    def load_object(self, path):
        audio, rate = sf.read(path, dtype="float32", always_2d=True)

        if rate != self.sample_rate:
            raise ValueError(f"{path}: unexpected sample rate {rate}")
        if audio.shape[1] != 1:
            raise ValueError(f"{path}: expected mono audio")
        if len(audio) == 0:
            raise ValueError(f"{path}: empty audio")

        audio = torch.from_numpy(audio[:, 0].copy())
        if not torch.isfinite(audio).all():
            raise ValueError(f"{path}: invalid audio values")

        return audio

    def __getitem__(self, ind):
        entry = self._index[ind]
        mix = self.load_object(entry["path"])

        item = {
            "mix": mix,
            "audio_length": mix.numel(),
            "filename": Path(entry["path"]).name,
        }

        if self.require_targets:
            sources = [
                self.load_object(entry[f"{speaker}_path"])
                for speaker in ("s1", "s2")
            ]

            if any(source.shape != mix.shape for source in sources):
                raise ValueError(f"{item['filename']}: different audio lengths")

            item["sources"] = torch.stack(sources)

        if self.augmentation is not None:
            item = self.augmentation(item)

        return item