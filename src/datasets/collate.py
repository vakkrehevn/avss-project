import torch
from torch.nn.utils.rnn import pad_sequence


def collate_fn(dataset_items: list[dict]):
    if not dataset_items:
        raise ValueError("Cannot collate an empty batch")

    batch = {
        "mix": pad_sequence(
            [item["mix"] for item in dataset_items],
            batch_first=True,
            padding_value=0.0,
        ),
        "audio_length": torch.tensor(
            [item["audio_length"] for item in dataset_items],
            dtype=torch.long,
        ),
        "filename": [item["filename"] for item in dataset_items],
    }

    has_sources = ["sources" in item for item in dataset_items]

    if any(has_sources) and not all(has_sources):
        raise ValueError("Batch contains a mix of labeled and unlabeled items")

    if all(has_sources):
        # Для pad_sequence время должно быть первым измерением.
        sources = pad_sequence(
            [item["sources"].transpose(0, 1) for item in dataset_items],
            batch_first=True,
            padding_value=0.0,
        )
        batch["sources"] = sources.transpose(1, 2).contiguous()

    return batch