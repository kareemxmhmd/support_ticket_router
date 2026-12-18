import json
from pathlib import Path
from typing import Any, Callable, Sequence

import torch
from torch.utils.data import Dataset


def build_label_map(
    labels: Sequence[str],
    output_path: str | Path | None = None,
) -> dict[str, int]:
    unique_labels = sorted(set(labels))
    label_map = {label: idx for idx, label in enumerate(unique_labels)}

    if output_path is not None:
        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        with out.open("w", encoding="utf-8") as f:
            json.dump(label_map, f, indent=2, ensure_ascii=False)

    return label_map


class TicketDataset(Dataset):

    def __init__(
        self,
        texts: Sequence[str],
        labels: Sequence[str],
        tokenizer: Any,
        max_len: int,
        label_map: dict[str, int],
    ) -> None:
        if len(texts) != len(labels):
            raise ValueError(
                f"texts and labels must have the same length, got {len(texts)} and {len(labels)}"
            )
        if max_len <= 0:
            raise ValueError(f"max_len must be > 0, got {max_len}")

        self.texts = list(texts)
        self.labels = list(labels)
        self.tokenizer = tokenizer
        self.max_len = max_len
        self.label_map = label_map

    def __len__(self) -> int:
        return len(self.texts)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        text = self.texts[idx]
        label_str = self.labels[idx]
        if label_str not in self.label_map:
            raise KeyError(f"Unknown label: {label_str!r}")

        encoding = self.tokenizer(
            text,
            truncation=True,
            max_length=self.max_len,
        )
        input_ids = encoding["input_ids"]
        attention_mask = encoding["attention_mask"]

        return {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "label_id": self.label_map[label_str],
        }


def make_collate_fn(pad_token_id: int) -> Callable[[list[dict[str, Any]]], dict[str, torch.Tensor]]:

    def collate_fn(batch: list[dict[str, Any]]) -> dict[str, torch.Tensor]:
        max_batch_len = max(len(item["input_ids"]) for item in batch)

        padded_input_ids = []
        padded_attention_masks = []
        label_ids = []

        for item in batch:
            pad_len = max_batch_len - len(item["input_ids"])
            padded_input_ids.append(item["input_ids"] + [pad_token_id] * pad_len)
            padded_attention_masks.append(item["attention_mask"] + [0] * pad_len)
            label_ids.append(item["label_id"])

        return {
            "input_ids": torch.tensor(padded_input_ids, dtype=torch.long),
            "attention_mask": torch.tensor(padded_attention_masks, dtype=torch.long),
            "labels": torch.tensor(label_ids, dtype=torch.long),
        }

    return collate_fn
