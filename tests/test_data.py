import pytest
import torch

from src.data.dataset import TicketDataset, build_label_map, make_collate_fn
from src.data.text import format_ticket_text


class DummyTokenizer:
    def __call__(self, text: str, truncation: bool = True, max_length: int = 256):
        tokens = text.split()
        if truncation:
            tokens = tokens[:max_length]
        ids = [i + 1 for i in range(len(tokens))]
        return {"input_ids": ids, "attention_mask": [1] * len(ids)}


def test_format_ticket_text_merges_subject_first():
    assert format_ticket_text("  Login Issue ", " Cannot sign in  ") == "Login Issue Cannot sign in"


def test_format_ticket_text_handles_none_and_nan():
    assert format_ticket_text(None, "Only body") == "Only body"
    assert format_ticket_text(float("nan"), "Only body") == "Only body"
    assert format_ticket_text("Only subject", None) == "Only subject"
    assert format_ticket_text(None, float("nan")) == ""


def test_build_label_map_is_deterministic():
    label_map = build_label_map(["Sales", "Billing", "IT", "Billing"])
    assert label_map == {"Billing": 0, "IT": 1, "Sales": 2}


def test_ticket_dataset_validation():
    tok = DummyTokenizer()
    label_map = {"IT": 0}
    with pytest.raises(ValueError):
        TicketDataset(["a"], ["IT", "IT"], tok, max_len=10, label_map=label_map)
    with pytest.raises(ValueError):
        TicketDataset(["a"], ["IT"], tok, max_len=0, label_map=label_map)

    ds = TicketDataset(["a"], ["Unknown"], tok, max_len=10, label_map=label_map)
    with pytest.raises(KeyError):
        _ = ds[0]


def test_collate_fn_dynamic_padding_shapes():
    tok = DummyTokenizer()
    label_map = {"IT": 0, "Billing": 1}
    ds = TicketDataset(
        texts=["short", "a much longer ticket text"],
        labels=["IT", "Billing"],
        tokenizer=tok,
        max_len=10,
        label_map=label_map,
    )
    collate_fn = make_collate_fn(pad_token_id=99)
    batch = collate_fn([ds[0], ds[1]])

    assert batch["input_ids"].shape == (2, 5)
    assert batch["attention_mask"].shape == (2, 5)
    assert batch["labels"].shape == (2,)
    assert batch["input_ids"].dtype == torch.long
    assert batch["attention_mask"].dtype == torch.long
    assert batch["labels"].dtype == torch.long
    assert batch["input_ids"][0].tolist() == [1, 99, 99, 99, 99]
    assert batch["attention_mask"][0].tolist() == [1, 0, 0, 0, 0]
