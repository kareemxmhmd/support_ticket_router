import json
from pathlib import Path

import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from transformers import AutoTokenizer

from src.data.dataset import TicketDataset, make_collate_fn
from src.model.classifier import TicketClassifier
from src.training.metrics import compute_metrics
from src.training.trainer import evaluate_model
from src.config import load_config


MODEL_NAME = "distilbert-base-uncased"


def main(config_path: str | Path = "configs/config.yaml") -> None:
    config = load_config(config_path)

    splits_dir = Path(config["paths"]["splits_dir"])
    artifacts_dir = Path(config["paths"]["artifacts_dir"])

    with (artifacts_dir / "label_map.json").open("r", encoding="utf-8") as f:
        label_map: dict[str, int] = json.load(f)

    id_to_label = {idx: label for label, idx in label_map.items()}
    target_names = [id_to_label[i] for i in range(len(id_to_label))]

    tokenizer = AutoTokenizer.from_pretrained(artifacts_dir / "tokenizer")
    pad_token_id = tokenizer.pad_token_id

    test_df = pd.read_csv(splits_dir / "test.csv")
    test_dataset = TicketDataset(
        texts=test_df["text"].tolist(),
        labels=test_df["queue"].tolist(),
        tokenizer=tokenizer,
        max_len=config["data"]["max_len"],
        label_map=label_map,
    )

    collate_fn = make_collate_fn(pad_token_id=pad_token_id)
    test_loader = DataLoader(
        test_dataset,
        batch_size=config["training"]["batch_size"],
        shuffle=False,
        num_workers=config["training"]["num_workers"],
        collate_fn=collate_fn,
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = TicketClassifier(
        model_name=MODEL_NAME,
        num_classes=len(label_map),
    ).to(device)
    model.load_state_dict(
        torch.load(artifacts_dir / "model.pt", map_location=device, weights_only=True)
    )

    criterion = nn.CrossEntropyLoss()
    test_loss, y_true, y_pred = evaluate_model(model, test_loader, criterion, device)
    metrics = compute_metrics(y_true, y_pred, target_names=target_names)
    metrics["test_loss"] = test_loss

    metrics_path = artifacts_dir / "metrics.json"
    with metrics_path.open("w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2, ensure_ascii=False)

    print(
        f"Test complete | test_loss={test_loss:.4f} | "
        f"test_macro_f1={metrics['macro_f1']:.4f} | saved={metrics_path}"
    )


if __name__ == "__main__":
    main()
