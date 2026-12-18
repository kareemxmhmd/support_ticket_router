from pathlib import Path

import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from transformers import AutoTokenizer

from src.data.dataset import TicketDataset, build_label_map, make_collate_fn
from src.model.classifier import TicketClassifier
from src.training.metrics import plot_learning_curve
from src.training.trainer import fit
from src.config import load_config


MODEL_NAME = "distilbert-base-uncased"


def main(config_path: str | Path = "configs/config.yaml") -> None:
    config = load_config(config_path)
    seed = config["seed"]
    torch.manual_seed(seed)

    splits_dir = Path(config["paths"]["splits_dir"])
    artifacts_dir = Path(config["paths"]["artifacts_dir"])
    artifacts_dir.mkdir(parents=True, exist_ok=True)

    train_df = pd.read_csv(splits_dir / "train.csv")
    val_df = pd.read_csv(splits_dir / "val.csv")

    label_map = build_label_map(
        train_df["queue"].tolist(),
        output_path=artifacts_dir / "label_map.json",
    )

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    tokenizer.save_pretrained(artifacts_dir / "tokenizer")
    pad_token_id = tokenizer.pad_token_id

    max_len = config["data"]["max_len"]
    batch_size = config["training"]["batch_size"]
    num_workers = config["training"]["num_workers"]

    train_dataset = TicketDataset(
        texts=train_df["text"].tolist(),
        labels=train_df["queue"].tolist(),
        tokenizer=tokenizer,
        max_len=max_len,
        label_map=label_map,
    )
    val_dataset = TicketDataset(
        texts=val_df["text"].tolist(),
        labels=val_df["queue"].tolist(),
        tokenizer=tokenizer,
        max_len=max_len,
        label_map=label_map,
    )

    collate_fn = make_collate_fn(pad_token_id=pad_token_id)
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        collate_fn=collate_fn,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        collate_fn=collate_fn,
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = TicketClassifier(
        model_name=MODEL_NAME,
        num_classes=len(label_map),
    ).to(device)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=config["training"]["learning_rate"],
        weight_decay=0.01,
    )
    criterion = nn.CrossEntropyLoss()

    result = fit(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        optimizer=optimizer,
        criterion=criterion,
        epochs=config["training"]["epochs"],
        device=device,
        artifacts_dir=artifacts_dir,
    )

    plot_learning_curve(result["history"], artifacts_dir / "learning_curve.png")
    print(f"Training complete. Best val_macro_f1={result['best_val_macro_f1']:.4f}")


if __name__ == "__main__":
    main()
