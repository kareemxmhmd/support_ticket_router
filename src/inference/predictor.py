import json
from pathlib import Path
from typing import Any

import torch
from transformers import AutoTokenizer

from src.model.classifier import TicketClassifier
from src.data.text import format_ticket_text


class TicketPredictor:

    def __init__(
        self,
        artifacts_dir: str | Path = "artifacts",
        model_name: str = "distilbert-base-uncased",
        max_len: int = 256,
    ) -> None:
        self.artifacts_dir = Path(artifacts_dir)
        self.max_len = max_len
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        with (self.artifacts_dir / "label_map.json").open("r", encoding="utf-8") as f:
            self.label_map: dict[str, int] = json.load(f)
        self.id_to_label = {idx: label for label, idx in self.label_map.items()}

        self.tokenizer = AutoTokenizer.from_pretrained(self.artifacts_dir / "tokenizer")

        self.model = TicketClassifier(
            model_name=model_name,
            num_classes=len(self.label_map),
        ).to(self.device)
        self.model.load_state_dict(
            torch.load(
                self.artifacts_dir / "model.pt",
                map_location=self.device,
                weights_only=True,
            )
        )
        self.model.eval()

    @torch.no_grad()
    def predict(self, subject: str | None, body: str | None) -> dict[str, Any]:
        text = format_ticket_text(subject, body)
        if not text:
            raise ValueError("Ticket subject and body cannot both be empty.")

        encoding = self.tokenizer(
            text,
            truncation=True,
            max_length=self.max_len,
            return_tensors="pt",
        )
        input_ids = encoding["input_ids"].to(self.device)
        attention_mask = encoding["attention_mask"].to(self.device)

        logits = self.model(input_ids=input_ids, attention_mask=attention_mask)
        probs = torch.softmax(logits, dim=-1)[0]
        confidence, pred_idx = torch.max(probs, dim=-1)

        return {
            "queue": self.id_to_label[int(pred_idx.item())],
            "confidence": round(float(confidence.item()), 4),
        }
