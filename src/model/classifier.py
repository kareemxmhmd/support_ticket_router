import torch
import torch.nn as nn
from transformers import AutoModelForSequenceClassification


class TicketClassifier(nn.Module):

    def __init__(
        self,
        model_name: str = "distilbert-base-uncased",
        num_classes: int = 10,
    ) -> None:
        super().__init__()
        self.model = AutoModelForSequenceClassification.from_pretrained(
            model_name,
            num_labels=num_classes,
        )

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
    ) -> torch.Tensor:
        outputs = self.model(input_ids=input_ids, attention_mask=attention_mask)
        return outputs.logits
