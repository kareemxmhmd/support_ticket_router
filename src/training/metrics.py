from typing import Any, Sequence

from sklearn.metrics import classification_report, confusion_matrix, f1_score


def compute_metrics(
    y_true: Sequence[int],
    y_pred: Sequence[int],
    target_names: list[str] | None = None,
) -> dict[str, Any]:
    macro_f1 = float(f1_score(y_true, y_pred, average="macro", zero_division=0))
    report = classification_report(
        y_true,
        y_pred,
        target_names=target_names,
        zero_division=0,
        output_dict=True,
    )
    cm = confusion_matrix(y_true, y_pred).tolist()

    return {
        "macro_f1": macro_f1,
        "classification_report": report,
        "confusion_matrix": cm,
    }
