from pathlib import Path
import pandas as pd
from sklearn.model_selection import train_test_split

from support_ticket_router.data.text import format_ticket_text


def clean_tickets(
    input_path: str | Path,
    output_path: str | Path | None = None,
    language: str = "en",
    columns_to_drop: list[str] | None = None,
) -> pd.DataFrame:
    """Load raw tickets, filter language, drop leakage columns, format text, and deduplicate."""
    df = pd.read_csv(input_path)

    df_lang = (
        df[df["language"].fillna("").astype(str).str.strip().str.lower() == language.lower()]
        .copy()
        .drop(columns=["language"])
    )

    df_clean = df_lang.drop(columns=columns_to_drop or [], errors="ignore")

    df_clean["text"] = [
        format_ticket_text(subj, body)
        for subj, body in zip(df_clean["subject"], df_clean["body"])
    ]

    df_clean = df_clean.drop(columns=["subject", "body"])
    df_clean = df_clean.dropna(subset=["queue"])
    df_clean = df_clean[df_clean["text"] != ""]
    df_clean = df_clean.drop_duplicates(subset=["text"]).reset_index(drop=True)

    if output_path is not None:
        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        df_clean.to_csv(out, index=False)

    return df_clean


def split_tickets(
    df: pd.DataFrame,
    splits_dir: str | Path,
    train_ratio: float = 0.8,
    val_ratio: float = 0.1,
    test_ratio: float = 0.1,
    seed: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Perform stratified train/val/test split and save CSVs to splits_dir."""
    if not abs((train_ratio + val_ratio + test_ratio) - 1.0) < 1e-6:
        raise ValueError("train_ratio, val_ratio, and test_ratio must sum to 1.0")

    train_df, temp_df = train_test_split(
        df,
        test_size=(1.0 - train_ratio),
        stratify=df["queue"],
        random_state=seed,
    )

    relative_test_ratio = test_ratio / (val_ratio + test_ratio)
    val_df, test_df = train_test_split(
        temp_df,
        test_size=relative_test_ratio,
        stratify=temp_df["queue"],
        random_state=seed,
    )

    out_dir = Path(splits_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    train_df.reset_index(drop=True).to_csv(out_dir / "train.csv", index=False)
    val_df.reset_index(drop=True).to_csv(out_dir / "val.csv", index=False)
    test_df.reset_index(drop=True).to_csv(out_dir / "test.csv", index=False)

    return train_df, val_df, test_df
