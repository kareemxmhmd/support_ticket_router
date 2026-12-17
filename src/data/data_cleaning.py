from pathlib import Path
import pandas as pd


INPUT_PATH = Path("data/raw/aa_dataset-tickets-multi-lang-5-2-50-version.csv")
OUTPUT_PATH = Path("data/processed/tickets_en_clean.csv")

COLUMNS_TO_DROP = [
    "type",
    "priority",
    "answer",
    "version",
    "tag_1",
    "tag_2",
    "tag_3",
    "tag_4",
    "tag_5",
    "tag_6",
    "tag_7",
    "tag_8",
]


def clean_tickets(
    input_path: Path = INPUT_PATH,
    output_path: Path = OUTPUT_PATH,
) -> pd.DataFrame:
    df = pd.read_csv(input_path)

    df_en = (
        df[df["language"].str.strip().str.lower() == "en"]
        .copy()
        .drop(columns=["language"])
        .reset_index(drop=True)
    )

    df_clear = df_en.drop(columns=COLUMNS_TO_DROP)

    df_clear["text"] = (
        df_clear["subject"].fillna("").astype(str).str.strip()
        + " "
        + df_clear["body"].fillna("").astype(str).str.strip()
    ).str.strip()

    df_clear = df_clear.drop(columns=["subject", "body"]).reset_index(drop=True)

    df_clear.to_csv(output_path, index=False)
    return df_clear


if __name__ == "__main__":
    clean_tickets()
