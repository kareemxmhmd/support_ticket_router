from pathlib import Path

from src.config import load_config
from src.data.clean import clean_tickets, split_tickets


def main(config_path: str | Path = "configs/config.yaml") -> None:
    config = load_config(config_path)

    paths_cfg = config["paths"]
    data_cfg = config["data"]

    df_clean = clean_tickets(
        input_path=paths_cfg["raw_data"],
        output_path=paths_cfg["processed_data"],
        language=data_cfg["language"],
        columns_to_drop=data_cfg.get("columns_to_drop"),
    )

    train_df, val_df, test_df = split_tickets(
        df=df_clean,
        splits_dir=paths_cfg["splits_dir"],
        train_ratio=data_cfg["train_ratio"],
        val_ratio=data_cfg["val_ratio"],
        test_ratio=data_cfg["test_ratio"],
        seed=config["seed"],
    )

    print(
        f"Prepared data: total={len(df_clean)}, "
        f"train={len(train_df)}, val={len(val_df)}, test={len(test_df)}"
    )


if __name__ == "__main__":
    main()
