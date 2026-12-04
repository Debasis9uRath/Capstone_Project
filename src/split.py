from pathlib import Path
import pandas as pd
from sklearn.model_selection import train_test_split

from cleaning import flag_outliers, record_split


def split_and_save_orders(
    cleaned_df: pd.DataFrame,
    train_path: str | Path = "data/train.csv",
    test_path: str | Path = "data/test.csv",
    test_size: float = 0.20,
    seed: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split cleaned orders 80/20 stratified on `cancelled` with seed=42 and save CSVs."""
    train_df, test_df = train_test_split(
        cleaned_df,
        test_size=test_size,
        random_state=seed,
        stratify=cleaned_df["cancelled"],
    )

    train_df = train_df.reset_index(drop=True)
    test_df = test_df.reset_index(drop=True)

    # Log the split row BEFORE flag_outliers logs the outlier row
    record_split(train_df, test_df)

    train_df, test_df = flag_outliers(train_df, test_df)

    train_path = Path(train_path)
    test_path = Path(test_path)
    train_path.parent.mkdir(parents=True, exist_ok=True)
    test_path.parent.mkdir(parents=True, exist_ok=True)

    train_df.to_csv(train_path, index=False)
    test_df.to_csv(test_path, index=False)

    return train_df, test_df