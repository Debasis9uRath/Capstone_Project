import sys
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"

if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from cleaning import (
    AUDIT_COLS,
    assert_cleaned_orders,
    clean_orders,
    impute_train_test,
    write_validation_results,
)
from split import split_and_save_orders


def main() -> None:
    data_dir = PROJECT_ROOT / "data"

    raw_df = pd.read_csv(
        data_dir / "orders.csv",
        keep_default_na=False,
        na_values=[""],
    )

    cleaned_df = clean_orders(raw_df)
    assert_cleaned_orders(cleaned_df)
    assert len(cleaned_df) == 11_960, f"Expected 11,960 clean rows, got {len(cleaned_df):,}."

    train_df, test_df = split_and_save_orders(
        cleaned_df,
        train_path=data_dir / "train.csv",
        test_path=data_dir / "test.csv",
        test_size=0.20,
        seed=42,
    )

    train_imp, test_imp = impute_train_test(train_df, test_df)
    train_imp.to_csv(data_dir / "train_imputed.csv", index=False)
    test_imp.to_csv(data_dir / "test_imputed.csv", index=False)

    # Verify anomaly_truth preservation
    anomaly_truth = pd.read_csv(data_dir / "anomaly_truth.csv")
    retained_ids = sorted(set(cleaned_df["order_id"]).intersection(anomaly_truth["order_id"]))
    raw_by_id = raw_df.drop_duplicates("order_id", keep="first").set_index("order_id")
    cleaned_by_id = cleaned_df.set_index("order_id")

    pd.testing.assert_series_equal(
        cleaned_by_id.loc[retained_ids, "items"].sort_index(),
        raw_by_id.loc[retained_ids, "items"].sort_index(),
        check_names=False,
        check_dtype=False,
    )
    orig_values = pd.to_numeric(
        raw_by_id.loc[retained_ids, "order_value_inr"]
        .astype(str)
        .str.replace(r"(?i)\bINR\b", "", regex=True)
        .str.replace(",", "", regex=False)
        .str.strip(),
        errors="raise",
    ).sort_index()
    np.testing.assert_allclose(
        cleaned_by_id.loc[retained_ids, "order_value_inr"].sort_index().to_numpy(),
        orig_values.to_numpy(),
    )

    missing_after_clean = cleaned_df[list(AUDIT_COLS)].isna().sum().to_dict()
    missing_after_impute = int(train_imp.isna().sum().sum() + test_imp.isna().sum().sum())

    checks = [
        ("Raw order rows", f"{len(raw_df):,}"),
        ("Cleaned order rows", f"{len(cleaned_df):,}"),
        ("Duplicate rows remaining post-cleaning", f"{int(cleaned_df.duplicated().sum()):,}"),
        ("Standardized city values", ", ".join(sorted(cleaned_df["city"].unique()))),
        (
            "Parsed timestamp range",
            f"{cleaned_df['order_ts'].min()} through {cleaned_df['order_ts'].max()}",
        ),
        ("Timestamp parse errors", f"{int(cleaned_df['order_ts'].isna().sum()):,}"),
        ("order_value_inr dtype", str(cleaned_df["order_value_inr"].dtype)),
        ("Rows with items == 0 post-cleaning", f"{int(cleaned_df['items'].eq(0).sum()):,}"),
        ("Rows with negative distance post-cleaning", f"{int(cleaned_df['distance_km'].lt(0).sum()):,}"),
        ("Missing cells post-cleaning by audited column", str(missing_after_clean)),
        ("Train / test split counts", f"{len(train_df):,} / {len(test_df):,}"),
        (
            "Value outlier flags (train / test)",
            f"{int(train_df['is_value_outlier'].sum()):,} / {int(test_df['is_value_outlier'].sum()):,}",
        ),
        ("Anomaly-truth IDs preserved post-cleaning", f"{len(retained_ids):,} / {len(anomaly_truth):,}"),
        ("Preserved anomaly items and INR values intact", "yes"),
        ("Orders with items > 6 post-cleaning", f"{int(cleaned_df['items'].gt(6).sum()):,}"),
        ("Orders with value >= INR 14,000 post-cleaning", f"{int(cleaned_df['order_value_inr'].ge(14_000).sum()):,}"),
        ("Missing cells post-imputation (train + test)", f"{missing_after_impute:,}"),
    ]
    write_validation_results(checks)

    for label, result in checks:
        print(f"{label}: {result}")
    print(
        f"Wrote data/train.csv ({len(train_df):,}) & data/test.csv ({len(test_df):,}) "
        f"plus data/train_imputed.csv & data/test_imputed.csv."
    )


if __name__ == "__main__":
    main()