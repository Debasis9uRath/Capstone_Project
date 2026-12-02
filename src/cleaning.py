import os
import numpy as np
import pandas as pd

AUDIT_COLS = ["distance_km", "prep_time_min", "rider_load", "weather"]
DEFAULT_REPORT_PATH = "reports/partA_data_audit.md"


def _missing_count(data: pd.DataFrame) -> int:
    """Count total missing cells across the four audited columns."""
    return int(data[AUDIT_COLS].isna().sum().sum())


def append_audit_row(
    step_label: str,
    row_count: int,
    missing_count: int,
    report_path: str = DEFAULT_REPORT_PATH,
) -> None:
    """Append a row (e.g., outlier flags or post-imputation) to the audit table."""
    os.makedirs(os.path.dirname(report_path) or ".", exist_ok=True)
    if not os.path.exists(report_path):
        header = (
            "| Step | Row Count | Missing Values |\n"
            "| :--- | ---: | ---: |\n"
        )
        with open(report_path, "w", encoding="utf-8") as f:
            f.write(header)

    with open(report_path, "a", encoding="utf-8") as f:
        f.write(f"| {step_label} | {int(row_count):,} | {int(missing_count):,} |\n")


def log_outlier_and_imputation_audit(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    imputed_df: pd.DataFrame,
    outlier_flag_cols: list[str] | None = None,
    report_path: str = DEFAULT_REPORT_PATH,
) -> None:
    """Append outlier flag counts (train/test) and post-imputation counts to the audit table."""
    if outlier_flag_cols:
        present_train = [c for c in outlier_flag_cols if c in train_df.columns]
        present_test = [c for c in outlier_flag_cols if c in test_df.columns]
        train_flags = int(train_df[present_train].sum().sum()) if present_train else 0
        test_flags = int(test_df[present_test].sum().sum()) if present_test else 0
    else:
        train_flags = 0
        test_flags = 0

    append_audit_row(
        f"Outlier flags (train: {train_flags:,} flags)",
        len(train_df),
        _missing_count(train_df),
        report_path=report_path,
    )
    append_audit_row(
        f"Outlier flags (test: {test_flags:,} flags)",
        len(test_df),
        _missing_count(test_df),
        report_path=report_path,
    )
    append_audit_row(
        "After imputation",
        len(imputed_df),
        _missing_count(imputed_df),
        report_path=report_path,
    )


def clean_orders(
    df: pd.DataFrame,
    report_path: str = DEFAULT_REPORT_PATH,
) -> pd.DataFrame:
    """Apply Cleaning Steps 1–4 to df and write the audit log table to Markdown."""
    df = df.copy()
    audit_rows: list[tuple[str, int, int]] = []

    def log_step(step_name: str, data: pd.DataFrame) -> None:
        audit_rows.append((step_name, int(len(data)), _missing_count(data)))

    # Raw baseline before Cleaning Step 1
    log_step("Raw loaded", df)

    # 1. Remove exact duplicate rows, keeping the first occurrence;
    df = df.drop_duplicates(keep="first").reset_index(drop=True)
    log_step("Cleaning Step 1", df)

    # 2. Standardise strings: strip whitespace, convert city to title case,
    # map "Bangalore" to "Bengaluru", and replace the text NA in weather with a
    # true missing value (the missing count rises at this cleaning step);
    str_cols = df.select_dtypes(include=["object", "string"]).columns
    for col in str_cols:
        mask = df[col].notna()
        df.loc[mask, col] = df.loc[mask, col].astype(str).str.strip()

    df["city"] = df["city"].str.title().replace({"Bangalore": "Bengaluru"})
    df["weather"] = df["weather"].replace({"NA": np.nan})
    log_step("Cleaning Step 2", df)

    # 3. Correct types: convert order_value_inr from text such as INR 1,240 to a float,
    # and parse order_ts into a datetime by parsing each of the two formats with its own
    # explicit format string (%Y-%m-%d %H:%M for the year-first strings and %d/%m/%Y %H:%M
    # for the day-first strings). pd.to_datetime over the whole column without a format
    # raises a ValueError (in pandas 3.1.1 on this file); with format="mixed" the
    # day-first strings whose day is 12 or less are silently read month-first (except
    # where day and month are equal), and with format="mixed", dayfirst=True the
    # year-first strings whose day is 12 or less are swapped instead (this swap is the
    # pandas 3.x behaviour; pandas 2.3 does not swap them); so parse each of the two
    # formats with its own explicit format string;
    df["order_value_inr"] = (
        df["order_value_inr"]
        .astype(str)
        .str.replace(r"(?i)\bINR\b", "", regex=True)
        .str.replace(",", "", regex=False)
        .str.strip()
        .replace({"": np.nan, "nan": np.nan, "None": np.nan})
        .astype(float)
    )

    ts_str = df["order_ts"].astype("string").str.strip()
    is_year_first = ts_str.str.match(r"^\d{4}-\d{2}-\d{2}", na=False)
    is_day_first = ts_str.str.match(r"^\d{2}/\d{2}/\d{4}", na=False)

    parsed_ts = pd.Series(pd.NaT, index=df.index, dtype="datetime64[ns]")
    parsed_ts.loc[is_year_first] = pd.to_datetime(
        ts_str.loc[is_year_first], format="%Y-%m-%d %H:%M", errors="raise"
    )
    parsed_ts.loc[is_day_first] = pd.to_datetime(
        ts_str.loc[is_day_first], format="%d/%m/%Y %H:%M", errors="raise"
    )

    unparsed = ts_str.notna() & parsed_ts.isna()
    if unparsed.any():
        bad_vals = ts_str.loc[unparsed].unique()[:5].tolist()
        raise ValueError(f"Unrecognised order_ts format(s): {bad_vals}")

    df["order_ts"] = parsed_ts
    log_step("Cleaning Step 3", df)

    # 4. Remove impossible values: rows with items equal to 0 and rows with negative distance_km;
    # (Leave remaining missing values and extreme baskets intact)
    keep_mask = (df["items"] != 0) & (df["distance_km"].isna() | (df["distance_km"] >= 0))
    df = df.loc[keep_mask].reset_index(drop=True)
    log_step("Cleaning Step 4", df)

    # Write Markdown audit table (ready for Task 4 rows to be appended)
    os.makedirs(os.path.dirname(report_path) or ".", exist_ok=True)
    table_lines = [
        "| Step | Row Count | Missing Values |",
        "| :--- | ---: | ---: |",
    ] + [f"| {step} | {rows:,} | {missing:,} |" for step, rows, missing in audit_rows]

    with open(report_path, "w", encoding="utf-8") as f:
        f.write("\n".join(table_lines) + "\n")

    return df