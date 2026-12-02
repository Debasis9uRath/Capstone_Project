import os
import numpy as np
import pandas as pd

AUDIT_COLS = ["distance_km", "prep_time_min", "rider_load", "weather"]

df = pd.read_csv(r"E:\CAPSTONE\data\orders.csv", keep_default_na=False, na_values=[""])


def clean_orders(
    df: pd.DataFrame,
    report_path: str = "reports/partA_data_audit.md",
) -> pd.DataFrame:
    df = df.copy()
    audit_rows: list[tuple[str, int, int]] = []

    def log_step(step_name: str, data: pd.DataFrame) -> None:
        audit_rows.append((
            step_name,
            int(len(data)),
            int(data[AUDIT_COLS].isna().sum().sum()),
        ))

    # Step 1: Remove exact duplicate rows, keeping first occurrence
    df = df.drop_duplicates(keep="first").reset_index(drop=True)
    log_step("Cleaning Step 1", df)

    # Step 2: Standardise strings, normalise city, and convert literal "NA" in weather to NaN
    str_cols = df.select_dtypes(include=["object", "string"]).columns
    for col in str_cols:
        mask = df[col].notna()
        df.loc[mask, col] = df.loc[mask, col].astype(str).str.strip()

    df["city"] = df["city"].str.title().replace({"Bangalore": "Bengaluru"})
    df["weather"] = df["weather"].replace({"NA": np.nan})
    log_step("Cleaning Step 2", df)

    # Step 3: Correct types for order_value_inr (float) and order_ts (datetime)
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
        raise ValueError(f"Unrecognised order_ts values: {ts_str.loc[unparsed].unique()[:5].tolist()}")

    df["order_ts"] = parsed_ts
    log_step("Cleaning Step 3", df)

    # Step 4: Remove impossible values (items == 0 or distance_km < 0)
    keep_mask = (df["items"] != 0) & (df["distance_km"].isna() | (df["distance_km"] >= 0))
    df = df.loc[keep_mask].reset_index(drop=True)
    log_step("Cleaning Step 4", df)

    os.makedirs(os.path.dirname(report_path) or ".", exist_ok=True)
    table_lines = [
        "| Step | Row Count | Missing Values |",
        "| :--- | ---: | ---: |",
    ] + [f"| {step} | {rows} | {missing} |" for step, rows, missing in audit_rows]

    with open(report_path, "w", encoding="utf-8") as f:
        f.write("\n".join(table_lines) + "\n")

    return df


cleaned_df = clean_orders(df)








