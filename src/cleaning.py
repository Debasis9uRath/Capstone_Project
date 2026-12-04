from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

AUDIT_COLS = ("distance_km", "prep_time_min", "rider_load", "weather")
PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_REPORT_PATH = PROJECT_ROOT / "reports" / "partA_data_audit.md"

_AUDIT_START = "<!-- CLEANING_AUDIT_START -->"
_AUDIT_END = "<!-- CLEANING_AUDIT_END -->"
_RESULTS_START = "<!-- VALIDATION_RESULTS_START -->"
_RESULTS_END = "<!-- VALIDATION_RESULTS_END -->"

ALLOWED_CITIES = {"Bengaluru", "Mumbai", "Delhi", "Hyderabad", "Pune"}
WINDOW_START = pd.Timestamp("2026-01-01 00:00:00")
WINDOW_END = pd.Timestamp("2026-04-30 23:59:59")


def _missing_count(data: pd.DataFrame) -> int:
    """Count total missing cells across the four audited columns."""
    return int(data.loc[:, list(AUDIT_COLS)].isna().sum().sum())


def update_report_block(
    start_marker: str,
    end_marker: str,
    body: str,
    report_path: str | Path = DEFAULT_REPORT_PATH,
) -> None:
    """Insert or replace a marked Markdown block without overwriting other sections."""
    path = Path(report_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    text = path.read_text(encoding="utf-8") if path.exists() else ""
    start = text.find(start_marker)
    end = text.find(end_marker)
    block = f"{start_marker}\n{body.rstrip()}\n{end_marker}"

    if start >= 0 and end > start:
        text = text[:start] + block + text[end + len(end_marker) :]
    else:
        if "TODO:" in text or not text.strip():
            text = (
                "# Part A: Data Foundation & Statistical Audit\n\n"
                "Generated programmatically from the dataset pipeline; "
                "counts reflect runtime measurements.\n\n"
            )
        else:
            text = text.rstrip() + "\n\n"
        text += block + "\n"

    path.write_text(text, encoding="utf-8")


def _render_audit_table(
    rows: list[dict[str, Any]],
    report_path: str | Path = DEFAULT_REPORT_PATH,
) -> None:
    lines = [
        "## Data cleaning, outlier flagging & imputation log",
        "",
        "| Step | Rows after step | Missing cells in distance_km, prep_time_min, rider_load, weather | Details |",
        "|---|---:|---:|---|",
    ]
    for row in rows:
        detail = str(row["details"]).replace("|", "&#124;")
        lines.append(
            f"| {row['step']} | {int(row['rows']):,} | {int(row['missing']):,} | {detail} |"
        )
    update_report_block(_AUDIT_START, _AUDIT_END, "\n".join(lines), report_path=report_path)


def append_audit_step(
    step: str,
    frame: pd.DataFrame,
    details: str,
    report_path: str | Path = DEFAULT_REPORT_PATH,
) -> None:
    """Append a step row into the CLEANING_AUDIT block while preserving prior rows."""
    path = Path(report_path)
    existing_rows: list[dict[str, Any]] = []

    if path.exists():
        text = path.read_text(encoding="utf-8")
        start = text.find(_AUDIT_START)
        end = text.find(_AUDIT_END)
        if start >= 0 and end > start:
            block_lines = text[start + len(_AUDIT_START) : end].strip().splitlines()
            for line in block_lines:
                if (
                    line.startswith("|")
                    and not line.startswith("| Step ")
                    and not line.startswith("|---")
                ):
                    parts = [part.strip() for part in line.strip("|").split("|")]
                    if len(parts) == 4:
                        existing_rows.append(
                            {
                                "step": parts[0],
                                "rows": int(parts[1].replace(",", "")),
                                "missing": int(parts[2].replace(",", "")),
                                "details": parts[3].replace("&#124;", "|"),
                            }
                        )

    existing_rows.append(
        {
            "step": step,
            "rows": len(frame),
            "missing": _missing_count(frame),
            "details": details,
        }
    )
    _render_audit_table(existing_rows, report_path=report_path)


def record_split(
    train: pd.DataFrame,
    test: pd.DataFrame,
    report_path: str | Path = DEFAULT_REPORT_PATH,
) -> None:
    """Log the train/test split step using the combined row count."""
    combined = pd.concat([train, test], axis=0)
    append_audit_step(
        "Task 4: stratified 80/20 train/test split",
        combined,
        f"Seed 42; train={len(train):,}, test={len(test):,}; missing entries left intact.",
        report_path=report_path,
    )


def clean_orders(
    df: pd.DataFrame,
    report_path: str | Path = DEFAULT_REPORT_PATH,
) -> pd.DataFrame:
    """Apply Cleaning Steps 1-4 to df and write the audit log table to Markdown."""
    cleaned = df.copy()
    audit_rows: list[dict[str, Any]] = []

    def log_step(step: str, frame: pd.DataFrame, details: str) -> None:
        audit_rows.append(
            {
                "step": step,
                "rows": len(frame),
                "missing": _missing_count(frame),
                "details": details,
            }
        )

    # Raw baseline before Cleaning Step 1
    log_step(
        "Raw input",
        cleaned,
        "Loaded with keep_default_na=False and na_values=['']; text 'NA' in weather stays as string.",
    )

    # 1. Remove exact duplicate rows, keeping the first occurrence
    before = len(cleaned)
    cleaned = cleaned.drop_duplicates(keep="first").reset_index(drop=True)
    log_step(
        "Cleaning step 1: remove exact duplicates",
        cleaned,
        f"Dropped {before - len(cleaned):,} exact duplicate rows, keeping the first occurrence.",
    )

    # 2. Standardise strings: strip whitespace, convert city to title case,
    # map "Bangalore" to "Bengaluru", and replace text "NA" in weather with missing.
    str_cols = cleaned.select_dtypes(include=["object", "string"]).columns
    for col in str_cols:
        mask = cleaned[col].notna()
        cleaned.loc[mask, col] = cleaned.loc[mask, col].astype(str).str.strip()

    cleaned["city"] = cleaned["city"].str.title().replace({"Bangalore": "Bengaluru"})
    weather_na_count = int(cleaned["weather"].eq("NA").sum())
    cleaned["weather"] = cleaned["weather"].replace({"NA": np.nan})
    log_step(
        "Cleaning step 2: standardize strings",
        cleaned,
        f"Stripped whitespace, standardized casing, mapped Bangalore to Bengaluru, "
        f"and converted {weather_na_count:,} weather 'NA' strings to missing.",
    )

    # 3. Correct types: parse order_value_inr to float and parse order_ts using
    # explicit format strings per format to avoid pandas mixed/dayfirst ambiguities.
    cleaned["order_value_inr"] = (
        cleaned["order_value_inr"]
        .astype(str)
        .str.replace(r"(?i)\bINR\b", "", regex=True)
        .str.replace(",", "", regex=False)
        .str.strip()
        .replace({"": np.nan, "nan": np.nan, "None": np.nan})
        .astype(float)
    )

    ts_str = cleaned["order_ts"].astype("string").str.strip()
    is_year_first = ts_str.str.fullmatch(r"\d{4}-\d{2}-\d{2} \d{2}:\d{2}", na=False)
    is_day_first = ts_str.str.fullmatch(r"\d{2}/\d{2}/\d{4} \d{2}:\d{2}", na=False)

    parsed_ts = pd.Series(pd.NaT, index=cleaned.index, dtype="datetime64[ns]")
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

    cleaned["order_ts"] = parsed_ts
    log_step(
        "Cleaning step 3: correct types",
        cleaned,
        f"Cast order_value_inr to float and parsed {int(is_year_first.sum()):,} "
        f"year-first plus {int(is_day_first.sum()):,} day-first timestamps using "
        "explicit formats.",
    )

    # 4. Remove impossible values: items == 0 and non-positive distance_km;
    # leave remaining missing values and extreme baskets intact.
    zero_items = cleaned["items"].eq(0).fillna(False)
    non_positive_dist = cleaned["distance_km"].le(0).fillna(False)
    impossible = zero_items | non_positive_dist
    cleaned = cleaned.loc[~impossible].reset_index(drop=True)
    log_step(
        "Cleaning step 4: remove impossible values",
        cleaned,
        f"Dropped {int(zero_items.sum()):,} rows with items == 0 and "
        f"{int(non_positive_dist.sum()):,} rows with non-positive distance_km "
        f"({int(impossible.sum()):,} unique rows total); extreme baskets kept.",
    )

    _render_audit_table(audit_rows, report_path=report_path)
    return cleaned


def assert_cleaned_orders(df: pd.DataFrame) -> None:
    """Assert post-cleaning invariants on the cleaned orders DataFrame."""
    assert not df.duplicated().any(), "Duplicate rows found after cleaning."

    city_vals = set(df["city"].dropna().unique())
    assert city_vals == ALLOWED_CITIES and not df["city"].isna().any(), (
        f"Unexpected or missing city values: {sorted(city_vals)}"
    )

    assert (df["items"] >= 1).all(), (
        f"Found items less than 1: {df.loc[df['items'] < 1, 'items'].tolist()[:5]}"
    )

    present_dist = df["distance_km"].dropna()
    assert (present_dist > 0).all(), (
        f"Found non-positive distance_km values: {present_dist[present_dist <= 0].tolist()[:5]}"
    )

    assert pd.api.types.is_datetime64_any_dtype(df["order_ts"]), (
        f"order_ts is not datetime dtype: {df['order_ts'].dtype}"
    )
    assert not df["order_ts"].isna().any(), "Unparsed (NaT) order_ts values found."
    in_window = df["order_ts"].between(WINDOW_START, WINDOW_END, inclusive="both")
    assert in_window.all(), (
        f"order_ts out of [2026-01-01 00:00, 2026-04-30 23:59] window: "
        f"{df.loc[~in_window, 'order_ts'].tolist()[:5]}"
    )

    assert pd.api.types.is_numeric_dtype(df["order_value_inr"]), (
        f"order_value_inr is not numeric: {df['order_value_inr'].dtype}"
    )


def flag_outliers(
    train: pd.DataFrame,
    test: pd.DataFrame,
    report_path: str | Path = DEFAULT_REPORT_PATH,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Flag order_value_inr outside [Q1 - 1.5*IQR, Q3 + 1.5*IQR] fit on train only.

    Keeps all rows intact (no removal or capping) and adds `is_value_outlier` (1/0).
    """
    train_out = train.copy()
    test_out = test.copy()

    q1 = float(train_out["order_value_inr"].quantile(0.25))
    q3 = float(train_out["order_value_inr"].quantile(0.75))
    iqr = q3 - q1
    lower_fence = q1 - 1.5 * iqr
    upper_fence = q3 + 1.5 * iqr

    train_out["is_value_outlier"] = (
        (train_out["order_value_inr"] < lower_fence)
        | (train_out["order_value_inr"] > upper_fence)
    ).astype(int)

    test_out["is_value_outlier"] = (
        (test_out["order_value_inr"] < lower_fence)
        | (test_out["order_value_inr"] > upper_fence)
    ).astype(int)

    train_flagged = int(train_out["is_value_outlier"].sum())
    test_flagged = int(test_out["is_value_outlier"].sum())
    print(
        f"Outlier flags (is_value_outlier=1) | "
        f"fences=[{lower_fence:.2f}, {upper_fence:.2f}] | "
        f"train: {train_flagged:,} | test: {test_flagged:,}"
    )

    append_audit_step(
        "Task 4: flag value outliers (keep rows)",
        pd.concat([train_out, test_out], axis=0),
        f"Train-only IQR fences: [{lower_fence:,.2f}, {upper_fence:,.2f}]; "
        f"flagged train={train_flagged:,}, test={test_flagged:,}; "
        "kept rows without removal or capping.",
        report_path=report_path,
    )

    return train_out, test_out


def impute_train_test(
    train: pd.DataFrame,
    test: pd.DataFrame,
    report_path: str | Path = DEFAULT_REPORT_PATH,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Impute numeric medians and weather mode fit on train only; assert 0 missing."""
    train_imp = train.copy()
    test_imp = test.copy()

    numeric_cols = train_imp.select_dtypes(include=[np.number]).columns.tolist()
    if numeric_cols:
        medians = train_imp[numeric_cols].median()
        for col in numeric_cols:
            train_imp[col] = train_imp[col].fillna(medians[col])
            test_imp[col] = test_imp[col].fillna(medians[col])

    weather_mode_label = "N/A"
    if "weather" in train_imp.columns:
        weather_mode_series = train_imp["weather"].mode(dropna=True)
        if not weather_mode_series.empty:
            weather_mode = weather_mode_series.iloc[0]
            weather_mode_label = str(weather_mode)
            train_imp["weather"] = train_imp["weather"].fillna(weather_mode)
            test_imp["weather"] = test_imp["weather"].fillna(weather_mode)

    train_missing = int(train_imp.isna().sum().sum())
    test_missing = int(test_imp.isna().sum().sum())
    assert train_missing == 0, (
        f"Train still has missing values: {train_imp.isna().sum().to_dict()}"
    )
    assert test_missing == 0, (
        f"Test still has missing values: {test_imp.isna().sum().to_dict()}"
    )

    append_audit_step(
        "Task 4: impute from training statistics",
        pd.concat([train_imp, test_imp], axis=0),
        f"Filled using train-only medians for numeric columns and train mode ({weather_mode_label}) "
        f"for weather; remaining missing cells: train={train_missing}, test={test_missing}.",
        report_path=report_path,
    )

    return train_imp, test_imp


def write_validation_results(
    rows: list[tuple[str, str]],
    report_path: str | Path = DEFAULT_REPORT_PATH,
) -> None:
    """Write post-cleaning validation checks into the VALIDATION_RESULTS block."""
    lines = [
        "## Post-cleaning validation checks",
        "",
        "| Check/query | Result |",
        "|---|---|",
    ]
    for check, result in rows:
        safe_check = str(check).replace("|", "&#124;")
        safe_result = str(result).replace("|", "&#124;")
        lines.append(f"| {safe_check} | {safe_result} |")
    update_report_block(
        _RESULTS_START,
        _RESULTS_END,
        "\n".join(lines),
        report_path=report_path,
    )