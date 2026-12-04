import sys
from pathlib import Path
import numpy as np
import pandas as pd

# Anchor project root to <CAPSTONE> directory and expose src/.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from cleaning import (
    ALLOWED_CITIES,
    AUDIT_COLS,
    DEFAULT_REPORT_PATH,
    WINDOW_END,
    WINDOW_START,
    update_report_block,
)

DATA_DIR = PROJECT_ROOT / "data"


def compute_data_quality_rows(raw_df: pd.DataFrame) -> list[tuple[str, str, int, str]]:
    """Audit the 12,000 deduplicated raw rows across the four data-quality dimensions."""
    dedup = raw_df.drop_duplicates(keep="first").reset_index(drop=True)

    # 1. Accuracy: impossible item counts (items == 0) and negative distance_km.
    zero_items = dedup["items"].eq(0).fillna(False)
    neg_dist = dedup["distance_km"].lt(0).fillna(False)
    acc_affected = int((zero_items | neg_dist).sum())
    acc_defect = (
        f"{int(zero_items.sum()):,} rows with items == 0; "
        f"{int(neg_dist.sum()):,} with negative distance_km."
    )
    acc_fix = (
        "Cleaning step 4 drops these impossible rows; extreme baskets remain."
    )

    # 2. Completeness: missing cells in distance_km, prep_time_min, rider_load, plus weather text "NA".
    missing_dist = int(dedup["distance_km"].isna().sum())
    missing_prep = int(dedup["prep_time_min"].isna().sum())
    missing_rider = int(dedup["rider_load"].isna().sum())
    weather_text_na = dedup["weather"].astype(str).str.strip().eq("NA")
    comp_mask = (
        dedup["distance_km"].isna()
        | dedup["prep_time_min"].isna()
        | dedup["rider_load"].isna()
        | weather_text_na
    )
    comp_affected = int(comp_mask.sum())
    comp_defect = (
        f"Missing entries by field: distance_km={missing_dist:,}, "
        f"prep_time_min={missing_prep:,}, rider_load={missing_rider:,}, "
        f"weather text NA={int(weather_text_na.sum()):,}."
    )
    comp_fix = (
        "Step 2 maps weather text NA to missing; Task 4 imputes using train-only stats."
    )

    # 3. Consistency: day-first timestamps, non-canonical city strings, and INR-prefixed/comma order values.
    ts_str = dedup["order_ts"].astype(str).str.strip()
    day_first = ts_str.str.fullmatch(r"\d{2}/\d{2}/\d{4} \d{2}:\d{2}", na=False)
    non_canonical_city = ~dedup["city"].astype(str).isin(ALLOWED_CITIES)
    val_str = dedup["order_value_inr"].astype(str).str.strip()
    text_inr_val = val_str.str.contains(r"(?i)\bINR\b|,", regex=True, na=False)
    cons_affected = int((day_first | non_canonical_city | text_inr_val).sum())
    cons_defect = (
        f"{int(day_first.sum()):,} day-first timestamps, "
        f"{int(non_canonical_city.sum()):,} noncanonical city labels, "
        f"and {int(text_inr_val.sum()):,} INR-formatted strings."
    )
    cons_fix = (
        "Step 2 standardizes city; step 3 parses both date formats and casts INR values."
    )

    # 4. Timeliness: timestamps outside [2026-01-01 00:00, 2026-04-30 23:59] or in the future (> 2026-12-03).
    is_year_first = ts_str.str.fullmatch(r"\d{4}-\d{2}-\d{2} \d{2}:\d{2}", na=False)
    parsed_ts = pd.Series(pd.NaT, index=dedup.index, dtype="datetime64[ns]")
    parsed_ts.loc[is_year_first] = pd.to_datetime(
        ts_str.loc[is_year_first], format="%Y-%m-%d %H:%M", errors="raise"
    )
    parsed_ts.loc[day_first] = pd.to_datetime(
        ts_str.loc[day_first], format="%d/%m/%Y %H:%M", errors="raise"
    )
    out_of_window = ~parsed_ts.between(WINDOW_START, WINDOW_END, inclusive="both")
    in_future = parsed_ts > pd.Timestamp("2026-12-03 23:59:59")
    time_affected = int((out_of_window | in_future).sum())
    time_defect = (
        f"{int(out_of_window.sum()):,} timestamps outside "
        f"2026-01-01 00:00 to 2026-04-30 23:59; {int(in_future.sum()):,} after 2026-12-03."
    )
    time_fix = "None found; no cleaning step needed."

    return [
        ("Accuracy", acc_defect, acc_affected, acc_fix),
        ("Completeness", comp_defect, comp_affected, comp_fix),
        ("Consistency", cons_defect, cons_affected, comp_fix if False else cons_fix),
        ("Timeliness", time_defect, time_affected, time_fix),
    ]


def main() -> None:
    # Load imputed training set and lookup tables (matching Task 5 enrichment joins).
    train_imputed = pd.read_csv(DATA_DIR / "train_imputed.csv")
    restaurants = pd.read_csv(DATA_DIR / "restaurants.csv")
    customers = pd.read_csv(DATA_DIR / "customers.csv").drop(columns=["city"], errors="ignore")

    merged = (
        train_imputed.merge(restaurants, on="restaurant_id", how="left", validate="m:1")
        .merge(customers, on="customer_id", how="left", validate="m:1")
    )

    # 1. Skewness before and after natural log1p on imputed training set.
    skew_rows: list[tuple[str, float, float, int]] = []
    for feat in ["delivery_time_min", "order_value_inr"]:
        s = merged[feat].astype(float)
        skew_before = float(s.skew())
        skew_after = float(np.log1p(s).skew())
        skew_rows.append((feat, skew_before, skew_after, len(merged)))

    # 2. Top 3 numeric predictor features most correlated with delivery_time_min.
    # Exclude IDs, targets (delivery_time_min, cancelled), post-outcome refund_issued, and derived flag.
    exclude_cols = {
        "order_id",
        "restaurant_id",
        "customer_id",
        "delivery_time_min",
        "cancelled",
        "refund_issued",
        "is_value_outlier",
    }
    numeric_predictors = [
        col
        for col in merged.select_dtypes(include=[np.number]).columns
        if col not in exclude_cols
    ]
    corrs = (
        merged[numeric_predictors]
        .corrwith(merged["delivery_time_min"], method="pearson")
        .reindex(
            merged[numeric_predictors]
            .corrwith(merged["delivery_time_min"], method="pearson")
            .abs()
            .sort_values(ascending=False)
            .index
        )
    )
    top3_corrs = corrs.head(3)

    # 3. Data-quality dimensions table over deduplicated raw orders.
    raw_df = pd.read_csv(
        DATA_DIR / "orders.csv",
        keep_default_na=False,
        na_values=[""],
    )
    dedup_count = int(len(raw_df.drop_duplicates(keep="first")))
    dq_rows = compute_data_quality_rows(raw_df)

    # Format Markdown tables and update reports/partA_data_audit.md.
    skew_table = "\n".join([
        "| Feature | Pre-log1p skew | Post-log1p skew | Train rows |",
        "|---|---:|---:|---:|",
        *[
            f"| {feat} | {before:.6f} | {after:.6f} | {n:,} |"
            for feat, before, after, n in skew_rows
        ],
    ])

    corr_table = "\n".join([
        "| Feature | Pearson r |",
        "|---|---:|",
        *[
            f"| {feat} | {val:.6f} |"
            for feat, val in top3_corrs.items()
        ],
    ])

    dq_table = "\n".join([
        "| Dimension | Observed issue | Affected rows | Resolution step |",
        "|---|---|---:|---|",
        *[
            f"| {dim} | {defect} | {affected:,} | {fix} |"
            for dim, defect, affected, fix in dq_rows
        ],
    ])

    task7_md = "\n".join([
        "## Exploratory findings",
        "",
        f"Computed on the {len(merged):,}-row imputed training split only via natural log1p. "
        "Pearson correlations evaluate numeric predictors after restaurant and customer joins, "
        "excluding IDs, targets, refund_issued, and the outlier flag.",
        "",
        "### Skewness before and after log1p transform",
        "",
        skew_table,
        "",
        "### Top 3 numeric correlations with delivery_time_min",
        "",
        corr_table,
        "",
        "### Data-quality audit across four dimensions",
        "",
        f"Evaluated on the {dedup_count:,} deduplicated raw order rows prior to cleaning.",
        "",
        dq_table,
    ])

    update_report_block(
        "<!-- TASK7_START -->",
        "<!-- TASK7_END -->",
        task7_md,
        DEFAULT_REPORT_PATH,
    )


if __name__ == "__main__":
    main()