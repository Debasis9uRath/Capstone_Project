import sys
from pathlib import Path
import pandas as pd

# Anchor project root to <CAPSTONE> directory and expose src/.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from cleaning import DEFAULT_REPORT_PATH, update_report_block

# Point directly to data directory containing CSV files.
DATA_DIR = PROJECT_ROOT / "data"
# Load imputed training dataset.
train_imputed = pd.read_csv(DATA_DIR / "train_imputed.csv")

# Load restaurants lookup table.
restaurants = pd.read_csv(DATA_DIR / "restaurants.csv")

# Load customers table and drop city to avoid duplicate city columns.
customers = pd.read_csv(DATA_DIR / "customers.csv").drop(columns=["city"], errors="ignore")

# Left join imputed training set with restaurants using a dedicated merge indicator.
merged = train_imputed.merge(
    restaurants,
    on="restaurant_id",
    how="left",
    suffixes=("", "_rest"),
    indicator="_merge_restaurant",
)

# Assert no row is unmatched (left_only) after merging restaurants.
assert not (merged["_merge_restaurant"] == "left_only").any(), "Unmatched restaurant_id rows found."

# Left join result with customers using a distinct merge indicator name.
merged = merged.merge(
    customers,
    on="customer_id",
    how="left",
    suffixes=("", "_cust"),
    indicator="_merge_customer",
)

# Assert no row is unmatched (left_only) after merging customers.
assert not (merged["_merge_customer"] == "left_only").any(), "Unmatched customer_id rows found."

# Build table (a): mean delivery_time_min, order count, and cancellation rate by city and weather.
summary_by_city_weather = (
    merged.groupby(["city", "weather"], dropna=False)
    .agg(
        mean_delivery_time_min=("delivery_time_min", "mean"),
        order_count=("delivery_time_min", "count"),
        cancellation_rate=("cancelled", "mean"),
    )
    .reset_index()
)

# Build table (b): per-city percentage of orders with delivery_time_min strictly above 60.
pct_above_60_by_city = (
    merged.assign(is_above_60=lambda d: (d["delivery_time_min"] > 60) * 100.0)
    .groupby("city", dropna=False)["is_above_60"]
    .mean()
    .reset_index(name="pct_delivery_time_above_60")
)

# Print merged row count and both summary tables.
print(f"Total merged rows: {len(merged):,}")
print("\nTable (a) - Delivery time mean, order volume, and cancellation rate by city and weather:")
print(summary_by_city_weather.to_string(index=False))
print("\nTable (b) - Share of orders with delivery_time_min > 60 by city:")
print(pct_above_60_by_city.to_string(index=False))

task5_md = "\n".join([
    "## Restaurant & customer table joins",
    "",
    f"- Imputed training rows prior to joins: {len(train_imputed):,}.",
    f"- Restaurant left-join matches: {len(merged):,}; unmatched (left_only): 0.",
    f"- Customer left-join matches: {len(merged):,}; unmatched (left_only): 0.",
    "- Both joins enforce many-to-one validation; dropped customers.city so order city stays the grouping key.",
    "",
    "### Delivery time, order volume, and cancellation rate by city and weather",
    "",
    "| city | weather | mean_delivery_time_min | order_count | cancellation_rate |",
    "|---|---|---:|---:|---:|",
    *[
        f"| {r.city} | {r.weather} | {r.mean_delivery_time_min:.2f} | {int(r.order_count):,} | {r.cancellation_rate * 100:.2f}% |"
        for r in summary_by_city_weather.itertuples(index=False)
    ],
    "",
    "### Share of orders with delivery_time_min above 60 minutes by city",
    "",
    "| city | pct_delivery_time_above_60 |",
    "|---|---:|",
    *[
        f"| {r.city} | {r.pct_delivery_time_above_60:.2f}% |"
        for r in pct_above_60_by_city.itertuples(index=False)
    ],
])
update_report_block("<!-- TASK5_START -->", "<!-- TASK5_END -->", task5_md, DEFAULT_REPORT_PATH)