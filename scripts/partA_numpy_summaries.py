import sys
from pathlib import Path
import numpy as np
import pandas as pd

# Anchor project root to <CAPSTONE> directory and expose src/.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from cleaning import DEFAULT_REPORT_PATH, update_report_block

# Point directly to data directory containing CSV files.
DATA_DIR = PROJECT_ROOT / "data"


def main() -> None:
    # Load imputed training dataset and lookup tables for reference comparison.
    train_imputed = pd.read_csv(DATA_DIR / "train_imputed.csv")
    restaurants = pd.read_csv(DATA_DIR / "restaurants.csv")

    # Drop customers.city before merging to avoid duplicate city columns.
    customers = pd.read_csv(DATA_DIR / "customers.csv").drop(columns=["city"], errors="ignore")

    # Reproduce the left joins with distinct merge indicators and verify zero unmatched rows.
    merged = (
        train_imputed.merge(
            restaurants,
            on="restaurant_id",
            how="left",
            suffixes=("", "_rest"),
            indicator="_merge_restaurant",
        )
        .merge(
            customers,
            on="customer_id",
            how="left",
            suffixes=("", "_cust"),
            indicator="_merge_customer",
        )
    )
    assert not (merged["_merge_restaurant"] == "left_only").any(), "Unmatched restaurant_id rows found."
    assert not (merged["_merge_customer"] == "left_only").any(), "Unmatched customer_id rows found."

    # Convert required columns from imputed training DataFrame to NumPy arrays.
    delivery_time = train_imputed["delivery_time_min"].to_numpy(dtype=np.float64)
    city = train_imputed["city"].to_numpy(dtype=str)
    weather = train_imputed["weather"].to_numpy(dtype=str)

    # Sort unique city and weather labels to define canonical axes (5 cities x 3 weather states).
    cities = np.sort(np.unique(city))
    weathers = np.sort(np.unique(weather))

    # Build 2D boolean masks without Python loops over rows.
    city_mask = city[:, None] == cities[None, :]
    weather_mask = weather[:, None] == weathers[None, :]

    # Compute (a): percentage of orders per city with delivery_time_min strictly above 60.
    above_60_mask = (delivery_time > 60.0)[:, None]
    city_counts = np.sum(city_mask, axis=0)
    city_above_60_counts = np.sum(city_mask & above_60_mask, axis=0)
    np_pct_above_60 = (city_above_60_counts / city_counts) * 100.0

    # Compute (b): 5x3 matrix of mean delivery_time_min by city and weather.
    pair_mask = city_mask[:, :, None] & weather_mask[:, None, :]
    pair_counts = np.sum(pair_mask, axis=0)
    pair_sums = np.sum(pair_mask * delivery_time[:, None, None], axis=0)
    np_mean_matrix = pair_sums / pair_counts

    # Build pandas reference values aligned to sorted cities and weather columns.
    pd_pct_above_60 = (
        merged.assign(is_above_60=lambda d: (d["delivery_time_min"] > 60) * 100.0)
        .groupby("city", dropna=False)["is_above_60"]
        .mean()
        .reindex(cities)
        .to_numpy(dtype=np.float64)
    )
    pd_mean_matrix = (
        merged.groupby(["city", "weather"], dropna=False)["delivery_time_min"]
        .mean()
        .unstack("weather")
        .reindex(index=cities, columns=weathers)
        .to_numpy(dtype=np.float64)
    )

    # Compute maximum absolute differences against pandas reference outputs.
    max_diff_pct = float(np.max(np.abs(np_pct_above_60 - pd_pct_above_60)))
    max_diff_matrix = float(np.max(np.abs(np_mean_matrix - pd_mean_matrix)))

    # Assert matrix shape and agreement within 1e-6 for both outputs.
    assert np_mean_matrix.shape == (5, 3), f"Expected (5, 3) matrix, got {np_mean_matrix.shape}"
    assert np.allclose(np_pct_above_60, pd_pct_above_60, atol=1e-6, rtol=1e-6), (
        f"Per-city percentage mismatch: max diff {max_diff_pct:.3e}"
    )
    assert np.allclose(np_mean_matrix, pd_mean_matrix, atol=1e-6, rtol=1e-6), (
        f"5x3 mean matrix mismatch: max diff {max_diff_matrix:.3e}"
    )

    # Format and write Task 6 results directly to reports/partA_data_audit.md.
    pct_rows = "\n".join(
        f"| {c} | {pct:.6f}% |" for c, pct in zip(cities, np_pct_above_60)
    )
    matrix_header = "| city | " + " | ".join(str(w) for w in weathers) + " |"
    matrix_sep = "|---" + "|---:" * len(weathers) + "|"
    matrix_rows = "\n".join(
        f"| {c} | " + " | ".join(f"{val:.6f}" for val in row) + " |"
        for c, row in zip(cities, np_mean_matrix)
    )

    task6_md = "\n".join([
        "## NumPy vs. pandas verification",
        "",
        f"- Per-city >60 min share max absolute difference: {max_diff_pct:g} (checked within 1e-6 tolerance).",
        f"- 5x3 mean delivery-time matrix max absolute difference: {max_diff_matrix:g} (checked within 1e-6 tolerance).",
        "",
        "### NumPy share of orders over 60 minutes by city",
        "",
        "| city | percentage_over_60 |",
        "|---|---:|",
        pct_rows,
        "",
        "### NumPy 5x3 mean delivery-time matrix (city by weather)",
        "",
        matrix_header,
        matrix_sep,
        matrix_rows,
    ])
    update_report_block(
        "<!-- TASK6_START -->",
        "<!-- TASK6_END -->",
        task6_md,
        DEFAULT_REPORT_PATH,
    )
    print(f"Max abs diff (city % > 60): {max_diff_pct:.3e}")
    print(f"Max abs diff (5x3 mean matrix): {max_diff_matrix:.3e}")


if __name__ == "__main__":
    main()