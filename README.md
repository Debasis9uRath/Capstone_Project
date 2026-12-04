# Capstone Project — Zomato Order Intelligence Platform: Delivery-Time, Cancellation-Risk and Support-Assistant System

High-volume food-delivery operations rely on sub-second decisions across every order—estimating delivery arrival times, spotting orders at risk of cancellation, surfacing relevant restaurants, and resolving customer support issues quickly. Rather than scattering work across disconnected notebooks, the Order Intelligence team builds a unified, reproducible, production-oriented codebase across a 20-day sprint (1 December 2026 to 20 December 2026).

This repository brings that end-to-end system together in sequential stages (Parts A through E), where downstream stages build directly on upstream outputs: a cleaned and audited order foundation; ETA regression and cost-aware cancellation-risk classification (alongside a neural-network challenger); customer segmentation, basket anomaly detection, and restaurant recommendations; a retrieval- and guardrail-backed support triage and policy assistant; and a containerized API service complete with release gates, drift and fairness checks, privacy safeguards, and verification logs.

This project is a fictional educational exercise built entirely on synthetic data generated locally; no real Zomato datasets, internal policies, or production systems are used.

## Data Dictionary

### `orders.csv` *(raw, deliberately dirty)*

| Column | Meaning |
| :--- | :--- |
| `order_id` | Unique order identifier. |
| `customer_id` | Customer key that joins to `customers.csv`. |
| `restaurant_id` | Restaurant key that joins to `restaurants.csv`. |
| `order_ts` | Order timestamp stored in either `YYYY-MM-DD HH:MM` or `DD/MM/YYYY HH:MM` format. |
| `city` | City with inconsistent capitalization, whitespace, and the `Bangalore` spelling variant. |
| `items` | Number of items in the basket; deliberately includes impossible zero values and injected anomaly baskets. |
| `order_value_inr` | Basket value in Indian rupees; some values are text such as `INR 1,240`. |
| `distance_km` | Restaurant-to-customer distance in kilometres; includes missing and negative values. |
| `prep_time_min` | Kitchen preparation time in minutes; includes missing values. |
| `rider_load` | Number of orders already assigned to the rider; includes missing values. |
| `weather` | `clear`, `rain`, `heavy_rain`, or the text value `NA` for missing weather. |
| `payment_mode` | Payment type: `UPI`, `card`, `cash on delivery`, or `wallet`. |
| `promo_used` | Whether a promotion was used (`0` or `1`). |
| `delivery_time_min` | Delivery duration in minutes; Part B Stage 1 regression target. |
| `cancelled` | Cancellation label (`0` or `1`); Part B Stage 2 classification target. |
| `refund_issued` | Post-outcome refund indicator; leaky and must not be used as a prediction feature. |

### Source & Derived Data Files

| File | Description |
| :--- | :--- |
| `orders.csv` | Deliberately dirty raw order rows with delivery-time and cancellation targets. |
| `restaurants.csv` | Restaurant lookup table with cuisine, rating, average preparation time, and price tier. |
| `customers.csv` | Customer lookup table with city and monthly-order, order-value, promotion, and late-night features. |
| `anomaly_truth.csv` | Order IDs of injected abnormal baskets (`25` to `39` items, `INR 14,000` to `40,000`) for Part C anomaly evaluation; do not use during training or feature engineering. |
| `interactions.csv` | Separate user–restaurant rating panel for the Part C recommender; user IDs are not customer IDs. |
| `tickets.csv` | Support tickets with text and one of six issue categories. |
| `help_center.json`, `golden_set.json` | Policy documents paired with evaluation questions and expected document IDs for Part D. |
| `train.csv`, `test.csv` | Cleaned, reproducible 80/20 stratified train/test split (`seed=42`) created in Part A with missing values retained prior to imputation. |
| `train_imputed.csv`, `test_imputed.csv` | Imputed train and test splits created in Part A using train-only medians (numeric columns) and train-only mode (weather). |
| `generate_data.py` | Supplied synthetic data generator that creates the raw source files. |

## Part A Files & Repository Layout

Everything lives inside your project folder (uploaded as repository root `.`):

```text
.
├── data/
│   ├── generate_data.py
│   ├── orders.csv
│   ├── restaurants.csv
│   ├── customers.csv
│   ├── interactions.csv
│   ├── tickets.csv
│   ├── help_center.json
│   ├── golden_set.json
│   ├── anomaly_truth.csv
│   ├── train.csv
│   ├── test.csv
│   ├── train_imputed.csv
│   └── test_imputed.csv
├── reports/
│   └── partA_data_audit.md
├── scripts/
│   ├── partA_clean_and_audit.py
│   ├── partA_merge_summaries.py
│   ├── partA_numpy_summaries.py
│   ├── partA_eda_and_quality.py
│   └── partA_hypothesis_tests.py
├── src/
│   ├── cleaning.py
│   └── split.py
└── README.md
```

### Part A File Breakdown

* `data/generate_data.py` — Generates the synthetic raw source datasets from the repository root (`.`).
* `src/cleaning.py` — Implements order cleaning steps, post-cleaning invariant assertions, train-only IQR outlier flagging, train-only median/mode imputation, and idempotent marker-based Markdown block updates (`update_report_block`).
* `src/split.py` — Handles the reproducible stratified train/test split (`seed=42`).
* `scripts/partA_clean_and_audit.py` — Runs order cleaning, performs the 80/20 split, applies train-only imputation, checks `anomaly_truth.csv` retention, and populates the cleaning log and post-cleaning validation checks in `reports/partA_data_audit.md`.
* `scripts/partA_merge_summaries.py` — Performs many-to-one left joins with `restaurants.csv` and `customers.csv` and updates city/weather and `>60` minute order-share summaries.
* `scripts/partA_numpy_summaries.py` — Computes vectorized NumPy summaries (`>60` minute share by city and the `5x3` city-by-weather mean delivery-time matrix), verifies alignment with `pandas` within `1e-6`, and updates the NumPy verification block.
* `scripts/partA_eda_and_quality.py` — Computes natural `log1p` skewness shifts, top three numeric Pearson correlations with `delivery_time_min`, and four-dimension data-quality metrics on deduplicated raw orders.
* `scripts/partA_hypothesis_tests.py` — Runs Shapiro–Wilk normality checks (`seed=42`, `500` rows per weather group) at `alpha = 0.05`, selects Mann–Whitney U and Kruskal–Wallis tests accordingly, runs a chi-square independence test for `payment_mode` vs. `cancelled`, and computes the 95% confidence interval for mean delivery time.
* `reports/partA_data_audit.md` — Programmatically generated Part A audit report (`Generated programmatically from the dataset pipeline; counts reflect runtime measurements.`).

## Running Part A

Remove or clear any existing `reports/partA_data_audit.md` first so the top-level header is written cleanly, then run from `.`:

```bash
python data/generate_data.py
python scripts/partA_clean_and_audit.py
python scripts/partA_merge_summaries.py
python scripts/partA_numpy_summaries.py
python scripts/partA_eda_and_quality.py
python scripts/partA_hypothesis_tests.py
```