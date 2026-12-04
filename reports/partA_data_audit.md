# Part A: Data Foundation & Statistical Audit

Generated programmatically from the dataset pipeline; counts reflect runtime measurements.

<!-- CLEANING_AUDIT_START -->
## Data cleaning, outlier flagging & imputation log

| Step | Rows after step | Missing cells in distance_km, prep_time_min, rider_load, weather | Details |
|---|---:|---:|---|
| Raw input | 12,400 | 1,245 | Loaded with keep_default_na=False and na_values=['']; text 'NA' in weather stays as string. |
| Cleaning step 1: remove exact duplicates | 12,000 | 1,200 | Dropped 400 exact duplicate rows, keeping the first occurrence. |
| Cleaning step 2: standardize strings | 12,000 | 1,440 | Stripped whitespace, standardized casing, mapped Bangalore to Bengaluru, and converted 240 weather 'NA' strings to missing. |
| Cleaning step 3: correct types | 12,000 | 1,440 | Cast order_value_inr to float and parsed 9,600 year-first plus 2,400 day-first timestamps using explicit formats. |
| Cleaning step 4: remove impossible values | 11,960 | 1,437 | Dropped 25 rows with items == 0 and 15 rows with non-positive distance_km (40 unique rows total); extreme baskets kept. |
| Task 4: stratified 80/20 train/test split | 11,960 | 1,437 | Seed 42; train=9,568, test=2,392; missing entries left intact. |
| Task 4: flag value outliers (keep rows) | 11,960 | 1,437 | Train-only IQR fences: [-589.00, 2,059.00]; flagged train=124, test=30; kept rows without removal or capping. |
| Task 4: impute from training statistics | 11,960 | 0 | Filled using train-only medians for numeric columns and train mode (clear) for weather; remaining missing cells: train=0, test=0. |
<!-- CLEANING_AUDIT_END -->

<!-- VALIDATION_RESULTS_START -->
## Post-cleaning validation checks

| Check/query | Result |
|---|---|
| Raw order rows | 12,400 |
| Cleaned order rows | 11,960 |
| Duplicate rows remaining post-cleaning | 0 |
| Standardized city values | Bengaluru, Delhi, Hyderabad, Mumbai, Pune |
| Parsed timestamp range | 2026-01-01 11:03:00 through 2026-04-30 23:04:00 |
| Timestamp parse errors | 0 |
| order_value_inr dtype | float64 |
| Rows with items == 0 post-cleaning | 0 |
| Rows with negative distance post-cleaning | 0 |
| Missing cells post-cleaning by audited column | {'distance_km': 479, 'prep_time_min': 360, 'rider_load': 359, 'weather': 239} |
| Train / test split counts | 9,568 / 2,392 |
| Value outlier flags (train / test) | 124 / 30 |
| Anomaly-truth IDs preserved post-cleaning | 120 / 120 |
| Preserved anomaly items and INR values intact | yes |
| Orders with items > 6 post-cleaning | 120 |
| Orders with value >= INR 14,000 post-cleaning | 120 |
| Missing cells post-imputation (train + test) | 0 |
<!-- VALIDATION_RESULTS_END -->

<!-- TASK5_START -->
## Restaurant & customer table joins

- Imputed training rows prior to joins: 9,568.
- Restaurant left-join matches: 9,568; unmatched (left_only): 0.
- Customer left-join matches: 9,568; unmatched (left_only): 0.
- Both joins enforce many-to-one validation; dropped customers.city so order city stays the grouping key.

### Delivery time, order volume, and cancellation rate by city and weather

| city | weather | mean_delivery_time_min | order_count | cancellation_rate |
|---|---|---:|---:|---:|
| Bengaluru | clear | 51.68 | 1,332 | 5.93% |
| Bengaluru | heavy_rain | 65.62 | 140 | 16.43% |
| Bengaluru | rain | 57.99 | 420 | 5.24% |
| Delhi | clear | 51.39 | 1,304 | 5.21% |
| Delhi | heavy_rain | 64.71 | 149 | 13.42% |
| Delhi | rain | 57.21 | 409 | 4.65% |
| Hyderabad | clear | 51.42 | 1,249 | 5.68% |
| Hyderabad | heavy_rain | 65.84 | 119 | 11.76% |
| Hyderabad | rain | 56.65 | 365 | 6.30% |
| Mumbai | clear | 51.50 | 1,502 | 7.32% |
| Mumbai | heavy_rain | 64.61 | 186 | 13.44% |
| Mumbai | rain | 58.15 | 431 | 7.42% |
| Pune | clear | 51.62 | 1,372 | 5.10% |
| Pune | heavy_rain | 67.69 | 162 | 16.05% |
| Pune | rain | 57.22 | 428 | 5.61% |

### Share of orders with delivery_time_min above 60 minutes by city

| city | pct_delivery_time_above_60 |
|---|---:|
| Bengaluru | 30.29% |
| Delhi | 30.72% |
| Hyderabad | 29.20% |
| Mumbai | 30.11% |
| Pune | 30.02% |
<!-- TASK5_END -->

<!-- TASK6_START -->
## NumPy vs. pandas verification

- Per-city >60 min share max absolute difference: 3.55271e-15 (checked within 1e-6 tolerance).
- 5x3 mean delivery-time matrix max absolute difference: 1.06581e-13 (checked within 1e-6 tolerance).

### NumPy share of orders over 60 minutes by city

| city | percentage_over_60 |
|---|---:|
| Bengaluru | 30.285412% |
| Delhi | 30.719656% |
| Hyderabad | 29.197923% |
| Mumbai | 30.108542% |
| Pune | 30.020387% |

### NumPy 5x3 mean delivery-time matrix (city by weather)

| city | clear | heavy_rain | rain |
|---|---:|---:|---:|
| Bengaluru | 51.683033 | 65.616429 | 57.987857 |
| Delhi | 51.387730 | 64.714094 | 57.213203 |
| Hyderabad | 51.418014 | 65.838655 | 56.650411 |
| Mumbai | 51.495473 | 64.611290 | 58.149884 |
| Pune | 51.621429 | 67.693827 | 57.215187 |
<!-- TASK6_END -->

<!-- TASK7_START -->
## Exploratory findings

Computed on the 9,568-row imputed training split only via natural log1p. Pearson correlations evaluate numeric predictors after restaurant and customer joins, excluding IDs, targets, refund_issued, and the outlier flag.

### Skewness before and after log1p transform

| Feature | Pre-log1p skew | Post-log1p skew | Train rows |
|---|---:|---:|---:|
| delivery_time_min | 0.717260 | -0.073006 | 9,568 |
| order_value_inr | 10.577801 | 0.674052 | 9,568 |

### Top 3 numeric correlations with delivery_time_min

| Feature | Pearson r |
|---|---:|
| distance_km | 0.782005 |
| prep_time_min | 0.370282 |
| avg_prep_min | 0.331036 |

### Data-quality audit across four dimensions

Evaluated on the 12,000 deduplicated raw order rows prior to cleaning.

| Dimension | Observed issue | Affected rows | Resolution step |
|---|---|---:|---|
| Accuracy | 25 rows with items == 0; 15 with negative distance_km. | 40 | Cleaning step 4 drops these impossible rows; extreme baskets remain. |
| Completeness | Missing entries by field: distance_km=480, prep_time_min=360, rider_load=360, weather text NA=240. | 1,382 | Step 2 maps weather text NA to missing; Task 4 imputes using train-only stats. |
| Consistency | 2,400 day-first timestamps, 1,438 noncanonical city labels, and 1,200 INR-formatted strings. | 4,408 | Step 2 standardizes city; step 3 parses both date formats and casts INR values. |
| Timeliness | 0 timestamps outside 2026-01-01 00:00 to 2026-04-30 23:59; 0 after 2026-12-03. | 0 | None found; no cleaning step needed. |
<!-- TASK7_END -->

<!-- TASK8_START -->
## Statistical hypothesis tests (imputed training split)

Evaluated on data/train_imputed.csv only (n=9568) at significance level α=0.05. Shapiro–Wilk normality checks use seed 42 with 500 rows per weather group.

### 1. Delivery time: clear vs. rain weather

| Weather sample | Shapiro–Wilk W | p-value | Normality result |
|---|---:|---:|---|
| Clear | 0.961879 | 4.31397e-10 | Rejects normality |
| Rain | 0.976336 | 3.0709e-07 | Rejects normality |

Because normality is rejected on at least one weather sample at α=0.05, the two-sided Mann–Whitney U test is chosen over a parametric two-sample test, evaluated across all clear and rain rows in the imputed training set.

| H₀ | H₁ | Test | Statistic | p-value | α | Decision |
|---|---|---|---|---:|---:|---|
| Clear and rain delivery-time distributions are identical. | Clear and rain delivery-time distributions differ. | Mann–Whitney U test (two-sided) | U=5.21652e+06 | 3.26992e-65 | 0.05 | Reject H₀: evidence indicates delivery-time distributions differ between clear and rain weather. |

### 2. Delivery time across all five cities

Following the step 1 normality check, the Kruskal–Wallis test is selected instead of one-way ANOVA because normality was rejected; it evaluates rank distributions across cities rather than means directly.

| H₀ | H₁ | Test | Statistic | p-value | α | Decision |
|---|---|---|---|---:|---:|---|
| Delivery-time distributions are identical across all five cities. | At least one city has a distinct delivery-time distribution. | Kruskal–Wallis test | H=2.99359 | 0.558898 | 0.05 | Fail to reject H₀: results do not justify prioritizing one city over another for delivery-time interventions. |

### 3. Payment mode and order cancellation

Observed counts:

| payment_mode | 0 | 1 |
|---|---:|---:|
| card | 1841 | 96 |
| cod | 1574 | 247 |
| upi | 4653 | 245 |
| wallet | 874 | 38 |

Expected counts under independence:

| payment_mode | 0 | 1 |
|---|---:|---:|
| card | 1810.269 | 126.731 |
| cod | 1701.858 | 119.142 |
| upi | 4577.541 | 320.459 |
| wallet | 852.331 | 59.669 |

| H₀ | H₁ | Test | Statistic | Degrees of freedom | p-value | α | Decision |
|---|---|---|---|---:|---:|---:|---|
| payment_mode and cancelled are independent. | payment_mode and cancelled are associated. | Chi-square test of independence | χ²=182.225 | 3 | 2.91723e-39 | 0.05 | Reject H₀: payment_mode and cancelled show a statistically significant association. |

A statistically significant association here does not prove that payment mode causes cancellation, as unmeasured confounding factors in observational order data may influence both.

### 4. 95% confidence interval for mean delivery time

Computed via x̄ ± 1.96 × s / √n (sample sd with ddof=1): n=9568, x̄=53.9166 minutes, s=14.5575 minutes, 95% CI [53.6249, 54.2083] minutes.

Under repeated sampling from this process, roughly 95% of intervals constructed this way would capture the true population mean delivery time.

For test 1, a Type I error is concluding clear and rain delivery times differ when H₀ is true, whereas a Type II error is failing to detect a genuine difference when H₁ is true.
<!-- TASK8_END -->
