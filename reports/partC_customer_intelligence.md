# Part C — Customer Intelligence: Segmentation, Anomaly Detection & Recommendation

Generated programmatically from the Part C customer intelligence pipeline.

<!-- CUST_INTEL_TASK1_START -->
## 1. Behavioural Customer Segmentation (K-Means & Dunn Index)

### Preprocessing & Clustering Configuration
- **Dataset & features:** Standardized all `1,800` customer rows in `data/customers.csv` across the four behavioural features (`monthly_orders`, `avg_order_value_inr`, `promo_share`, `late_night_share`) using `StandardScaler` (zero mean, unit variance) so order value in INR does not dominate share metrics in `[0, 1]`.
- **K-Means & Dunn index definition:** Fitted `KMeans(n_clusters=K, n_init=10, random_state=42)` for $K \in \{2, 3, 4, 5, 6, 7\}$ and computed the Dunn index directly from its Euclidean definition: $D_K = \frac{\min_{i \ne j} \min_{x \in C_i, y \in C_j} \|x - y\|_2}{\max_{m} \max_{x, y \in C_m} \|x - y\|_2}$.

### WCSS & Dunn Index Across $K = 2 \dots 7$

| $K$ | Within-Cluster Sum of Squares (WCSS) | $\Delta$ WCSS vs. $K-1$ | Min Inter-Cluster Distance | Max Intra-Cluster Diameter | Dunn Index |
|---:|---:|---:|---:|---:|---:|
| 2 | 3587.04 | — | 1.0276 | 5.9042 | 0.1740 |
| **3** | 900.64 | -2686.40 (-74.9%) | 1.0276 | 3.0750 | **0.3342** |
| 4 | 811.79 | -88.85 (-9.9%) | 0.0333 | 3.0750 | 0.0108 |
| 5 | 741.75 | -70.04 (-8.6%) | 0.0333 | 2.4213 | 0.0138 |
| 6 | 702.15 | -39.60 (-5.3%) | 0.0682 | 2.4213 | 0.0282 |
| 7 | 667.21 | -34.94 (-5.0%) | 0.0682 | 2.4213 | 0.0282 |

### Elbow Reading & Selection of $K = 3$
- **Elbow reading:** The WCSS curve bends sharply at **$K = 3$** (WCSS = `900.64`). Stepping from $K=2$ to $K=3$ yields a substantial WCSS drop of `2686.40` (`-74.9%`), whereas increasing further to $K=4$ produces a noticeably flatter WCSS reduction of `88.85` (`-9.9%`).
- **Justification using both WCSS and Dunn index:** Choosing **$K = 3$** captures the primary variance reduction at the WCSS elbow (`900.64`) while preserving clean geometric separation between segments. Simultaneously, **$K = 3$ achieves the highest Dunn index (`0.3342`)** across the entire $K \in [2, 7]$ sweep (min inter-cluster separation `1.0276` divided by max intra-cluster diameter `3.0750`), confirming that the elbow solution also maximizes worst-case cluster separation relative to cluster spread.
<!-- CUST_INTEL_TASK1_END -->

<!-- CUST_INTEL_TASK2_START -->
## 2. Segment Profiles & PCA Dimensionality Reduction

### Segment Profiles & Recommended Actions ($K = 3$)

| Cluster | Business Name | Size ($n$, %) | Mean `monthly_orders` | Mean `avg_order_value_inr` | Mean `promo_share` | Mean `late_night_share` | Recommended Action |
|---:|:---|---:|---:|---:|---:|---:|:---|
| 0 | **Late-Night Cravers** | 338 (18.8%) | 5.08 | INR 647.27 | 0.150 | 0.402 | Pre-position delivery riders near open late-night kitchens after 22:00 and offer combo meal bundles tailored to late-evening ordering windows. |
| 1 | **High-Value Regulars** | 842 (46.8%) | 3.06 | INR 280.62 | 0.101 | 0.054 | Provide priority rider dispatch and restaurant-curated tasting or family add-ons without deep discount subsidies, protecting full-margin basket value. |
| 2 | **Deal-Driven Frequenters** | 620 (34.4%) | 9.01 | INR 421.31 | 0.451 | 0.097 | Cap blanket promo burn by shifting from site-wide discounts to targeted minimum-basket threshold coupons and merchant-funded free-delivery perks. |

### PCA Explained Variance (Standardized Behavioural Features)

| Principal Component | Explained Variance Ratio | Cumulative Explained Variance |
|:---|---:|---:|
| PC1 | 0.5341 (53.41%) | 0.5341 (53.41%) |
| PC2 | 0.4046 (40.46%) | 0.9387 (93.87%) |
| PC3 | 0.0337 (3.37%) | 0.9724 (97.24%) |
| PC4 | 0.0276 (2.76%) | 1.0000 (100.00%) |

- **Components needed to retain at least 95% of variance:** **3** of 4 principal components.

### 2D PCA Coordinates of Cluster Centroids

| Cluster | Business Name | PC1 Coordinate | PC2 Coordinate |
|---:|:---|---:|---:|
| 0 | **Late-Night Cravers** | 1.4340 | 2.2305 |
| 1 | **High-Value Regulars** | -1.5106 | 0.0398 |
| 2 | **Deal-Driven Frequenters** | 1.2697 | -1.2700 |

### Limitation of PCA for These Data
PCA constructs linear orthogonal projections and therefore cannot capture non-linear cluster boundaries or curved manifold shapes that may separate customer personas in the four-dimensional behavioural space. In addition, projecting onto two principal components discards variance from the remaining components, which can slightly compress inter-cluster distances when viewing centroids in 2D.
<!-- CUST_INTEL_TASK2_END -->

<!-- CUST_INTEL_TASK3_START -->
## 3. Basket Anomaly Detection Comparison

### Setup & Ground-Truth Evaluation
- **Combined cleaned orders & imputation:** Combined `train.csv` and `test.csv` (`11,960` total rows) and imputed missing numeric values with the column median across `items`, `order_value_inr`, `distance_km`, `prep_time_min`, and `rider_load`.
- **Ground truth (`anomaly_truth.csv`):** Evaluated against `120` anomaly IDs (`120` matched in the combined orders set).
- **Thresholds:** Z-score flags `|z| > 3` on `order_value_inr`; IQR flags values outside `[INR -583.50, INR 2,052.50]` (`Q1 - 1.5*IQR` to `Q3 + 1.5*IQR`) on `order_value_inr`; Isolation Forest fits `contamination=0.01` (`random_state=42`) across all five numeric features.

### Anomaly Detection Performance Table

| Method | Flagged Count | True Positives (TP) | Precision | Recall | F1 Score |
|:---|---:|---:|---:|---:|---:|
| (a) Z-score rule (|z| > 3 on order_value_inr) | 120 | 120 | 1.0000 | 1.0000 | 1.0000 |
| (b) IQR rule (1.5x IQR on order_value_inr) | 156 | 120 | 0.7692 | 1.0000 | 0.8696 |
| (c) Isolation Forest (contamination=0.01, seed=42) | 120 | 117 | 0.9750 | 0.9750 | 0.9750 |
<!-- CUST_INTEL_TASK3_END -->

<!-- CUST_INTEL_TASK4_START -->
## 4. Anomaly Sensitivity & Operational Limits

### Isolation Forest Contamination Sensitivity (`0.005`, `0.01`, `0.02`)

| Contamination | Method | Flagged Count | True Positives (TP) | Precision | Recall | F1 Score |
|---:|:---|---:|---:|---:|---:|---:|
| 0.005 | Isolation Forest (contamination=0.005, seed=42) | 60 | 60 | 1.0000 | 0.5000 | 0.6667 |
| 0.01 | Isolation Forest (contamination=0.01, seed=42) | 120 | 117 | 0.9750 | 0.9750 | 0.9750 |
| 0.02 | Isolation Forest (contamination=0.02, seed=42) | 240 | 120 | 0.5000 | 1.0000 | 0.6667 |

### Deployment Choice & Z-Score Masking Assessment (99 words; Part A `order_value_inr` skewness = `10.5778` from `reports/partA_data_audit.md`)

Judging from the combined anomaly tables, I would deploy the Z-score rule (|z| > 3, F1 = 1.0000) because it achieves the highest F1 balance between precision (1.0000) and recall (1.0000) without excessive false alerts. A z-score rule fails on strongly right-skewed distributions or when many extreme outliers inflate the sample mean and standard deviation, masking true anomalies. Here, although order_value_inr is strongly right-skewed (skewness = 10.58 in Part A), the injected anomalies are rare enough that they do not mask the standard deviation, allowing |z| > 3 to retain high recall and precision rather than suffering severe masking.
<!-- CUST_INTEL_TASK4_END -->

<!-- CUST_INTEL_TASK5_START -->
## 5. Item-Based Collaborative Filtering

### Matrix Sparsity & 80/20 Evaluation
- **Matrix sparsity:** `0.9178` (`91.78%` sparse; `19,694` observed ratings out of `2,996 x 80 = 239,680` user–restaurant cells).
- **Holdout & prediction rule:** Held out 20% of ratings at random (`seed=42`), mean-centred each user's training ratings, computed item-item cosine similarity over mean-centred restaurant columns (unrated entries as `0`), and predicted using up to 10 positive-similarity restaurants rated by the user (ties broken by smaller `restaurant_id`).

| Predictor | Scope | Held-Out Test RMSE |
|:---|:---|---:|
| (i) Global-mean predictor (training mean = `2.9317`) | 80/20 split (`seed=42`, `15,755` train / `3,939` test) | 1.1759 |
| (ii) Item-based collaborative filtering (top-10 positive cosine neighbours) | 80/20 split (`seed=42`, `15,755` train / `3,939` test) | 0.9958 |

- **Lower RMSE & sparsity explanation:** **Item-based collaborative filtering** achieves the lower test RMSE (`0.9958` vs. `1.1759`). Even though the user–restaurant matrix has a sparsity of **`0.9178` (`91.78%` empty cells across `2,996` users and `80` restaurants)**, mean-centring each user's training ratings removes user-level rating bias and the similarity-weighted top-10 positive neighbours capture restaurant co-rating preferences better than a single constant global average.

### Top-5 Recommendations After Full-Data Refit (Users 1, 2 & 3)

| User ID | Rank | Recommended `restaurant_id` | Predicted Rating (6-Dec) | User Full-Data Mean |
|---:|---:|---:|---:|---:|
| 1 | 1 | 71 | 2.469076 | 2.1429 |
| 1 | 2 | 58 | 2.343936 | 2.1429 |
| 1 | 3 | 56 | 2.288605 | 2.1429 |
| 1 | 4 | 46 | 2.282392 | 2.1429 |
| 1 | 5 | 6 | 2.278685 | 2.1429 |
| 2 | 1 | 42 | 4.781524 | 3.0000 |
| 2 | 2 | 68 | 4.723649 | 3.0000 |
| 2 | 3 | 10 | 4.698831 | 3.0000 |
| 2 | 4 | 8 | 4.680101 | 3.0000 |
| 2 | 5 | 59 | 4.644614 | 3.0000 |
| 3 | 1 | 1 | 4.000000 | 2.6667 |
| 3 | 2 | 11 | 4.000000 | 2.6667 |
| 3 | 3 | 12 | 4.000000 | 2.6667 |
| 3 | 4 | 13 | 4.000000 | 2.6667 |
| 3 | 5 | 14 | 4.000000 | 2.6667 |
<!-- CUST_INTEL_TASK5_END -->
