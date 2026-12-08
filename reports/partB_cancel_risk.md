# Part B — Stage 2: Cancellation-Risk Classification Model

Generated programmatically from the Stage 2 cancellation-risk pipeline.

<!-- CANCEL_TASK9_START -->
## 1. Framing & Imbalance Diagnostics

### Business Problem, Positive Class & Asymmetric Costs
- **Positive class (`1`):** Order is cancelled (`cancelled == 1` / `True`); negative class (`0`) is a completed order (`cancelled == 0` / `False`).
- **Prediction timing & leak-free scope:** Predictions are scored at order placement using the Stage 1 leak-free feature set (excluding post-outcome fields such as `delivery_time_min`, `refund_issued`, and realized `prep_time_min`).
- **Asymmetric business costs:** Missing an actual cancellation (**False Negative**) costs **INR 120** (wasted rider dispatch), whereas flagging an order that would have completed (**False Positive**) costs **INR 15** (proactive confirmation call)—an **8:1** cost ratio.

### Class Distribution & No-Skill Baselines

| Split | Total Orders | Positive (`cancelled = 1`) | Negative (`cancelled = 0`) | Positive Rate | Dummy `Never Cancelled` Accuracy | No-Skill PR-AUC |
|---|---:|---:|---:|---:|---:|---:|
| Train (`train_imputed.csv`) | 9,568 | 626 | 8,942 | 6.54% | 93.46% (`0.9346`) | 0.0654 |
| Test (`test_imputed.csv`) | 2,392 | 157 | 2,235 | 6.56% | 93.44% (`0.9344`) | 0.0656 |

### Metric Choice Justification
Because cancellations account for only roughly one in fifteen orders, accuracy and ROC-AUC can look deceptively strong when a model simply predicts the abundant negative class or achieves a low false-positive rate across thousands of completed deliveries while missing actual cancellations. Precision-recall AUC (PR-AUC) is preferred because it ignores true negatives and focuses directly on the trade-off between catching rare cancellations (recall) and keeping proactive confirmation calls targeted (precision).
<!-- CANCEL_TASK9_END -->

<!-- CANCEL_TASK10_START -->
## 2. Leakage Audit with Evidence

### Empirical Leakage Experiment (Reporting Only)
- **Leaky plain `LogisticRegression` (`drop="first"`):** Trained once on `train_imputed.csv` with post-outcome columns `refund_issued` and `delivery_time_min` included alongside the order-time features, achieving an artificially inflated **test ROC-AUC = 0.9979** (standardized log-odds coefficients: `num__refund_issued` = `+3.0971`, `num__delivery_time_min` = `+0.2557`).
- **Why both columns are unavailable at order time:**
  - `refund_issued`: A refund is only processed *after* an order has already failed or been cancelled—it is a direct downstream consequence of `cancelled == 1` and is completely unknown when the order is placed.
  - `delivery_time_min`: Total end-to-end delivery duration is only observed *after* the order completes (or is missing/truncated when cancelled), so it does not exist at order placement when the operations team decides whether to make a confirmation call.
- **Resolution:** Both `refund_issued` and `delivery_time_min` are permanently removed from the feature set for all subsequent Stage 2 tasks.

### Updated Order-Time Leakage Register (`orders.csv` Columns)

| Column in `orders.csv` | Status | Order-Time Availability & Decision Reason |
|---|---|---|
| `order_id` | Excluded | Identifier only; no predictive signal across orders. |
| `customer_id` | Excluded | Entity ID excluded to prevent ID memorization and support clean serving. |
| `order_ts` | Transformed & excluded raw | Known at order placement; converted into `hour`, `is_peak_hour`, `hour_sin`, and `hour_cos`. |
| `city` | Kept | Known at order placement; categorical feature (`drop="first"` for logistic regression, full OHE for trees). |
| `items` | Kept | Basket item count known at order checkout. |
| `order_value_inr` | Kept | Order value known at checkout. |
| `distance_km` | Kept | Delivery distance known at order placement. |
| `prep_time_min` | Excluded | Actual realized kitchen prep time is not reliably known at order placement; restaurant-level `avg_prep_min` from `restaurants.csv` is used instead (same decision as Stage 1). |
| `rider_load` | Kept | Active rider workload is known at order placement/dispatch time and reflects immediate delivery congestion (same decision as Stage 1). |
| `weather` | Kept | Weather condition at order placement (and interacted with `distance_km`). |
| `payment_mode` | Kept | Selected by the customer at order placement (e.g., COD vs. prepaid). |
| `promo_used` | Kept | Known at order placement. |
| `delivery_time_min` | **Excluded (Leaky / Post-outcome)** | **Newly excluded in Stage 2:** End-to-end delivery time is only realized after order completion (and correlates with cancellation state), never available at order time. |
| `refund_issued` | **Excluded (Leaky / Post-outcome)** | **Newly excluded in Stage 2:** Post-cancellation/post-fulfillment financial outcome; directly leaks the `cancelled` target. |
| `cancelled` | Excluded (Target) | Supervised binary classification target (`1` = cancelled, `0` = completed); must never appear in `X`. |
<!-- CANCEL_TASK10_END -->

<!-- CANCEL_TASK11_START -->
## 3. Logistic Regression (Default vs. Inverse Class Weights)

### Model Comparison at Default `0.5` Threshold
- **Inverse class frequency weights ($w_c = N / (K \cdot n_c)$):** `class 0` (completed) weight = **0.5350**, `class 1` (cancelled) weight = **7.6422** (`class_weight='balanced'`).
- **Hand verification from confusion matrix cells:** Computed directly as $\text{Precision} = \frac{TP}{TP + FP}$, $\text{Recall} = \frac{TP}{TP + FN}$, and $F_1 = \frac{2 \cdot \text{Precision} \cdot \text{Recall}}{\text{Precision} + \text{Recall}}$, with `assert np.isclose(...)` confirming exact equality to `sklearn.metrics` outputs.

| Model Variant (`threshold = 0.5`) | Confusion Matrix `[[TN, FP], [FN, TP]]` | Precision | Recall | F1 Score | Hand-Verified vs. CM |
|---|---|---:|---:|---:|---|
| Default (`class_weight=None`) | `[[2228, 7], [144, 13]]` | 0.6500 | 0.0828 | 0.1469 | Verified (`P=0.6500`, `R=0.0828`, `F1=0.1469`) |
| Inverse Class Weights (`class_weight='balanced'`) | `[[1657, 578], [41, 116]]` | 0.1671 | 0.7389 | 0.2726 | Verified (`P=0.1671`, `R=0.7389`, `F1=0.2726`) |

### Five Test Orders: Class Predictions (`ŷ`) vs. Predicted Probabilities (`P(y=1)`)
- A predicted probability `P(y=1)` is a continuous risk score in `[0, 1]`, whereas the discrete class prediction `ŷ` thresholds that score at `0.5` (`1` if `P(y=1) >= 0.5`, else `0`), creating a rounding/thresholding gap `|P(y=1) - ŷ|`.

| Test Row | `order_id` | Actual `cancelled` | Default `P(y=1)` | Default `ŷ` (`>=0.5`) | `|P - ŷ|` (Default) | Weighted `P(y=1)` | Weighted `ŷ` (`>=0.5`) | `|P - ŷ|` (Weighted) |
|---:|---|---:|---:|---:|---:|---:|---:|---:|
| 0 | `100376` | 0 | 0.0191 | 0 | 0.0191 | 0.1880 | 0 | 0.1880 |
| 1 | `105045` | 0 | 0.2019 | 0 | 0.2019 | 0.7730 | 1 | 0.2270 |
| 2 | `105272` | 0 | 0.0118 | 0 | 0.0118 | 0.1416 | 0 | 0.1416 |
| 3 | `104708` | 0 | 0.0077 | 0 | 0.0077 | 0.0994 | 0 | 0.0994 |
| 4 | `101619` | 1 | 0.5453 | 1 | 0.4547 | 0.9430 | 1 | 0.0570 |
<!-- CANCEL_TASK11_END -->

<!-- CANCEL_TASK12_START -->
## 4. Resampling & Imbalance Handling Inside Stratified 5-Fold CV

### Validation Setup & Leak-Free Oversampling Protocol
- **Cross-validation splits:** Shared `StratifiedKFold(n_splits=5, shuffle=True, random_state=42)` across all five approaches on `train_imputed.csv` (`test_imputed.csv` untouched).
- **In-fold resampling:** For approach `(c)`, `SMOTE` is wrapped inside `imblearn.pipeline.Pipeline` after preprocessing so synthetic minority examples are generated **strictly within each training fold**, never touching validation folds or the held-out test set.
- **Tree class-imbalance scaling:** Approach `(d)` uses `RandomForestClassifier(class_weight='balanced')` with full one-hot encoding, and approach `(e)` sets `scale_pos_weight = (y == 0).sum() / (y == 1).sum() = 14.2843`.

### Stratified 5-Fold Cross-Validation Comparison

| Approach | Mean CV Precision | Mean CV Recall | Mean CV F1 | Mean CV PR-AUC | PR-AUC Fold SD | Mean CV ROC-AUC |
|---|---:|---:|---:|---:|---:|---:|
| **(a) LogisticRegression (default)** | 0.5092 | 0.0511 | 0.0925 | **0.2636** | 0.0382 | 0.7800 |
| (b) LogisticRegression (class_weight='balanced') | 0.1531 | 0.6837 | 0.2501 | **0.2532** | 0.0352 | 0.7777 |
| (c) LogisticRegression + SMOTE (in-fold ImbPipeline) | 0.1535 | 0.6838 | 0.2507 | **0.2514** | 0.0348 | 0.7744 |
| (d) RandomForestClassifier (class_weight='balanced') | 0.0000 | 0.0000 | 0.0000 | **0.2331** | 0.0318 | 0.7575 |
| (e) XGBClassifier (scale_pos_weight=14.28) | 0.2031 | 0.4857 | 0.2860 | **0.2282** | 0.0185 | 0.7596 |

### Model Selection by Mean Cross-Validated PR-AUC
**Near-tie observed (< 1 fold SD):** The top two approaches—**(a) LogisticRegression (default)** (mean PR-AUC = **0.2636**, fold SD = **0.0382**) and **(b) LogisticRegression (class_weight='balanced')** (mean PR-AUC = **0.2532**, fold SD = **0.0352**) — differ by only **0.0105**, which is less than one fold standard deviation (`0.0382`). Following the stated selection criterion, **(a) LogisticRegression (default)** is selected as the top approach by highest mean cross-validated PR-AUC.
<!-- CANCEL_TASK12_END -->

<!-- CANCEL_TASK13_START -->
## 5. Interpretable Decision Tree & Pruning

### Root Node Gini Impurity Verification
- **Formula:** $G = 1 - \sum_{k \in \{0, 1\}} p_k^2 = 1 - (0.934574^2 + 0.065426^2)$.
- **Hand-calculated root Gini:** **0.122292** vs. library root Gini (`tree_.impurity[0]`): **0.122292** (difference = `1.11e-16`, verified within `1e-9`).

### Unpruned vs. Pruned Decision Tree PR-AUC

| Decision Tree Variant | Growth / Pruning Control | Tree Depth (Leaves) | Train PR-AUC | Test PR-AUC | Train–Test Gap (`Train - Test`) |
|---|---|---:|---:|---:|---:|
| Unpruned (`criterion='gini'`) | `max_depth=None` | 21 (754) | 1.0000 | 0.0844 | +0.9156 |
| Pruned (`criterion='gini'`) | `max_depth=4`, `min_samples_leaf=20` | 4 (15) | 0.2157 | 0.2228 | -0.0071 |

- **Train–test gap change:** Pruning (`max_depth=4`, `min_samples_leaf=20`) caused the train–test PR-AUC gap to narrowed by **0.9227** (`-0.9227`, from `+0.9156` to `-0.0071`), reducing overfitting on the training set.

### Pruned Decision Tree Rules (Depth $\le$ 4)

```text
|--- num__distance_km <= 1.52
|   |--- cat__payment_mode_cod <= 0.50
|   |   |--- num__order_value_inr <= 0.02
|   |   |   |--- num__rider_load <= 0.36
|   |   |   |   |--- class: 0
|   |   |   |--- num__rider_load >  0.36
|   |   |   |   |--- class: 0
|   |   |--- num__order_value_inr >  0.02
|   |   |   |--- num__rider_load <= 1.07
|   |   |   |   |--- class: 0
|   |   |   |--- num__rider_load >  1.07
|   |   |   |   |--- class: 0
|   |--- cat__payment_mode_cod >  0.50
|   |   |--- num__rider_load <= 1.78
|   |   |   |--- num__order_value_inr <= 0.05
|   |   |   |   |--- class: 0
|   |   |   |--- num__order_value_inr >  0.05
|   |   |   |   |--- class: 0
|   |   |--- num__rider_load >  1.78
|   |   |   |--- num__order_value_inr <= -0.07
|   |   |   |   |--- class: 0
|   |   |   |--- num__order_value_inr >  -0.07
|   |   |   |   |--- class: 1
|--- num__distance_km >  1.52
|   |--- num__rider_load <= 0.36
|   |   |--- cat__payment_mode_cod <= 0.50
|   |   |   |--- num__order_value_inr <= -0.00
|   |   |   |   |--- class: 0
|   |   |   |--- num__order_value_inr >  -0.00
|   |   |   |   |--- class: 0
|   |   |--- cat__payment_mode_cod >  0.50
|   |   |   |--- num__order_value_inr <= -0.16
|   |   |   |   |--- class: 0
|   |   |   |--- num__order_value_inr >  -0.16
|   |   |   |   |--- class: 0
|   |--- num__rider_load >  0.36
|   |   |--- cat__weather_heavy_rain <= 0.50
|   |   |   |--- num__order_value_inr <= -0.27
|   |   |   |   |--- class: 0
|   |   |   |--- num__order_value_inr >  -0.27
|   |   |   |   |--- class: 0
|   |   |--- cat__weather_heavy_rain >  0.50
|   |   |   |--- class: 1
```
<!-- CANCEL_TASK13_END -->

<!-- CANCEL_TASK14_START -->
## 6. Threshold Tuning by Business Cost

### Out-of-Fold Cost Sweep & Saved Threshold
- **Model & OOF probabilities:** Generated 5-fold stratified out-of-fold predicted probabilities on `train_imputed.csv` for **(a) LogisticRegression (default)** (`test_imputed.csv` untouched during tuning).
- **Cost sweep (`0.05` to `0.95`, step `0.01`, 91 thresholds):** Evaluated `Cost per 1,000 orders = ((120 * FN + 15 * FP) / N) * 1000`, selecting threshold **`0.11`** with minimum OOF cost of **5662.63 INR / 1,000 orders** (vs. **7504.70 INR / 1,000 orders** at `0.50`).
- **Artefact saved:** Threshold **`0.11`** written to `models\cancel_threshold.json`.

### Held-Out Test Set Evaluation: Tuned Threshold vs. `0.50`

| Decision Threshold | Expected Cost (INR / 1,000 orders) | Recall | Precision | Confusion Matrix `[[TN, FP], [FN, TP]]` |
|---|---:|---:|---:|---|
| **Tuned (`0.11`)** | **5374.16** | **0.5541** | **0.2266** | `[[1938, 297], [70, 87]]` |
| Default (`0.50`) | 7267.98 | 0.0828 | 0.6500 | `[[2228, 7], [144, 13]]` |
<!-- CANCEL_TASK14_END -->

<!-- CANCEL_TASK15_START -->
## 7. Model Explanation with SHAP (`XGBClassifier`)

### Global Feature Importance (Top 5 by Mean `|SHAP|`)
- **Explainer & margin scale:** Computed tree SHAP values on the leak-free test set in raw log-odds margin space (`output_margin=True`), with model base value = **`+0.2003`** (`scale_pos_weight = 14.2843`).

| Rank | Feature | Mean `|SHAP|` (Log-Odds Margin) |
|---:|---|---:|
| 1 | `num__rider_load` | 0.5108 |
| 2 | `num__distance_km` | 0.5100 |
| 3 | `num__order_value_inr` | 0.4803 |
| 4 | `cat__payment_mode_cod` | 0.4016 |
| 5 | `num__promo_used` | 0.2549 |

### Individual Order Explanations (Highest, Median, and Lowest Risk)

#### Highest predicted risk order (`order_id`: `104817`, test row `1222`, actual `cancelled=1`)
- **Predicted probability & raw margin:** `P(y=1) = 0.9488`, raw margin `predict(..., output_margin=True) = +2.9198`.
- **Base value & additivity check:** Base value = `+0.2003`, sum of all SHAP values = `+2.7195`, `base + sum(SHAP) = +2.9198` (error = `1.68e-07` $\le$ `1e-4`).
- **Top 3 feature contributions:** `num__rider_load` (`+0.9902`); `cat__payment_mode_cod` (`+0.8358`); `num__order_value_inr` (`+0.5772`).
- **Operations summary:** Highest predicted risk order has a 94.9% predicted cancellation chance (raw log-odds margin +2.920), mainly driven by num__rider_load (pushes risk up by 0.990), cat__payment_mode_cod (pushes risk up by 0.836), num__order_value_inr (pushes risk up by 0.577), making it worth a proactive confirmation call before rider dispatch.

#### Median predicted risk order (`order_id`: `102515`, test row `1534`, actual `cancelled=0`)
- **Predicted probability & raw margin:** `P(y=1) = 0.1969`, raw margin `predict(..., output_margin=True) = -1.4056`.
- **Base value & additivity check:** Base value = `+0.2003`, sum of all SHAP values = `-1.6060`, `base + sum(SHAP) = -1.4056` (error = `3.84e-07` $\le$ `1e-4`).
- **Top 3 feature contributions:** `num__distance_km` (`-0.5897`); `num__rider_load` (`-0.4844`); `num__order_value_inr` (`+0.4340`).
- **Operations summary:** Median predicted risk order has a 19.7% predicted cancellation chance (raw log-odds margin -1.406), mainly driven by num__distance_km (pulls risk down by 0.590), num__rider_load (pulls risk down by 0.484), num__order_value_inr (pushes risk up by 0.434), making it moderate risk—monitor dispatch closely without rushing unnecessary calls.

#### Lowest predicted risk order (`order_id`: `104266`, test row `1431`, actual `cancelled=0`)
- **Predicted probability & raw margin:** `P(y=1) = 0.0028`, raw margin `predict(..., output_margin=True) = -5.8712`.
- **Base value & additivity check:** Base value = `+0.2003`, sum of all SHAP values = `-6.0716`, `base + sum(SHAP) = -5.8712` (error = `1.56e-06` $\le$ `1e-4`).
- **Top 3 feature contributions:** `num__rider_load` (`-1.3848`); `num__avg_prep_min` (`-1.2345`); `num__promo_used` (`-0.7856`).
- **Operations summary:** Lowest predicted risk order has a 0.3% predicted cancellation chance (raw log-odds margin -5.871), mainly driven by num__rider_load (pulls risk down by 1.385), num__avg_prep_min (pulls risk down by 1.234), num__promo_used (pulls risk down by 0.786), making it low cancellation risk—safe to dispatch normally without a confirmation call.
<!-- CANCEL_TASK15_END -->

<!-- CANCEL_TASK16_START -->
## 8. Final Cancellation Pipeline Artefact & Integrity

### Serialized Pipeline Summary

| Property | Value |
|---|---|
| Artefact path | `models\cancel_pipeline.joblib` |
| Chosen estimator & operating threshold | `(a) LogisticRegression (default)` (`threshold = 0.11` in `models/cancel_threshold.json`) |
| Serialized pipeline steps | `FunctionTransformer(build_features, kw_args={'freq_counts': ...})` -> `ColumnTransformer` -> `estimator` |
| Compression | `joblib.dump(..., compress=3)` |
| File size | **0.003 MB** (`3,560` bytes; strictly `< 25 MB`) |
| SHA-256 digest | `7bf36572b23c03cfa2a1525df6aef6f679496b4ddf7471f4100f4ed41d848924` |

### Security Warning
> **Security Notice:** `joblib` uses Python's `pickle` protocol under the hood, which can execute arbitrary code during deserialization. **A model file (`.joblib` / `.pkl`) must never be loaded from an untrusted or unverified source**, and its SHA-256 hash should be verified before loading in downstream inference or serving.
<!-- CANCEL_TASK16_END -->
