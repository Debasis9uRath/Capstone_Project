# Part B — Stage 1: Delivery-Time (ETA) Regression Model

Generated programmatically from the Stage 1 ETA regression pipeline.

<!-- ETA_TASK1_START -->
## 1. Problem Framing & Baseline

### Business Problem to ML Formulation
- **Business brief:** Show customers a delivery-time estimate they can trust.
- **Target variable:** `delivery_time_min` (continuous delivery time in minutes).
- **Problem type:** Supervised continuous regression on the Part A split, excluding post-outcome/leaky columns such as `cancelled` and `refund_issued`.
- **Evaluation metric:** Root Mean Squared Error (**RMSE**, in minutes), penalizing larger ETA errors more heavily than small ones.
- **Protocol rule:** The test split is used only to report final figures after all modeling choices are made—never for feature selection, model choice, tuning, or early stopping.

### Baseline & Success Criterion
- **Baseline model:** Constant predictor outputting the training-set mean of `delivery_time_min` for every order.
- **Success criterion:** Final model must reduce test RMSE by **at least 30%** relative to the training-mean baseline.

| Metric | Value | Role |
|---|---:|---|
| Training rows (`n_train`) | 9,568 | Baseline mean fitted on train only |
| Test rows (`n_test`) | 2,392 | Final reporting split |
| Training mean `delivery_time_min` | 53.9166 min | Constant prediction for all orders |
| Baseline Test RMSE | 14.7496 min | Reporting metric only |
| Target Test RMSE ($\ge 30\%$ reduction) | 10.3247 min | Maximum acceptable test RMSE |
<!-- ETA_TASK1_END -->

<!-- ETA_TASK2_START -->
## 2. Feature Engineering & Leakage Register

### Engineered Features & Pipeline Design
- **Restaurant join & frequency encoding:** `build_features(df, freq_counts)` joins `restaurants.csv` and maps `restaurant_id` via `freq_counts` computed once from the training set (`train["restaurant_id"].value_counts().to_dict()`), assigning `0` to unseen IDs. Because `freq_counts` uses no target (`delivery_time_min` or `cancelled`), computing it once on the full training split is valid, and wrapping `build_features` in `FunctionTransformer(build_features, kw_args={"freq_counts": freq_counts})` ensures those counts travel inside the saved pipeline rather than being recomputed on new inputs.
- **Time & cyclical features:** Extracts `hour` and `is_peak_hour` (`19 <= hour <= 21`) from `order_ts`, plus `hour_sin` and `hour_cos` over a 24-hour cycle.
- **Interaction & binned features:** Adds `distance_x_wet_weather` (`distance_km` interacted with `rain`/`heavy_rain`) and `distance_bin` (`0_2km`, `2_5km`, `5_10km`, `10km_plus`).
- **Preprocessing & rank check:** A `ColumnTransformer` imputes and scales numeric features and one-hot encodes categoricals (`handle_unknown="ignore"`). Linear-family models (`LinearRegression`, `Ridge`, `Lasso`, `ElasticNet`) use `OneHotEncoder(drop="first", handle_unknown="ignore")` to avoid collinearity with the intercept; with an intercept column prepended, matrix rank is **32** vs. `X.shape[1] + 1 = 32` (`is_full_rank=True`). Tree-based models may use full one-hot encoding without `drop="first"`.

### Leakage Register (`orders.csv` Columns)

| Column in `orders.csv` | Status | Reason & Estimation-Time Availability |
|---|---|---|
| `order_id` | Excluded | Identifier only; no predictive signal across orders. |
| `customer_id` | Excluded | Entity ID excluded to prevent ID memorization and support clean serving. |
| `order_ts` | Transformed & excluded raw | Converted into `hour`, `is_peak_hour`, `hour_sin`, and `hour_cos`. |
| `city` | Kept | Known at order placement; categorical feature. |
| `items` | Kept | Basket item count known at order placement. |
| `order_value_inr` | Kept | Order value known at checkout. |
| `distance_km` | Kept | Delivery distance known at order/dispatch time. |
| `prep_time_min` | Excluded | Actual realized kitchen prep time is not reliably known upfront when showing the initial ETA; `avg_prep_min` from `restaurants.csv` is used instead. |
| `rider_load` | Kept | Active rider workload is known at estimation/dispatch time and directly affects pickup/delivery pacing. |
| `weather` | Kept | Weather state at order time (also interacts with `distance_km`). |
| `payment_mode` | Kept | Selected at order placement. |
| `promo_used` | Kept | Known at order placement. |
| `delivery_time_min` | Excluded (Target) | Supervised regression target; must not appear in `X`. |
| `cancelled` | Excluded (Leaky / Post-outcome) | Order outcome not known when showing ETA; also the Stage 2 target. |
| `refund_issued` | Excluded (Leaky / Post-outcome) | Post-fulfillment/cancellation indicator; strongly leaky. |
<!-- ETA_TASK2_END -->

<!-- ETA_TASK3_START -->
## 3. Linear & Distance-Based Models

### Validation Setup & Preprocessing
- **Cross-validation protocol:** 5-fold cross-validation (`KFold(n_splits=5, shuffle=True, random_state=42)`) evaluated strictly on `train_imputed.csv` (`test_imputed.csv` untouched).
- **Linear regression (`drop='first'`):** Uses `OneHotEncoder(drop='first', handle_unknown='ignore')` with baseline categories: `city` -> `'Bengaluru'`, `weather` -> `'clear'`, `payment_mode` -> `'card'`, `cuisine` -> `'Biryani'`, `distance_bin` -> `'0_2km'`. Mean 5-fold CV RMSE = **5.4156 min** (fitted intercept = `51.5633 min`).
- **KNN regression (scaled features):** Evaluates odd $k \in \{3, 5, \dots, 31\}$ after `StandardScaler` numeric normalization and one-hot encoding; optimal **$k = 13$** achieves 5-fold CV RMSE = **7.2376 min**.

### Top 3 Linear Regression Coefficients (by Absolute Value)

| Rank | Feature | Coefficient (min) | $\|\text{Coefficient}\|$ (min) | Interpretation in Minutes |
|---:|---|---:|---:|---|
| 1 | `weather=heavy_rain` | +13.8426 | 13.8426 | One-hot dummy for `weather == 'heavy_rain'` relative to baseline category `'clear'`: holding all other features constant, orders in `heavy_rain` take **13.84 min longer** (`+13.8426` min) than `clear`. |
| 2 | `distance_km` | +11.4669 | 11.4669 | Standardized continuous/binary feature (`StandardScaler` applied): a +1 SD increase in `distance_km` increases predicted ETA by **11.47 min** (`+11.4669` min), holding all other features constant. |
| 3 | `weather=rain` | +5.7720 | 5.7720 | One-hot dummy for `weather == 'rain'` relative to baseline category `'clear'`: holding all other features constant, orders in `rain` take **5.77 min longer** (`+5.7720` min) than `clear`. |

### K-Nearest Neighbors 5-Fold Cross-Validation Results (`k` = 3 to 31, odd)

| `k` (`n_neighbors`) | 5-Fold Mean CV RMSE (min) | Fold Std RMSE (min) | Selection Note |
|---:|---:|---:|---|
| 3 | 7.9517 | 0.2203 |  |
| 5 | 7.5486 | 0.2222 |  |
| 7 | 7.3667 | 0.2040 |  |
| 9 | 7.2869 | 0.2318 |  |
| 11 | 7.2566 | 0.2200 |  |
| 13 | 7.2376 | 0.2209 | **Selected best k** |
| 15 | 7.2446 | 0.2215 |  |
| 17 | 7.2447 | 0.2085 |  |
| 19 | 7.2586 | 0.2233 |  |
| 21 | 7.2868 | 0.2340 |  |
| 23 | 7.3105 | 0.2436 |  |
| 25 | 7.3301 | 0.2419 |  |
| 27 | 7.3472 | 0.2389 |  |
| 29 | 7.3518 | 0.2411 |  |
| 31 | 7.3673 | 0.2397 |  |
<!-- ETA_TASK3_END -->

<!-- ETA_TASK4_START -->
## 4. Regularisation (Ridge, Lasso & ElasticNet)

### Cross-Validation Tuning Summary
- **Grid & validation:** Each regularized linear model was evaluated across **12** logarithmically spaced `alpha` values (`np.logspace(-3, 2, 12)`, from `0.001` to `100`) using the same 5-fold cross-validation split (`KFold(n_splits=5, shuffle=True, random_state=42)`) on `train_imputed.csv`.

| Model | Penalty Grid (`alpha`) | Chosen `alpha` | 5-Fold Mean CV RMSE (min) | Exact Zero Coefs |
|---|---|---:|---:|---:|
| Ridge | 12 log-spaced values (`0.001` to `100`) | `1.52` | **5.4156** | 0 / 31 |
| Lasso | 12 log-spaced values (`0.001` to `100`) | `0.008111` | **5.4126** | **9 / 31** |
| ElasticNet (`l1_ratio=0.5`) | 12 log-spaced values (`0.001` to `100`) | `0.001` | **5.4153** | 0 / 31 |

### Lasso Zeroed Coefficients (9 of 31 features at `alpha = 0.008111`)

- `rating` (zeroed feature: no linear effect once other features are included)
- `hour` (zeroed feature: no linear effect once other features are included)
- `hour_sin` (zeroed feature: no linear effect once other features are included)
- `restaurant_freq` (zeroed feature: no linear effect once other features are included)
- `city=Mumbai` (zeroed dummy: `city == 'Mumbai'` has **no difference** from baseline category `'Bengaluru'`)
- `city=Pune` (zeroed dummy: `city == 'Pune'` has **no difference** from baseline category `'Bengaluru'`)
- `payment_mode=cod` (zeroed dummy: `payment_mode == 'cod'` has **no difference** from baseline category `'card'`)
- `payment_mode=wallet` (zeroed dummy: `payment_mode == 'wallet'` has **no difference** from baseline category `'card'`)
- `cuisine=Pizza` (zeroed dummy: `cuisine == 'Pizza'` has **no difference** from baseline category `'Biryani'`)

### Why Lasso Sets Coefficients to Zero While Ridge Cannot
- **L1 vs. L2 penalty geometry:** Lasso adds an $L_1$ penalty ($\lambda \sum_j |\beta_j|$) whose feasible/constraint region in coefficient space has sharp corners (a diamond/polytope in 2D), whereas Ridge adds an $L_2$ penalty ($\lambda \sum_j \beta_j^2$) whose constraint region is smooth and strictly convex (a circle/hypersphere) with no corners on the coordinate axes.
- **Subgradient / optimality condition at $\beta_j = 0$:** For Lasso, the subdifferential of $|\beta_j|$ at $\beta_j = 0$ is the closed interval $[-1, 1]$, meaning $\beta_j = 0$ remains optimal whenever the unpenalized gradient magnitude is within $\lambda$—producing exact zeros and automatic feature selection (where a zeroed one-hot dummy means that category has no distinct linear offset relative to the dropped baseline category). For Ridge, the $L_2$ derivative $2\lambda \beta_j$ approaches $0$ as $\beta_j \to 0$, so unless the data gradient is identically zero along that direction, coefficients shrink toward zero asymptotically rather than hitting exact zero.
<!-- ETA_TASK4_END -->

<!-- ETA_TASK5_START -->
## 5. Tree Ensembles (Random Forest & XGBoost)

### Shared 80/20 ETA Validation Split & Model Fit
- **Validation split:** Defined once via `train_test_split(train, test_size=0.2, random_state=42)` (`7,654` fit rows / `1,914` ETA validation rows) and reused across tree/tuning evaluations; test set $R^2$ is shown strictly as a reporting figure.
- **XGBoost early stopping:** Trained with early stopping evaluated on the 20% validation split, stopping at **`best_iteration = 129`**. Early stopping is used only for this validation-split fit and is never set on estimators inside `cross_validate`, `GridSearchCV`, or `RandomizedSearchCV`.

| Model | Configuration | 80% Train OOB $R^2$ | 20% ETA Val $R^2$ | Test $R^2$ (Reporting) |
|---|---|---:|---:|---:|
| Random Forest (`RandomForestRegressor`) | `oob_score=True`, `n_estimators=300` | **0.8357** | **0.8322** | 0.8316 |
| XGBoost (`XGBRegressor`) | Early stopping (`rounds=30`) on val; `best_iteration=129` | — | **0.8483** | 0.8476 |

### Random Forest Top 5 Features: Impurity vs. Permutation Importance

| Rank | Feature | Impurity Importance (MDI) |
|---:|---|---:|
| 1 | `distance_km` | 0.6262 |
| 2 | `avg_prep_min` | 0.1266 |
| 3 | `distance_x_wet_weather` | 0.0699 |
| 4 | `rider_load` | 0.0321 |
| 5 | `is_peak_hour` | 0.0222 |

| Rank | Feature | Permutation Importance ($\Delta R^2$) |
|---:|---|---:|
| 1 | `distance_km` | 1.0188 $\pm$ 0.0200 |
| 2 | `avg_prep_min` | 0.1988 $\pm$ 0.0075 |
| 3 | `distance_x_wet_weather` | 0.1289 $\pm$ 0.0053 |
| 4 | `rider_load` | 0.0455 $\pm$ 0.0025 |
| 5 | `is_peak_hour` | 0.0426 $\pm$ 0.0034 |

Impurity-based importance can favor high-cardinality or correlated features measured on training splits, whereas permutation importance measures actual drop in validation $R^2$ when a feature is shuffled and can split credit across correlated predictors.
<!-- ETA_TASK5_END -->

<!-- ETA_TASK6_START -->
## 6. Validation Protocol, Tuning & Experiment Tracking

### Protocol & Experiment Log (`experiments/experiment_log.csv`)
- **Strict test-set isolation:** Model selection and hyperparameter tuning used 5-fold cross-validation (`KFold(n_splits=5, shuffle=True, random_state=42)`) and the shared 80/20 ETA validation split from Task 5. The test set was touched **only once** at the end for the single chosen model.
- **Data version & log schema:** Recorded **29** rows (`8` Ridge grid runs, `20` Random Forest random search runs, plus `FINAL`) in `experiments\experiment_log.csv` with `data_version = 6562cc15e32b27fb...` (full 64-char SHA-256 of `data/train.csv`). `test_rmse`, `test_mae`, and `test_r2` remain empty across all non-final rows.

| Search / Stage | Model Family | Runs Logged | Best 5-Fold CV RMSE (min) | 80/20 Val RMSE (min) |
|---|---|---:|---:|---:|
| Exhaustive `GridSearchCV` | `Ridge` | 8 | 5.4156 $\pm$ 0.1893 | 5.4107 |
| `RandomizedSearchCV` (`n_iter=20`) | `RandomForestRegressor` | 20 | 5.8186 $\pm$ 0.1773 | 5.7664 |
| **Chosen Model (`FINAL`)** | **`Ridge`** (`GRID_RIDGE_04`) | 1 | **5.4156 $\pm$ 0.1893** | **5.4107** |

### Final Held-Out Test Evaluation (`FINAL` Row)
- **30% target evaluation:** **Meets the 30% reduction target** (`5.5863 min` $\le$ `10.3247 min` target ceiling; **62.13%** reduction vs. `14.7496 min` baseline).

| Metric (`FINAL` Row Only) | Value | Notes |
|---|---:|---|
| `run_id` | `FINAL` | Single row with test metrics populated in `experiments/experiment_log.csv` |
| `val_rmse` (pre-refit 80/20 split) | 5.4107 min | Evaluated on 20% ETA validation split from 80% sub-training fit |
| `test_rmse` | **5.5863 min** | Single held-out test evaluation after full-train refit |
| `test_mae` | 4.1541 min | Held-out test Mean Absolute Error |
| `test_r2` | 0.8565 | Held-out test $R^2$ |
<!-- ETA_TASK6_END -->

<!-- ETA_TASK7_START -->
## 7. Residual & Segment Analysis

### Overall Test Residuals & Business Translation
- **Residual summary (`actual - predicted`):** Across `2,392` test orders, residual mean is **+0.0156 min**, residual standard deviation is **5.5875 min**, and test RMSE is **5.5863 min**.
- **Business translation:** On average across test deliveries, a typical estimate is off by **4.15 minutes** (mean absolute error).
- **Presenting estimates to customers:** Rather than displaying a single brittle point number that feels exact when conditions fluctuate, present ETAs as a realistic minute window (or buffer around the point estimate) that reflects uncertainty across trip distances and peak windows.

### RMSE by City

| City | Test Orders | RMSE (min) | Residual Mean (min) | Residual SD (min) |
|---|---:|---:|---:|---:|
| Bengaluru | 518 | 5.2847 | -0.0056 | 5.2898 |
| Delhi | 450 | 5.4897 | +0.2241 | 5.4913 |
| Hyderabad | 426 | 5.4300 | -0.1196 | 5.4350 |
| Mumbai | 525 | 5.4344 | +0.2267 | 5.4348 |
| Pune | 473 | 6.2630 | -0.2722 | 6.2637 |

### RMSE by Distance Band (`<3 km`, `3–7 km`, `>=7 km`, plus Missing Distance)

| Distance Band (`distance_km`) | Test Orders | RMSE (min) | Residual Mean (min) | Residual SD (min) |
|---|---:|---:|---:|---:|
| short (<3 km) | 943 | 4.3499 | +0.1073 | 4.3509 |
| medium (3–7 km) | 1,118 | 6.2421 | -0.1324 | 6.2435 |
| long (>=7 km) | 331 | 6.3249 | +0.2542 | 6.3294 |
| distance missing | 0 | N/A | N/A | N/A |

- **Distance spread pattern:** Residual spread (standard deviation) widens across distance bands from short to long orders, showing greater ETA uncertainty on longer trips.

### Model Limitations
The model is least reliable on the **distance segment: `long (>=7 km)`** segment (RMSE = **6.32 min**), where unmeasured real-time shocks such as kitchen bottlenecks, traffic surges, and dynamic rider assignment shifts are not captured at quote time. In addition, relying on static historical averages and pre-order attributes limits accuracy during sudden weather or demand spikes when actual delivery times diverge from typical patterns.
<!-- ETA_TASK7_END -->

<!-- ETA_TASK8_START -->
## 8. Model Artefact & Integrity

### Serialized Pipeline Summary

| Property | Value |
|---|---|
| Artefact path | `models\eta_pipeline.joblib` |
| Serialized pipeline steps | `FunctionTransformer(build_features, kw_args={'freq_counts': ...})` -> `ColumnTransformer` -> `Ridge` |
| Effective estimator parameters | `{"alpha": 1.0}` |
| Compression | `joblib.dump(..., compress=3)` |
| File size | **0.003 MB** (`3,444` bytes; strictly `< 25 MB`) |
| SHA-256 digest | `1a8a46d6a8c7d6a9600799ba4e41d270bff53936bb8bfb0600b39a4c84d95f96` |

### Security Warning
> **Security Notice:** `joblib` uses Python's `pickle` protocol under the hood, which can execute arbitrary code during deserialization. **A model file (`.joblib` / `.pkl`) must never be loaded from an untrusted or unverified source**, and its SHA-256 hash should be verified before loading in downstream inference or serving.
<!-- ETA_TASK8_END -->
