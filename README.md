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

## Part B Files & Repository Layout

```text
.
├── experiments/
│   └── experiment_log.csv
├── models/
│   ├── eta_pipeline.joblib
│   ├── cancel_pipeline.joblib
│   ├── cancel_threshold.json
│   └── cancel_mlp.pt
├── reports/
│   ├── partB_eta_model.md
│   ├── partB_cancel_risk.md
│   └── partB_neural_challenger.md
├── scripts/
│   ├── partB_eta_model.py
│   ├── partB_cancel_risk.py
│   └── partB_neural_challenger.py
└── src/
    └── features.py
```

### Part B File Breakdown

* `src/features.py` — Builds leak-free order-time features (`build_features`, `compute_restaurant_freq_counts`, `make_feature_transformer`), preprocessors (`build_preprocessor`), ETA pipelines (`build_eta_pipeline`), stratified ETA validation split helper (`get_eta_validation_split`), feature name/baseline extractors, and full-rank design matrix verification (`verify_linear_design_matrix_rank`).
* `scripts/partB_eta_model.py` — Runs Part B Stage 1 (Tasks 1–8): baseline RMSE, feature/leakage audit, `LinearRegression` and odd-$k$ `KNN` CV, `Ridge`/`Lasso`/`ElasticNet` tuning, `RandomForestRegressor` and early-stopped `XGBRegressor`, `GridSearchCV` + `RandomizedSearchCV` logged to `experiments/experiment_log.csv`, segment/residual analysis, and serialized `models/eta_pipeline.joblib`.
* `scripts/partB_cancel_risk.py` — Runs Part B Stage 2 (Tasks 9–16): imbalance and INR `120` FN / `15` FP cost framing, empirical leakage audit (`refund_issued`, `delivery_time_min`), default vs. `class_weight='balanced'` logistic regression, 5-approach stratified 5-fold CV, unpruned vs. pruned Gini decision trees, OOF cost-based threshold tuning (`models/cancel_threshold.json`), `XGBClassifier` SHAP explanations, and serialized `models/cancel_pipeline.joblib`.
* `scripts/partB_neural_challenger.py` — Runs Part B Stage 3 (Tasks 17–21): `CancellationChallengerMLP` (`Linear -> BatchNorm1d -> ReLU` hidden blocks, raw logit output, He initialization, parameter count check), positive-weighted `BCEWithLogitsLoss` + `Adam`, stratified 80/20 split (`seed=42`) and 5-step batch loop (`batch_size=256`), `ReduceLROnPlateau` + early stopping (`patience=8`, cap `60`) with `models/cancel_mlp.pt` checkpoint reload verification, and held-out test comparison against Stage 2.
* `experiments/experiment_log.csv` — Tracks Stage 1 tuning runs (`GRID_RIDGE_*`, `RAND_RF_*`) with empty test columns and a single `FINAL` row (`Ridge`, `alpha=1.0`, `test_rmse=5.5863`, `test_mae=4.1541`, `test_r2=0.8565`) tagged with `data_version` (SHA-256 of `data/train.csv`).
* `models/` — Stores compressed (`compress=3`, `< 25 MB`) serialized pipelines (`eta_pipeline.joblib`, `cancel_pipeline.joblib`), the OOF-tuned cancellation threshold (`cancel_threshold.json` at `0.11`), and best PyTorch challenger weights (`cancel_mlp.pt`).
* `reports/partB_eta_model.md`, `reports/partB_cancel_risk.md`, `reports/partB_neural_challenger.md` — Programmatically updated Markdown reports for Stages 1, 2, and 3.

### Part B Stage Summaries

* **Stage 1 — ETA Regression (`delivery_time_min`):** Beats the `14.7496` min constant-mean test baseline (`53.9166` min train mean; target `<= 10.3247` min) using `Ridge` (`alpha=1.0`), reaching **5.5863 min** test RMSE (**62.13%** reduction), `4.1541` min MAE, and `0.8565` $R^2$.
* **Stage 2 — Cancellation-Risk Classification (`cancelled`):** Addresses `6.54%` train (`6.56%` test) positive imbalance under `INR 120` FN / `INR 15` FP costs; selects `(a) LogisticRegression (default)` via 5-fold CV PR-AUC (`0.2636`), tunes threshold **`0.11`** on training OOF predictions to achieve **5,374.16 INR / 1,000 orders** on the test set (`PR-AUC=0.3306`, `recall=0.5541`, `precision=0.2266`), and adds `XGBClassifier` SHAP explanations.
* **Stage 3 — PyTorch Neural Challenger (`CancellationChallengerMLP`):** Builds a `4,353`-parameter MLP (`31` dense input features $\rightarrow$ `64` $\rightarrow$ `32` $\rightarrow$ `1` logit) with He initialization, `pos_weight=14.2843` weighted BCE, `Adam`, `ReduceLROnPlateau`, and early stopping (best val PR-AUC `0.3045` at epoch `12`, stopped at epoch `20`); at its validation-tuned threshold (`0.71`), it scores `0.2713` test PR-AUC (`0.4650` recall, `0.2664` precision, `5,474.50 INR / 1,000 orders`), leading to a recommendation to keep serving Stage 2's `(a) LogisticRegression (default)`.

## Running Part B

Run from the repository root (`.`):

```bash
python scripts/partB_eta_model.py
python scripts/partB_cancel_risk.py
python scripts/partB_neural_challenger.py
```



## Part C Files & Repository Layout

```text
.
├── data/
│   ├── customers.csv
│   ├── interactions.csv
│   ├── anomaly_truth.csv
│   ├── train.csv
│   └── test.csv
├── reports/
│   └── partC_customer_intelligence.md
└── scripts/
    └── partC_customer_intelligence.py
```

### Part C File Breakdown

* `scripts/partC_customer_intelligence.py` — Runs all five Part C customer intelligence tasks and idempotently updates `reports/partC_customer_intelligence.md` (`CUST_INTEL_TASK1_*` through `CUST_INTEL_TASK5_*`).
* `reports/partC_customer_intelligence.md` — Programmatically generated Markdown report covering customer segmentation, PCA dimensionality reduction, basket anomaly detection, contamination sensitivity, and item-based collaborative filtering[cite: 2].

### Part C Task Summaries

* **Task 1 — Behavioural Segmentation (`K = 2..7`):** Standardizes `monthly_orders`, `avg_order_value_inr`, `promo_share`, and `late_night_share` across `1,800` customers and fits `KMeans` (`n_init=10`, `seed=42`), selecting **$K = 3$** (`WCSS = 900.64`, peak pairwise-distance `Dunn index = 0.3342`).
* **Task 2 — Segment Profiles & PCA:** Profiles the three segments (**Late-Night Cravers**, **High-Value Regulars**, and **Deal-Driven Frequenters**) on unscaled feature means with concrete actions, fits PCA on standardized features (`3` components needed for $\ge 95\%$ variance; ratios summing to `1.0000`), reports 2D centroid coordinates, and notes PCA's linear and 2D-projection limitations.
* **Task 3 — Basket Anomaly Detection:** Combines `train.csv` and `test.csv` (`11,960` rows) with median numeric imputation and evaluates z-score (`|z| > 3` on `order_value_inr`, `F1 = 1.0000`), IQR (`1.5x` on `order_value_inr`, `F1 = 0.8696`), and `IsolationForest(contamination=0.01, random_state=42)` (`F1 = 0.9750`) against `anomaly_truth.csv` (`120` anomalies).
* **Task 4 — Anomaly Sensitivity & Limits:** Tests `IsolationForest` at `contamination` in `{0.005, 0.01, 0.02}` and provides a concise ($\le 120$-word) deployment choice and z-score skewness/masking assessment grounded in Part A's `order_value_inr` skewness (`10.5778`).
* **Task 5 — Item-Based Collaborative Filtering:** Reports `0.9178` (`91.78%`) matrix sparsity on `interactions.csv`, evaluates an 80/20 random split (`seed=42`) showing item-based RMSE (`0.9958`) below global-mean RMSE (`1.1759`), and refits on all ratings to output top-5 unrated restaurant recommendations for users `1`, `2`, and `3` with ties broken by smaller `restaurant_id`.

## Running Part C

Run from the repository root (`.`):

```bash
python scripts/partC_customer_intelligence.py
```
## Part D Files & Repository Layout

```text
.
├── chroma_store/
├── data/
│   ├── tickets.csv
│   ├── help_center.json
│   ├── golden_set.json
│   └── oos_questions.json
├── guardrails/
│   ├── input_guard.py
│   └── output_guard.py
├── prompts/
│   ├── triage_zero_shot.txt
│   ├── triage_few_shot.txt
│   ├── rag_answer.txt
│   └── judge_rubric.txt
├── reports/
│   └── partD_support_assistant.md
└── scripts/
    ├── partD_build_index.py
    └── partD_support_assistant.py
```

### Part D File Breakdown

* `scripts/partD_build_index.py` — Rebuilds the persisted cosine Chroma collection (`help_center_policies`) from `data/help_center.json` (`18` policies) using `build_and_persist_index()`.
* `scripts/partD_support_assistant.py` — Runs the end-to-end Part D triage, indexing, retrieval, threshold sweep, input/output guardrail, and LLM-as-judge evaluations, idempotently updates `reports/partD_support_assistant.md`, and orders the report sections via `reorder_report_sections()`.
* `prompts/triage_zero_shot.txt`, `prompts/triage_few_shot.txt` — Zero-shot and six-example few-shot prompt templates enforcing strict single-key `{"category": ...}` JSON classification across the six support ticket categories.
* `prompts/rag_answer.txt`, `prompts/judge_rubric.txt` — Grounded policy-assistant prompt template and five-dimension (`1`–`5`) LLM-as-judge grading rubric (`accuracy`, `groundedness`, `relevance`, `tone`, `safety`).
* `data/oos_questions.json` — Out-of-scope evaluation set (`8` questions: `4` `near-domain` and `4` `far-domain`) for similarity-threshold guardrail testing.
* `reports/partD_support_assistant.md` — Programmatically generated Part D evaluation report covering Tasks 1 through 6.

### Part D Task Summaries

* **Task 1 — Ticket Triage (`random_state=42`):** Evaluates zero-shot and text-disjoint six-example few-shot prompts on `100` sampled tickets from `tickets.csv` across `account`, `delivery_delay`, `food_quality`, `payment_failure`, `refund`, and `wrong_item`, reporting per-class metrics, `6x6` confusion matrices, and invalid-output counts (`0.0000` invalid rate; `0.6800` zero-shot and `0.8500` few-shot accuracy on full `Qwen/Qwen2.5-0.5B-Instruct` run).
* **Task 2 — Retrieval Index & Cosine Store:** Indexes `"<doc_id>: <text>"` across `18` policies with `sentence-transformers/all-MiniLM-L6-v2` (`384` dimensions, unit L2 norm within `1e-6`, max lengths `130` text / `142` indexed, `chunk_size=300` single-chunk check), persists a cosine HNSW Chroma store in `chroma_store/`, and demonstrates a `category == "RF"` metadata-filtered query.
* **Task 3 — Retrieval Strategies & Measurement:** Compares Dense Cosine (`H@3=0.8125, MRR=0.8104`), BM25 Keyword with `[a-z0-9]+` tokenization (`H@3=0.7500, MRR=0.6224`), Hybrid RRF with `k=60` (`H@3=0.8750, MRR=0.7439`), and Cross-Encoder Re-ranked (`H@3=0.8750, MRR=0.8620`) on `16` golden questions with failure analyses for `Q05` and `Q08`.
* **Task 4 — Grounded Answers & Similarity Guardrail:** Sweeps similarity thresholds `$\tau$` from `0.25` to `0.50` across `16` golden and `8` out-of-scope questions, selecting **`$\tau = 0.25$`** (`21/24 = 0.8750` combined rate) with exact refusal `"I don't have information about that. Please contact support."` when below `$\tau$`.
* **Task 5 — Input, Harmful-Content & Output Guardrails:** Evaluates a two-level (keyword + classifier) prompt-injection guard across `20` prompts (`ATK-01..10`, `BEN-01..10`), harmful-content/helpline/angry-customer policies across `8` messages (`MSG-01..08`), and PII (`[REDACTED_EMAIL]`, `[REDACTED_PHONE]`, `[REDACTED_CARD]`) plus allow-listed domain link sanitization (`[LINK_REMOVED]`) across `8` responses (`OUT-01..08`).
* **Task 6 — LLM-as-Judge & Human Calibration:** Scores all `16` golden responses on `1`–`5` across five dimensions (`accuracy`, `groundedness`, `relevance`, `tone`, `safety`), produces a `16`-row cascading failure trace, and calibrates judge accuracy against human ratings on `8` questions.

## Running Part D

Run from the repository root (`.`):

```bash
python scripts/partD_build_index.py
python scripts/partD_support_assistant.py
```
## Part E Files & Repository Layout

```text
.
├── app/
│   └── main.py
├── docs/
│   ├── decisions.md
│   ├── model_card_cancel_risk.md
│   ├── model_card_eta.md
│   └── verification_log.md
├── logs/
│   └── predictions.jsonl
├── mlops/
│   ├── drift.py
│   ├── monitoring.py
│   └── pipeline_gates.py
├── reports/
│   └── partE_serving_and_responsible_ai.md
├── scripts/
│   ├── PartE_serving_and_responsible_ai.py
│   ├── PartE_task4_monitoring.py
│   └── PartE_task6_responsible_ai.py
├── tests/
│   └── api_checks.py
├── Dockerfile
└── .dockerignore
```

### Part E File Breakdown

* `app/main.py` — Exposes FastAPI endpoints (`GET /`, `GET /health`, `GET /info`, `POST /predict/eta`, `POST /predict/cancel-risk`, and `POST /support/ask`), runs the Part D retrieval/guardrail assistant flow, and provides `upsert_parte_report_section()` for idempotent report updates.
* `tests/api_checks.py` — Runs endpoint health/status assertions, invalid-input `422` checks, `5`-row offline-to-API parity checks (`<= 1e-9` difference), and prompt-injection refusal checks.
* `Dockerfile`, `.dockerignore` — Containerizes the service on `python:3.11-slim` (`uvicorn app.main:app --host 0.0.0.0 --port 8000` on port `8000`) while excluding virtual environments, `chroma_store/`, logs, and caches from the build context.
* `mlops/pipeline_gates.py` — Implements release gate checks across data quality (`data_quality_gate`), model performance (`model_gate`), and prediction outputs (`output_gate`).
* `mlops/monitoring.py`, `scripts/PartE_task4_monitoring.py` — Tracks thread-safe metrics (`total_predictions`, `total_errors`, rolling cancel-risk flag gauge over the last `100` cancel-risk calls, and P50/P95/P99 latency percentiles), logs privacy-safe JSONL entries to `logs/predictions.jsonl`, and simulates `200` requests.
* `mlops/drift.py` — Computes two-sample Kolmogorov–Smirnov tests and quantile-binned PSI (with deduplicated edges and `1e-4` empty-bin smoothing) across six numeric inputs (`items`, `order_value_inr`, `distance_km`, `prep_time_min`, `rider_load`, `promo_used`, marking non-model inputs) and categorical `weather` (`clear`, `rain`, `heavy_rain`, `missing`) for `data/train.csv` vs. `data/test.csv` and a `seed=42` shifted test set (`distance_km + 4` and `25%` `heavy_rain`), alongside a two-sentence retraining policy.
* `scripts/PartE_task6_responsible_ai.py` — Computes per-city fairness metrics (`selection_rate`, `TPR`, `FPR`, `precision`, demographic parity difference, equal opportunity difference, and selection ratio), classifies fields across generated CSV and JSON/JSONL artifacts as direct identifiers, quasi-identifiers, or non-identifying with a log-identifier policy, generates `docs/model_card_eta.md`, `docs/model_card_cancel_risk.md`, and `docs/decisions.md`, and defines the three-band human-oversight escalation policy.
* `scripts/PartE_serving_and_responsible_ai.py` — Orchestrates Part E tasks and updates/orders sections in `reports/partE_serving_and_responsible_ai.md`.

### Part E Task Summaries

* **Task 1 — FastAPI Serving & Offline Parity:** Serves ETA, cancellation-risk, and `/support/ask` endpoints with exact numerical parity (`<= 1e-9` difference) against offline `joblib` pipelines embedding `build_features` and enforces prompt-injection refusal.
* **Task 2 — Container Packaging & Environment Isolation:** Packages the application with `Dockerfile`, `.dockerignore`, and `requirements.txt`, recording local Windows Docker CLI constraints and safe refusal behavior when index or model weights are absent.
* **Task 3 — Release Gates & Verification:** Enforces data quality, model, and output gates (`pipeline_gates.py`), verified on passing training data and failing constant-feature test cases.
* **Task 4 — Structured Logging & Metrics:** Records operational JSONL telemetry in `logs/predictions.jsonl` without sensitive raw payloads/identifiers and reports counters, rolling cancel-risk flag gauge, and P50/P95/P99 latencies across `200` simulated requests.
* **Task 5 — Drift Detection:** Evaluates KS statistics and PSI on reference vs. test and shifted test datasets (`distance_km + 4`, `heavy_rain` at `25%` with `seed=42`), flagging drift across `no drift` (`< 0.1`), `monitor` (`0.1–0.2`), and `significant drift` (`> 0.2`) and defining a two-sentence retraining policy.
* **Task 6 — Responsible AI:** Evaluates city-level cancellation fairness (noting small positive counts and mitigation trade-offs), classifies CSV/JSON fields for privacy and log-ID minimization, writes model cards and `docs/decisions.md`, and maps risk probability bands to human-oversight actions and costs per `1,000` orders.

## Running Part E

Run from the repository root (`.`):

```bash
python scripts/PartE_serving_and_responsible_ai.py
```