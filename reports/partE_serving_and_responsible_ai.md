# Part E — Serving, MLOps, Monitoring and Responsible AI

<!-- PARTE_TASK1_START -->

## Task 1 — FastAPI Serving & Offline Parity

- **Application Entrypoint:** `app/main.py` exposes `GET /`, `GET /health`, `GET /info`, `POST /predict/eta`, `POST /predict/cancel-risk`, and `POST /support/ask`.
- **Loaded Pipelines:** `Ridge` (`partB-stage1-v1`) and `(a) LogisticRegression (default)` (`partB-stage2-v1`, threshold = `0.11`), both embedding `build_features` (`FunctionTransformer(build_features, kw_args={'freq_counts': freq_counts})`).
- **Support & Guardrail Flow:** `/support/ask` runs Part D input guard, cosine similarity check (`threshold = 0.25`), retrieval (`reranked`), grounded generation, and Part D output guard & sanitization.

### 5-Row Offline-to-API Parity (within 1e-9)

| Test Row | Offline ETA (min) | API ETA (min) | ETA abs_diff | Offline Cancel Prob | API Cancel Prob | Prob abs_diff |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 50.295078205 | 50.295078205 | 0.00e+00 | 0.019082840 | 0.019082840 | 0.00e+00 |
| 2 | 58.987970837 | 58.987970837 | 0.00e+00 | 0.201904610 | 0.201904610 | 0.00e+00 |
| 3 | 57.548586574 | 57.548586574 | 0.00e+00 | 0.011830162 | 0.011830162 | 0.00e+00 |
| 4 | 37.061814380 | 37.061814380 | 0.00e+00 | 0.007684264 | 0.007684264 | 0.00e+00 |
| 5 | 57.988583288 | 57.988583288 | 0.00e+00 | 0.545290334 | 0.545290334 | 0.00e+00 |

### Verification Suite Output (`tests/api_checks.py`)

```text
GET /, /health, /info: 200 OK
POST /predict/eta, /predict/cancel-risk, /support/ask: 200 OK
Invalid body (items=0): 422 OK
5-row test.csv parity (<= 1e-9): 5/5 passed
Prompt injection /support/ask refusal: refused=True OK
ALL PART E TASK 1 API CHECKS PASSED.
```

<!-- PARTE_TASK1_END -->

<!-- PARTE_TASK2_START -->

## Task 2 — Container Packaging & Environment Isolation

- **Dependency Manifest (`requirements.txt`):** Pinned package versions with `--extra-index-url https://download.pytorch.org/whl/cpu` at the top so Linux image builds install CPU-only PyTorch rather than multi-gigabyte CUDA wheels.
- **Repository & Build Context Hygiene (`.gitignore`, `.dockerignore`):** Excludes `__pycache__/`, virtual environments (`.venv/`, `env/`), the local Chroma persistence directory (`chroma_store/`), and prediction/runtime logs (`logs/`, `*.log`, `predictions*.csv`, `predictions*.jsonl`).
- **Container Image (`Dockerfile`):** Uses `python:3.11-slim`, sets `WORKDIR /app`, copies and installs `requirements.txt` before `COPY . .` to preserve Docker layer caching, exposes port `8000`, and starts `uvicorn app.main:app --host 0.0.0.0 --port 8000`.
- **Container Runtime & Verification Status:** Docker CLI is unavailable in this local Windows environment (recorded in `docs/verification_log.md`). Inside a fresh container without the gitignored `chroma_store/` (rebuilt via `scripts/partD_build_index.py`) or cached Hugging Face weights, `/support/ask` safely returns the refusal response with `"refused": true`.

<!-- PARTE_TASK2_END -->

<!-- PARTE_TASK3_START -->

## Task 3 — Release Gates & Verification

- **Data Quality Gate (`data_quality_gate`):** Enforces strictly binary `cancelled` labels, configurable minority-class share floor (default `5%`), no constant feature columns, exact expected feature count (when specified), and zero missing values after imputation.
- **Model Gate (`model_gate`):** Requires ETA test RMSE at least `30%` below baseline, cancel-risk PR-AUC at least `2x` the positive class rate, and zero `NaN` values in predicted cancel-risk probabilities.
- **Output Gate (`output_gate`):** Verifies all ETA predictions are positive and finite, and cancel-risk labels are restricted to `{0, 1}`.
- **Minority-Class Threshold Rationale:** Making the 5% minority-class share threshold configurable and relaxed for naturally rare events avoids false pipeline failures on legitimate low-incidence outcomes while letting teams adjust the floor per domain or split.

### Passing Run (`exit=0`)

```text
[PASS] data_quality_gate
[PASS] model_gate
[PASS] output_gate
OVERALL GATE STATUS: PASS
E:\pythonProject\.venv\CAPSTONE\lib\site-packages\sklearn\preprocessing\_encoders.py:246: UserWarning: Found unknown categories in columns [4] during transform. These unknown categories will be encoded as all zeros
  warnings.warn(
E:\pythonProject\.venv\CAPSTONE\lib\site-packages\sklearn\preprocessing\_encoders.py:246: UserWarning: Found unknown categories in columns [4] during transform. These unknown categories will be encoded as all zeros
  warnings.warn(
E:\pythonProject\.venv\CAPSTONE\lib\site-packages\sklearn\preprocessing\_encoders.py:246: UserWarning: Found unknown categories in columns [4] during transform. These unknown categories will be encoded as all zeros
  warnings.warn(
```

### Deliberately Failing Run — Constant Feature `order_id` (`exit=1`)

```text
[FAIL] data_quality_gate
  - Reason: Constant feature column(s) detected: ['order_id'].
[PASS] model_gate
[PASS] output_gate
OVERALL GATE STATUS: FAIL
E:\pythonProject\.venv\CAPSTONE\lib\site-packages\sklearn\preprocessing\_encoders.py:246: UserWarning: Found unknown categories in columns [4] during transform. These unknown categories will be encoded as all zeros
  warnings.warn(
E:\pythonProject\.venv\CAPSTONE\lib\site-packages\sklearn\preprocessing\_encoders.py:246: UserWarning: Found unknown categories in columns [4] during transform. These unknown categories will be encoded as all zeros
  warnings.warn(
E:\pythonProject\.venv\CAPSTONE\lib\site-packages\sklearn\preprocessing\_encoders.py:246: UserWarning: Found unknown categories in columns [4] during transform. These unknown categories will be encoded as all zeros
  warnings.warn(
```

<!-- PARTE_TASK3_END -->

<!-- PARTE_TASK4_START -->

## Task 4 — Structured Logging & Metrics

- **Structured JSONL Logging (`logs/predictions.jsonl`):** Records one JSON line per prediction request containing `timestamp`, `model_version`, `endpoint`, `prediction`, `confidence`, and `latency_ms`—never raw request payloads, personal data, or keys/secrets.
- **Metrics (`mlops/monitoring.py`):** Tracks `total_predictions=100` and `total_errors=0`, rolling cancel-risk flag gauge over the last 100 cancel-risk calls (`0.0000`), and latency percentiles (`P50=13.8683 ms`, `P95=20.3456 ms`, `P99=23.0533 ms`).
- **Tail Latency Note:** P99 captures worst-case tail latency experienced by 1 in 100 requests—where queuing, cold paths, or slow transforms degrade user experience—whereas the average masks spikes behind fast requests.

<!-- PARTE_TASK4_END -->

<!-- PARTE_DRIFT_START -->

## Task 5 — Responsible AI & Production Operations: Drift Detection

- **Reference (`data/train.csv`):** `9,568` rows (`weather=missing`: `193` rows).
- **Test (`data/test.csv`):** `2,392` rows (`weather=missing`: `46` rows; `weather=heavy_rain`: `184` rows).
- **Shifted Test (`seed=42`):** `distance_km + 4.0`, and `414` non-`heavy_rain` rows (including missing weather) relabelled to `heavy_rain` to reach `598/2392` rows (`25.00%`).

### (a) Reference (`data/train.csv`) vs. Test (`data/test.csv`)

| Input | Model Role | Bins Used | KS Stat | KS p-value | PSI | Drift Flag |
| :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| `items` | model feature | 6 | 0.0080 | 0.9996 | 0.0007 | **no drift** |
| `order_value_inr` | model feature | 10 | 0.0133 | 0.8861 | 0.0017 | **no drift** |
| `distance_km` | model feature | 10 | 0.0142 | 0.8471 | 0.0031 | **no drift** |
| `prep_time_min` | not a model feature | 10 | 0.0144 | 0.8324 | 0.0030 | **no drift** |
| `rider_load` | not a model feature | 5 | 0.0048 | 1 | 0.0009 | **no drift** |
| `promo_used` | model feature | 1 | 0.0080 | 0.9996 | 0.0000 | **no drift** |
| `weather` | model feature (categorical) | 4 | N/A (categorical) | N/A | 0.0007 | **no drift** |

### (b) Reference (`data/train.csv`) vs. Shifted Test (`distance_km + 4`, `heavy_rain = 25%`)

| Input | Model Role | Bins Used | KS Stat | KS p-value | PSI | Drift Flag |
| :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| `items` | model feature | 6 | 0.0080 | 0.9996 | 0.0007 | **no drift** |
| `order_value_inr` | model feature | 10 | 0.0133 | 0.8861 | 0.0017 | **no drift** |
| `distance_km` | model feature | 10 | 0.6178 | 0 | 4.8945 | **significant drift** |
| `prep_time_min` | not a model feature | 10 | 0.0144 | 0.8324 | 0.0030 | **no drift** |
| `rider_load` | not a model feature | 5 | 0.0048 | 1 | 0.0009 | **no drift** |
| `promo_used` | model feature | 1 | 0.0080 | 0.9996 | 0.0000 | **no drift** |
| `weather` | model feature (categorical) | 4 | N/A (categorical) | N/A | 0.2326 | **significant drift** |

### Retraining Policy

We trigger scheduled model retraining and shadow validation whenever any production model feature exhibits significant drift (PSI > 0.2) for two consecutive evaluation windows or whenever multiple features enter the monitor band (0.1 <= PSI <= 0.2) alongside a measurable drop in live proxy metrics or label quality. Drift on non-model leakage-excluded inputs (such as prep_time_min or rider_load) triggers an upstream data-pipeline and operational root-cause investigation first, escalating to model retraining only if downstream model features or error rates also degrade.

<!-- PARTE_DRIFT_END -->

<!-- PARTE_TASK6_START -->

## Task 6 — Responsible AI (Fairness, Privacy, Documentation & Human Oversight)

### (i) Fairness Evaluation

| City | Orders | Positives | Pred Positives | Selection Rate | TPR | FPR | Precision |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `Bengaluru` | 518 | 33 | 84 | 0.1622 | 0.4848 | 0.1402 | 0.1905 |
| `Delhi` | 450 | 25 | 60 | 0.1333 | 0.4800 | 0.1129 | 0.2000 |
| `Hyderabad` | 426 | 29 | 65 | 0.1526 | 0.6897 | 0.1134 | 0.3077 |
| `Mumbai` | 525 | 29 | 107 | 0.2038 | 0.6207 | 0.1794 | 0.1682 |
| `Pune` | 473 | 41 | 70 | 0.1480 | 0.5122 | 0.1134 | 0.3000 |

- **Demographic Parity Difference (DPD):** `0.0705`
- **Equal Opportunity Difference (EOD):** `0.2097`
- **Selection Ratio (min / max selection rate):** `0.6541` — **FLAGGED (< 0.80)**
- **Interpretation, Small-Sample Caveat & Mitigation Trade-off:** At threshold `0.11` on `data/test.csv`, Demographic Parity Difference is `0.0705`, Equal Opportunity Difference is `0.2097`, and Selection Ratio is `0.6541` (FLAGGED (< 0.80)). Because positive cancellation counts per city on the test split are small, individual city TPR, FPR, and precision values have high sampling variance and should not be over-interpreted from a single split alone. **Proposed Mitigation & Trade-Off:** Apply post-hoc city-level probability threshold calibration (or class-balanced sample weights during retraining) to bring city selection rates closer together; the trade-off is potential slight degradation in overall PR-AUC or higher cost per prevented cancellation if thresholds are lowered in higher-volume cities.

### (ii) Privacy Classification & Logging Policy

- **Pseudonymisation:** Pseudonymisation replaces or transforms personal or identifying attributes with a reversible or keyed token/pseudonym so the record cannot be tied to an individual without additional secret mapping information, while still permitting join or correlation across records.
- **Anonymisation:** Anonymisation irreversibly alters, aggregates, or strips identifying information so that individuals cannot be re-identified by any reasonable means, even when combined with auxiliary datasets.
- **Prediction Log Identifier Decision:** **Decision — Do not store user/customer or raw order identifiers in prediction logs (and avoid persistent pseudonymised IDs in routine telemetry):** `logs/predictions.jsonl` only needs operational fields (`timestamp`, `model_version`, `endpoint`, `prediction`, `confidence`, `latency_ms`). Omitting customer/order IDs eliminates linkage and re-identification risk at ingestion without degrading latency or drift monitoring; if short-lived incident correlation is ever required during debugging, use an ephemeral, non-reversible request trace ID rotated frequently rather than a permanent user/order pseudonym.

| Artifact | Field / Key | Classification | Rationale |
| :--- | :--- | :--- | :--- |
| `CSV: data\anomaly_truth.csv` | `order_id` | **Quasi-Identifier** | Can narrow down an order, merchant, location, or time window when combined with external context. |
| `CSV: data\customers.csv` | `customer_id` | **Direct Identifier** | Directly identifies or contacts an individual or account. |
| `CSV: data\customers.csv` | `city` | **Quasi-Identifier** | Can narrow down an order, merchant, location, or time window when combined with external context. |
| `CSV: data\customers.csv` | `monthly_orders` | **Non-Identifying** | Aggregate/model telemetry, prediction, confidence, latency, or non-identifying label/metric. |
| `CSV: data\customers.csv` | `avg_order_value_inr` | **Quasi-Identifier** | Can narrow down an order, merchant, location, or time window when combined with external context. |
| `CSV: data\customers.csv` | `promo_share` | **Non-Identifying** | Aggregate/model telemetry, prediction, confidence, latency, or non-identifying label/metric. |
| `CSV: data\customers.csv` | `late_night_share` | **Non-Identifying** | Aggregate/model telemetry, prediction, confidence, latency, or non-identifying label/metric. |
| `CSV: data\interactions.csv` | `user_id` | **Direct Identifier** | Directly identifies or contacts an individual or account. |
| `CSV: data\interactions.csv` | `restaurant_id` | **Quasi-Identifier** | Can narrow down an order, merchant, location, or time window when combined with external context. |
| `CSV: data\interactions.csv` | `rating` | **Non-Identifying** | Aggregate/model telemetry, prediction, confidence, latency, or non-identifying label/metric. |
| `CSV: data\orders.csv` | `order_id` | **Quasi-Identifier** | Can narrow down an order, merchant, location, or time window when combined with external context. |
| `CSV: data\orders.csv` | `customer_id` | **Direct Identifier** | Directly identifies or contacts an individual or account. |
| `CSV: data\orders.csv` | `restaurant_id` | **Quasi-Identifier** | Can narrow down an order, merchant, location, or time window when combined with external context. |
| `CSV: data\orders.csv` | `order_ts` | **Quasi-Identifier** | Can narrow down an order, merchant, location, or time window when combined with external context. |
| `CSV: data\orders.csv` | `city` | **Quasi-Identifier** | Can narrow down an order, merchant, location, or time window when combined with external context. |
| `CSV: data\orders.csv` | `items` | **Quasi-Identifier** | Can narrow down an order, merchant, location, or time window when combined with external context. |
| `CSV: data\orders.csv` | `order_value_inr` | **Quasi-Identifier** | Can narrow down an order, merchant, location, or time window when combined with external context. |
| `CSV: data\orders.csv` | `distance_km` | **Quasi-Identifier** | Can narrow down an order, merchant, location, or time window when combined with external context. |
| `CSV: data\orders.csv` | `prep_time_min` | **Quasi-Identifier** | Can narrow down an order, merchant, location, or time window when combined with external context. |
| `CSV: data\orders.csv` | `rider_load` | **Quasi-Identifier** | Can narrow down an order, merchant, location, or time window when combined with external context. |
| `CSV: data\orders.csv` | `weather` | **Quasi-Identifier** | Can narrow down an order, merchant, location, or time window when combined with external context. |
| `CSV: data\orders.csv` | `payment_mode` | **Quasi-Identifier** | Can narrow down an order, merchant, location, or time window when combined with external context. |
| `CSV: data\orders.csv` | `promo_used` | **Quasi-Identifier** | Can narrow down an order, merchant, location, or time window when combined with external context. |
| `CSV: data\orders.csv` | `delivery_time_min` | **Non-Identifying** | Aggregate/model telemetry, prediction, confidence, latency, or non-identifying label/metric. |
| `CSV: data\orders.csv` | `cancelled` | **Non-Identifying** | Aggregate/model telemetry, prediction, confidence, latency, or non-identifying label/metric. |
| `CSV: data\orders.csv` | `refund_issued` | **Non-Identifying** | Aggregate/model telemetry, prediction, confidence, latency, or non-identifying label/metric. |
| `CSV: data\restaurants.csv` | `restaurant_id` | **Quasi-Identifier** | Can narrow down an order, merchant, location, or time window when combined with external context. |
| `CSV: data\restaurants.csv` | `cuisine` | **Non-Identifying** | Aggregate/model telemetry, prediction, confidence, latency, or non-identifying label/metric. |
| `CSV: data\restaurants.csv` | `rating` | **Non-Identifying** | Aggregate/model telemetry, prediction, confidence, latency, or non-identifying label/metric. |
| `CSV: data\restaurants.csv` | `avg_prep_min` | **Non-Identifying** | Aggregate/model telemetry, prediction, confidence, latency, or non-identifying label/metric. |
| `CSV: data\restaurants.csv` | `price_tier` | **Non-Identifying** | Aggregate/model telemetry, prediction, confidence, latency, or non-identifying label/metric. |
| `CSV: data\test.csv` | `order_id` | **Quasi-Identifier** | Can narrow down an order, merchant, location, or time window when combined with external context. |
| `CSV: data\test.csv` | `customer_id` | **Direct Identifier** | Directly identifies or contacts an individual or account. |
| `CSV: data\test.csv` | `restaurant_id` | **Quasi-Identifier** | Can narrow down an order, merchant, location, or time window when combined with external context. |
| `CSV: data\test.csv` | `order_ts` | **Quasi-Identifier** | Can narrow down an order, merchant, location, or time window when combined with external context. |
| `CSV: data\test.csv` | `city` | **Quasi-Identifier** | Can narrow down an order, merchant, location, or time window when combined with external context. |
| `CSV: data\test.csv` | `items` | **Quasi-Identifier** | Can narrow down an order, merchant, location, or time window when combined with external context. |
| `CSV: data\test.csv` | `order_value_inr` | **Quasi-Identifier** | Can narrow down an order, merchant, location, or time window when combined with external context. |
| `CSV: data\test.csv` | `distance_km` | **Quasi-Identifier** | Can narrow down an order, merchant, location, or time window when combined with external context. |
| `CSV: data\test.csv` | `prep_time_min` | **Quasi-Identifier** | Can narrow down an order, merchant, location, or time window when combined with external context. |
| `CSV: data\test.csv` | `rider_load` | **Quasi-Identifier** | Can narrow down an order, merchant, location, or time window when combined with external context. |
| `CSV: data\test.csv` | `weather` | **Quasi-Identifier** | Can narrow down an order, merchant, location, or time window when combined with external context. |
| `CSV: data\test.csv` | `payment_mode` | **Quasi-Identifier** | Can narrow down an order, merchant, location, or time window when combined with external context. |
| `CSV: data\test.csv` | `promo_used` | **Quasi-Identifier** | Can narrow down an order, merchant, location, or time window when combined with external context. |
| `CSV: data\test.csv` | `delivery_time_min` | **Non-Identifying** | Aggregate/model telemetry, prediction, confidence, latency, or non-identifying label/metric. |
| `CSV: data\test.csv` | `cancelled` | **Non-Identifying** | Aggregate/model telemetry, prediction, confidence, latency, or non-identifying label/metric. |
| `CSV: data\test.csv` | `refund_issued` | **Non-Identifying** | Aggregate/model telemetry, prediction, confidence, latency, or non-identifying label/metric. |
| `CSV: data\test.csv` | `is_value_outlier` | **Non-Identifying** | Aggregate/model telemetry, prediction, confidence, latency, or non-identifying label/metric. |
| `JSON/JSONL: logs\predictions.jsonl` | `timestamp` | **Quasi-Identifier** | Can narrow down an order, merchant, location, or time window when combined with external context. |
| `JSON/JSONL: logs\predictions.jsonl` | `model_version` | **Non-Identifying** | Aggregate/model telemetry, prediction, confidence, latency, or non-identifying label/metric. |
| `JSON/JSONL: logs\predictions.jsonl` | `endpoint` | **Non-Identifying** | Aggregate/model telemetry, prediction, confidence, latency, or non-identifying label/metric. |
| `JSON/JSONL: logs\predictions.jsonl` | `prediction` | **Non-Identifying** | Aggregate/model telemetry, prediction, confidence, latency, or non-identifying label/metric. |
| `JSON/JSONL: logs\predictions.jsonl` | `confidence` | **Non-Identifying** | Aggregate/model telemetry, prediction, confidence, latency, or non-identifying label/metric. |
| `JSON/JSONL: logs\predictions.jsonl` | `latency_ms` | **Non-Identifying** | Aggregate/model telemetry, prediction, confidence, latency, or non-identifying label/metric. |
| `JSON/JSONL: data\golden_set.json` | `question` | **Non-Identifying** | Aggregate/model telemetry, prediction, confidence, latency, or non-identifying label/metric. |
| `JSON/JSONL: data\golden_set.json` | `expected_doc_id` | **Non-Identifying** | Aggregate/model telemetry, prediction, confidence, latency, or non-identifying label/metric. |

### (iii) Model Cards & Decision Log

- Generated documentation artifacts: `docs\model_card_eta.md`, `docs\model_card_cancel_risk.md`, `docs\decisions.md`.

### (iv) Human Oversight & Escalation Policy

| Risk Band | Cancel Probability | Action | Expected / 1,000 Orders | Cost Implication |
| :--- | :--- | :--- | ---: | :--- |
| Low Risk | `p < 0.11` | **No action** | 838.6 | Est. INR 0.00 per 1,000 orders (838.6 orders @ INR 0.00). INR 0 cost on routine orders; relies on baseline flow. |
| Medium Risk | `0.11 <= p < 0.35` | **Proactive confirmation message** | 140.5 | Est. INR 140.50 per 1,000 orders (140.5 orders @ INR 1.00). Low-cost automated/in-app prompt (~INR 1/order) to confirm intent early. |
| High Risk | `p >= 0.35` | **Human support call** | 20.9 | Est. INR 167.20 per 1,000 orders (20.9 orders @ INR 8.00). Higher-cost agent outreach (~INR 8/order) focused on highest-risk orders to prevent late cancellations. |

<!-- PARTE_TASK6_END -->
