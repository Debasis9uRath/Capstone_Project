# Architectural & Operational Decision Log (`docs/decisions.md`)

## Decision 1 — Embed Feature Engineering Inside Scikit-Learn Pipelines
- **Context:** Offline notebook/training feature transformations can diverge from online inference logic, causing training-serving skew.
- **Decision:** Wrap `build_features` inside the persisted `joblib` pipelines (`eta_pipeline.joblib` and `cancel_pipeline.joblib`) shared across batch evaluation and FastAPI serving.
- **Consequence:** Guarantees exact numerical parity between offline predictions and API responses while requiring consistent module import paths (`src.features`) at runtime.

## Decision 2 — Exclude Leakage-Prone Inputs from Models While Monitoring Drift
- **Context:** Operational or post-order variables (such as `prep_time_min` or `rider_load` per the Part B leakage register) can leak information or reflect downstream execution rather than pre-dispatch state.
- **Decision:** Exclude leaky columns from model training features, but continue tracking them in `mlops/drift.py` as data inputs marked `not a model feature`.
- **Consequence:** Prevents target leakage in models while preserving early visibility into upstream data or operational shifts.

## Decision 3 — Exclude Direct/Persistent User Identifiers from Prediction Logs
- **Context:** Production prediction logs (`logs/predictions.jsonl`) are used for latency, error, and aggregate prediction monitoring.
- **Decision:** Log only operational telemetry (`timestamp`, `model_version`, `endpoint`, `prediction`, `confidence`, `latency_ms`) without raw payloads or customer/order identifiers.
- **Consequence:** Reduces privacy and data-minimization risk at the cost of not being able to join individual log lines back to specific customer accounts.

## Risk Register

| Risk | Likelihood | Impact | Mitigation |
| :--- | :---: | :---: | :--- |
| Input/weather distribution shift (`distance_km` or `heavy_rain` surge) | Medium | High | Automated KS/PSI drift checks in `mlops/drift.py` and two-sentence retraining trigger |
| Small sample / positive count variance in per-city fairness metrics | High | Medium | Report counts alongside rates, aggregate across windows, and validate post-hoc adjustments carefully |
| False-positive cancellation interventions annoying customers | Medium | Medium | Use tiered human-oversight bands and conservative thresholds tuned to sweep costs |
| Missing local index/weights in fresh container runtime | Medium | Medium | Graceful fallback/refusal in `/support/ask` and documented index build step |
