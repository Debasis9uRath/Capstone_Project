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
