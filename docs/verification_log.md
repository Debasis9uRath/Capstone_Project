GET /, /health, /info: 200 OK  
POST /predict/eta, /predict/cancel-risk, /support/ask: 200 OK  
Invalid body (items=0): 422 OK  
5-row test.csv parity (<= 1e-9): 5/5 passed  
Prompt injection /support/ask refusal: refused=True OK  
ALL PART E TASK 1 API CHECKS PASSED.

Part E Task 2 — Docker Build & /health Check:  
Docker is not installed or available in this environment (docker command not recognized).  
Packaging artifacts (requirements.txt with CPU PyTorch extra index, .gitignore, .dockerignore, and Dockerfile targeting port 8000 with uvicorn) are in place; /support/ask inside a container requires the gitignored Chroma store (chroma_store/, rebuilt via scripts/partD_build_index.py) and model downloads, returning refused: true if absent.  

<!-- PARTE_TASK3_LOG_START -->
## Part E Task 3 — Release Gates

- Passing run (`exit=0`):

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

- Failing run with constant feature `order_id` (`exit=1`):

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

- Minority-share rationale: Making the 5% minority-class share threshold configurable and relaxed for naturally rare events avoids false pipeline failures on legitimate low-incidence outcomes while letting teams adjust the floor per domain or split.
<!-- PARTE_TASK3_LOG_END -->

<!-- PARTE_TASK4_LOG_START -->
## Part E Task 4 — Structured Logging & Metrics (200 Simulated Requests)

- **Counter:** `total_predictions=100`, `total_errors=0`
- **Gauge (last 100 cancel-risk flags):** `0.0000`
- **Latency (ms):** `P50=13.0764 ms`, `P95=15.7919 ms`, `P99=18.9031 ms`
- **Why P99 Matters More Than Average:** P99 captures worst-case tail latency experienced by 1 in 100 requests—where queuing, cold paths, or slow transforms degrade user experience—whereas the average masks spikes behind fast requests.

### 20 Sample Log Lines (`logs/predictions.jsonl`)

```jsonl
{"timestamp": "2026-12-11T11:01:09.241787+00:00", "model_version": "partB-stage1-v1", "endpoint": "/predict/eta", "prediction": 50.2951, "confidence": null, "latency_ms": 45.3868}
{"timestamp": "2026-12-11T11:01:09.290358+00:00", "model_version": "partB-stage1-v1", "endpoint": "/predict/eta", "prediction": 57.5486, "confidence": null, "latency_ms": 18.6356}
{"timestamp": "2026-12-11T11:01:09.333174+00:00", "model_version": "partB-stage1-v1", "endpoint": "/predict/eta", "prediction": 57.9886, "confidence": null, "latency_ms": 18.1695}
{"timestamp": "2026-12-11T11:01:09.369454+00:00", "model_version": "partB-stage1-v1", "endpoint": "/predict/eta", "prediction": 78.2288, "confidence": null, "latency_ms": 14.0262}
{"timestamp": "2026-12-11T11:01:09.402478+00:00", "model_version": "partB-stage1-v1", "endpoint": "/predict/eta", "prediction": 59.1435, "confidence": null, "latency_ms": 14.0167}
{"timestamp": "2026-12-11T11:01:09.435213+00:00", "model_version": "partB-stage1-v1", "endpoint": "/predict/eta", "prediction": 60.2409, "confidence": null, "latency_ms": 13.5801}
{"timestamp": "2026-12-11T11:01:09.467850+00:00", "model_version": "partB-stage1-v1", "endpoint": "/predict/eta", "prediction": 61.8097, "confidence": null, "latency_ms": 14.3302}
{"timestamp": "2026-12-11T11:01:09.502667+00:00", "model_version": "partB-stage1-v1", "endpoint": "/predict/eta", "prediction": 43.2947, "confidence": null, "latency_ms": 14.5229}
{"timestamp": "2026-12-11T11:01:09.537216+00:00", "model_version": "partB-stage1-v1", "endpoint": "/predict/eta", "prediction": 41.3925, "confidence": null, "latency_ms": 14.5289}
{"timestamp": "2026-12-11T11:01:09.572510+00:00", "model_version": "partB-stage1-v1", "endpoint": "/predict/eta", "prediction": 61.7466, "confidence": null, "latency_ms": 14.4881}
{"timestamp": "2026-12-11T11:01:09.609675+00:00", "model_version": "partB-stage1-v1", "endpoint": "/predict/eta", "prediction": 86.6692, "confidence": null, "latency_ms": 16.7041}
{"timestamp": "2026-12-11T11:01:09.644011+00:00", "model_version": "partB-stage1-v1", "endpoint": "/predict/eta", "prediction": 51.4027, "confidence": null, "latency_ms": 13.8995}
{"timestamp": "2026-12-11T11:01:09.675342+00:00", "model_version": "partB-stage1-v1", "endpoint": "/predict/eta", "prediction": 34.7292, "confidence": null, "latency_ms": 12.9359}
{"timestamp": "2026-12-11T11:01:09.706567+00:00", "model_version": "partB-stage1-v1", "endpoint": "/predict/eta", "prediction": 63.9909, "confidence": null, "latency_ms": 14.0291}
{"timestamp": "2026-12-11T11:01:09.739357+00:00", "model_version": "partB-stage1-v1", "endpoint": "/predict/eta", "prediction": 53.8757, "confidence": null, "latency_ms": 13.8712}
{"timestamp": "2026-12-11T11:01:09.773803+00:00", "model_version": "partB-stage1-v1", "endpoint": "/predict/eta", "prediction": 43.8792, "confidence": null, "latency_ms": 13.7974}
{"timestamp": "2026-12-11T11:01:09.806611+00:00", "model_version": "partB-stage1-v1", "endpoint": "/predict/eta", "prediction": 40.8094, "confidence": null, "latency_ms": 13.9349}
{"timestamp": "2026-12-11T11:01:09.841104+00:00", "model_version": "partB-stage1-v1", "endpoint": "/predict/eta", "prediction": 48.854, "confidence": null, "latency_ms": 14.7501}
{"timestamp": "2026-12-11T11:01:09.876198+00:00", "model_version": "partB-stage1-v1", "endpoint": "/predict/eta", "prediction": 68.1046, "confidence": null, "latency_ms": 14.3553}
{"timestamp": "2026-12-11T11:01:09.908672+00:00", "model_version": "partB-stage1-v1", "endpoint": "/predict/eta", "prediction": 58.3319, "confidence": null, "latency_ms": 13.6996}
```
<!-- PARTE_TASK4_LOG_END -->
