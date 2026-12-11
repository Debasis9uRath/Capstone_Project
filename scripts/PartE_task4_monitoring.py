from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from fastapi.testclient import TestClient

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
for _p in (PROJECT_ROOT, SRC_DIR, PROJECT_ROOT / "app", PROJECT_ROOT / "scripts"):
    if _p.exists() and str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import src.features as src_features  # noqa: E402
from src.features import build_features  # noqa: E402

sys.modules["features"] = src_features
if sys.modules.get("__main__") is not None:
    setattr(sys.modules["__main__"], "build_features", build_features)
setattr(src_features, "build_features", build_features)

from app.main import app, upsert_parte_report_section  # noqa: E402
from mlops.monitoring import DEFAULT_PREDICTIONS_LOG, MONITOR  # noqa: E402

TEST_CSV_PATH = PROJECT_ROOT / "data" / "test.csv"
TRAIN_CSV_PATH = PROJECT_ROOT / "data" / "train.csv"
REPORT_PATH = PROJECT_ROOT / "reports" / "partE_serving_and_responsible_ai.md"
VERIFICATION_LOG_PATH = PROJECT_ROOT / "docs" / "verification_log.md"

P99_WHY_SENTENCE = (
    "P99 captures worst-case tail latency experienced by 1 in 100 requests—where queuing, cold paths, "
    "or slow transforms degrade user experience—whereas the average masks spikes behind fast requests."
)

REQUIRED_COLS = [
    "restaurant_id",
    "order_ts",
    "city",
    "items",
    "order_value_inr",
    "distance_km",
    "rider_load",
    "weather",
    "payment_mode",
    "promo_used",
]


def _row_to_payload(row: pd.Series) -> dict[str, Any]:
    raw_rest = row["restaurant_id"]
    rest_val: int | str = int(raw_rest) if str(raw_rest).strip().isdigit() else str(raw_rest).strip()
    raw_val = row["order_value_inr"]
    val_num = (
        float(raw_val)
        if isinstance(raw_val, (int, float))
        else float(str(raw_val).replace("INR", "").replace(",", "").strip())
    )
    return {
        "restaurant_id": rest_val,
        "order_ts": str(row["order_ts"]).strip(),
        "city": str(row["city"]).strip(),
        "items": int(row["items"]),
        "order_value_inr": val_num,
        "distance_km": float(row["distance_km"]),
        "rider_load": float(row["rider_load"]),
        "weather": str(row["weather"]).strip(),
        "payment_mode": str(row["payment_mode"]).strip(),
        "promo_used": int(row["promo_used"]),
    }


def _upsert_marker(content: str, block: str, marker_prefix: str) -> str:
    start_m = f"<!-- {marker_prefix}_START -->"
    end_m = f"<!-- {marker_prefix}_END -->"
    clean = block.strip()
    if start_m in content and end_m in content:
        s = content.index(start_m)
        e = content.index(end_m) + len(end_m)
        return content[:s] + clean + content[e:]
    sep = "" if content.endswith("\n\n") else ("\n" if content.endswith("\n") else "\n\n")
    return (content + sep + clean + "\n") if content else (clean + "\n")


def run_simulation(num_requests: int = 200) -> dict[str, Any]:
    src_csv = TEST_CSV_PATH if TEST_CSV_PATH.exists() else TRAIN_CSV_PATH
    df = pd.read_csv(src_csv).dropna(subset=REQUIRED_COLS).copy()
    df = df[df["weather"].astype(str).str.strip().isin({"clear", "rain", "heavy_rain"})]
    df = df[pd.to_numeric(df["items"], errors="coerce") >= 1].reset_index(drop=True)
    assert len(df) > 0, "No valid rows available to simulate prediction requests."

    MONITOR.reset()
    if DEFAULT_PREDICTIONS_LOG.exists():
        DEFAULT_PREDICTIONS_LOG.unlink()

    payloads = [_row_to_payload(df.iloc[i % len(df)]) for i in range(num_requests)]

    with TestClient(app) as client:
        for i, payload in enumerate(payloads):
            endpoint = "/predict/eta" if i % 2 == 0 else "/predict/cancel-risk"
            resp = client.post(endpoint, json=payload)
            assert resp.status_code == 200, f"Request {i} to {endpoint} failed: {resp.status_code} {resp.text}"

    snap = MONITOR.snapshot()
    log_lines = (
        DEFAULT_PREDICTIONS_LOG.read_text(encoding="utf-8").strip().splitlines()
        if DEFAULT_PREDICTIONS_LOG.exists()
        else []
    )

    latencies_ms = [float(json.loads(line)["latency_ms"]) for line in log_lines]
    arr = np.asarray(latencies_ms, dtype=float)
    p50 = float(np.percentile(arr, 50)) if len(arr) else 0.0
    p95 = float(np.percentile(arr, 95)) if len(arr) else 0.0
    p99 = float(np.percentile(arr, 99)) if len(arr) else 0.0

    return {
        "simulated_requests": num_requests,
        "total_predictions": snap["total_predictions"],
        "total_errors": snap["total_errors"],
        "cancel_flag_gauge_last_100": snap["cancel_flag_gauge_last_100"],
        "p50_ms": round(p50, 4),
        "p95_ms": round(p95, 4),
        "p99_ms": round(p99, 4),
        "why_p99_over_avg": P99_WHY_SENTENCE,
        "sample_20_lines": log_lines[:20],
    }


def main() -> None:
    res = run_simulation(num_requests=200)

    log_section = "\n".join(
        [
            "<!-- PARTE_TASK4_LOG_START -->",
            "## Part E Task 4 — Structured Logging & Metrics (200 Simulated Requests)",
            "",
            f"- **Counter:** `total_predictions={res['total_predictions']}`, `total_errors={res['total_errors']}`",
            f"- **Gauge (last 100 cancel-risk flags):** `{res['cancel_flag_gauge_last_100']:.4f}`",
            f"- **Latency (ms):** `P50={res['p50_ms']} ms`, `P95={res['p95_ms']} ms`, `P99={res['p99_ms']} ms`",
            f"- **Why P99 Matters More Than Average:** {res['why_p99_over_avg']}",
            "",
            "### 20 Sample Log Lines (`logs/predictions.jsonl`)",
            "",
            "```jsonl",
            *res["sample_20_lines"],
            "```",
            "<!-- PARTE_TASK4_LOG_END -->",
        ]
    )

    VERIFICATION_LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    existing_log = VERIFICATION_LOG_PATH.read_text(encoding="utf-8") if VERIFICATION_LOG_PATH.exists() else ""
    VERIFICATION_LOG_PATH.write_text(
        _upsert_marker(existing_log, log_section, "PARTE_TASK4_LOG"),
        encoding="utf-8",
    )

    report_section = "\n".join(
        [
            "## Task 4 — Structured Logging & Metrics",
            "",
            "- **Structured JSONL Logging (`logs/predictions.jsonl`):** Records one JSON line per prediction request containing `timestamp`, `model_version`, `endpoint`, `prediction`, `confidence`, and `latency_ms`—never raw request payloads, personal data, or keys/secrets.",
            f"- **Metrics (`mlops/monitoring.py`):** Tracks `total_predictions={res['total_predictions']}` and `total_errors={res['total_errors']}`, rolling cancel-risk flag gauge over the last 100 cancel-risk calls (`{res['cancel_flag_gauge_last_100']:.4f}`), and latency percentiles (`P50={res['p50_ms']} ms`, `P95={res['p95_ms']} ms`, `P99={res['p99_ms']} ms`).",
            f"- **Tail Latency Note:** {res['why_p99_over_avg']}",
        ]
    )
    upsert_parte_report_section("PARTE_TASK4", report_section, report_path=REPORT_PATH)

    print(f"P50={res['p50_ms']} ms | P95={res['p95_ms']} ms | P99={res['p99_ms']} ms")
    print(f"Updated {VERIFICATION_LOG_PATH} and {REPORT_PATH}")


if __name__ == "__main__":
    main()