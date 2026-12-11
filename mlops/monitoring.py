from __future__ import annotations

import json
import threading
from collections import deque
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_PREDICTIONS_LOG = PROJECT_ROOT / "logs" / "predictions.jsonl"


class PredictionMonitor:
    """Thread-safe metrics tracker and privacy-safe JSONL prediction logger."""

    def __init__(
        self,
        log_path: Path = DEFAULT_PREDICTIONS_LOG,
        gauge_window: int = 100,
        max_latency_samples: int = 5000,
    ) -> None:
        self.log_path = Path(log_path)
        self.gauge_window = max(1, int(gauge_window))
        self.max_latency_samples = max(10, int(max_latency_samples))

        self._lock = threading.Lock()
        self.total_predictions: int = 0
        self.total_errors: int = 0
        self._recent_cancel_flags: deque[int] = deque(maxlen=self.gauge_window)
        self._latencies_ms: deque[float] = deque(maxlen=self.max_latency_samples)

    def reset(self) -> None:
        with self._lock:
            self.total_predictions = 0
            self.total_errors = 0
            self._recent_cancel_flags.clear()
            self._latencies_ms.clear()

    def _cancel_flag_gauge_unlocked(self) -> float:
        if not self._recent_cancel_flags:
            return 0.0
        return float(sum(self._recent_cancel_flags) / len(self._recent_cancel_flags))

    def _latency_percentiles_unlocked(self) -> dict[str, float]:
        if not self._latencies_ms:
            return {"count": 0.0, "p50_ms": 0.0, "p95_ms": 0.0, "p99_ms": 0.0, "mean_ms": 0.0}
        arr = np.asarray(self._latencies_ms, dtype=float)
        return {
            "count": float(len(arr)),
            "p50_ms": float(np.percentile(arr, 50)),
            "p95_ms": float(np.percentile(arr, 95)),
            "p99_ms": float(np.percentile(arr, 99)),
            "mean_ms": float(np.mean(arr)),
        }

    @property
    def cancel_flag_gauge(self) -> float:
        """Share of the last N (default 100) cancel-risk predictions that were flagged."""
        with self._lock:
            return self._cancel_flag_gauge_unlocked()

    def latency_percentiles(self) -> dict[str, float]:
        with self._lock:
            return self._latency_percentiles_unlocked()

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            lat = self._latency_percentiles_unlocked()
            gauge = self._cancel_flag_gauge_unlocked()
            return {
                "total_predictions": self.total_predictions,
                "total_errors": self.total_errors,
                "cancel_flag_gauge_last_100": round(gauge, 6),
                "cancel_window_size": len(self._recent_cancel_flags),
                "latency_ms": {k: round(v, 4) for k, v in lat.items()},
            }

    def record_prediction(
        self,
        *,
        endpoint: str,
        model_version: str,
        prediction: Any,
        confidence: float | None,
        latency_ms: float,
        is_error: bool = False,
        is_cancel_flag: bool | None = None,
        timestamp: str | None = None,
    ) -> dict[str, Any]:
        ts = timestamp or datetime.now(timezone.utc).isoformat()
        safe_latency = round(max(0.0, float(latency_ms)), 4)
        safe_conf = None if confidence is None else round(float(confidence), 6)

        record: dict[str, Any] = {
            "timestamp": ts,
            "model_version": str(model_version),
            "endpoint": str(endpoint),
            "prediction": prediction,
            "confidence": safe_conf,
            "latency_ms": safe_latency,
        }

        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        line = json.dumps(record, ensure_ascii=True, allow_nan=False)

        with self._lock:
            self.total_predictions += 1
            if is_error:
                self.total_errors += 1
            self._latencies_ms.append(safe_latency)
            if is_cancel_flag is not None:
                self._recent_cancel_flags.append(1 if bool(is_cancel_flag) else 0)
            with open(self.log_path, "a", encoding="utf-8", newline="\n") as f:
                f.write(line + "\n")

        return record

MONITOR = PredictionMonitor()
