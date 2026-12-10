from collections import deque
import json
import os
import threading
import time
from datetime import datetime, timezone
import numpy as np

LOG_PATH = "logs/predictions.jsonl"


class ServiceMonitor:
    def __init__(self, log_path: str = LOG_PATH):
        self.log_path = log_path
        self._lock = threading.Lock()
        self.total_predictions = 0
        self.total_errors = 0
        self.recent_cancel_flags: deque[int] = deque(maxlen=100)
        self.latencies_ms: list[float] = []
        os.makedirs(os.path.dirname(self.log_path), exist_ok=True)

    def record_prediction(
        self,
        endpoint: str,
        model_version: str,
        prediction: float | int | str,
        confidence: float,
        latency_ms: float,
        cancel_flag: int | None = None,
    ) -> None:
        entry = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "model_version": model_version,
            "endpoint": endpoint,
            "prediction": prediction,
            "confidence": round(float(confidence), 6),
            "latency_ms": round(float(latency_ms), 3),
        }
        with self._lock:
            self.total_predictions += 1
            self.latencies_ms.append(float(latency_ms))
            if cancel_flag is not None:
                self.recent_cancel_flags.append(int(cancel_flag))
            with open(self.log_path, "a", encoding="utf-8") as f:
                f.write(json.dumps(entry) + "\n")

    def record_error(self) -> None:
        with self._lock:
            self.total_errors += 1

    def snapshot(self) -> dict:
        with self._lock:
            lats = np.array(self.latencies_ms, dtype=float) if self.latencies_ms else np.array([0.0])
            flag_rate = (
                float(np.mean(self.recent_cancel_flags))
                if len(self.recent_cancel_flags) > 0
                else 0.0
            )
            return {
                "total_predictions": self.total_predictions,
                "total_errors": self.total_errors,
                "cancel_flag_rate_last_100": round(flag_rate, 4),
                "latency_p50_ms": round(float(np.percentile(lats, 50)), 3),
                "latency_p95_ms": round(float(np.percentile(lats, 95)), 3),
                "latency_p99_ms": round(float(np.percentile(lats, 99)), 3),
            }


monitor = ServiceMonitor()