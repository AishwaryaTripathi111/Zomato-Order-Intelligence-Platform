# Verification Log

## 1. FastAPI Integration & Latency Checks (`PYTHONPATH=. python tests/api_checks.py`)
```text
API checks passed! Monitoring snapshot: {'total_predictions': 212, 'total_errors': 1, 'cancel_flag_rate_last_100': 0.26, 'latency_p50_ms': 3.298, 'latency_p95_ms': 4.299, 'latency_p99_ms': 11.648}
```

## 2. Release Gates — Passing Run (`PYTHONPATH=. python mlops/pipeline_gates.py`)
```text
Exit code: 0
Release gates passed=True: {'data_gate': {'passed': True, 'reasons': []}, 'model_gate': {'passed': True, 'reasons': []}, 'output_gate': {'passed': True, 'reasons': []}}
```

## 3. Release Gates — Deliberate Failure Run (`PYTHONPATH=. python mlops/pipeline_gates.py --fail-demo`)
```text
Exit code: 1
Release gates passed=False: {'data_gate': {'passed': False, 'reasons': ["Feature 'items' is constant (<= 1 distinct value)."]}, 'model_gate': {'passed': True, 'reasons': []}, 'output_gate': {'passed': True, 'reasons': []}}
```

## 4. Sample Structured Prediction Log Lines (`logs/predictions.jsonl`)
```json
{"timestamp": "2026-12-10T11:10:34.452917+00:00", "model_version": "1.0.0", "endpoint": "/predict/eta", "prediction": 50.267, "confidence": 1.0, "latency_ms": 4.927}
{"timestamp": "2026-12-10T11:13:26.303052+00:00", "model_version": "1.0.0", "endpoint": "/predict/eta", "prediction": 50.267, "confidence": 1.0, "latency_ms": 4.581}
{"timestamp": "2026-12-10T11:13:26.307536+00:00", "model_version": "1.0.0", "endpoint": "/predict/cancel-risk", "prediction": 0, "confidence": 0.978427, "latency_ms": 3.248}
{"timestamp": "2026-12-10T11:13:26.311594+00:00", "model_version": "1.0.0", "endpoint": "/predict/eta", "prediction": 56.913, "confidence": 1.0, "latency_ms": 3.155}
{"timestamp": "2026-12-10T11:13:26.315843+00:00", "model_version": "1.0.0", "endpoint": "/predict/cancel-risk", "prediction": 1, "confidence": 0.776786, "latency_ms": 3.435}
{"timestamp": "2026-12-10T11:13:26.319997+00:00", "model_version": "1.0.0", "endpoint": "/predict/eta", "prediction": 59.406, "confidence": 1.0, "latency_ms": 3.29}
{"timestamp": "2026-12-10T11:13:26.324055+00:00", "model_version": "1.0.0", "endpoint": "/predict/cancel-risk", "prediction": 0, "confidence": 0.990213, "latency_ms": 3.227}
{"timestamp": "2026-12-10T11:13:26.328075+00:00", "model_version": "1.0.0", "endpoint": "/predict/eta", "prediction": 34.45, "confidence": 1.0, "latency_ms": 3.171}
{"timestamp": "2026-12-10T11:13:26.332127+00:00", "model_version": "1.0.0", "endpoint": "/predict/cancel-risk", "prediction": 0, "confidence": 0.992606, "latency_ms": 3.262}
{"timestamp": "2026-12-10T11:13:26.336135+00:00", "model_version": "1.0.0", "endpoint": "/predict/eta", "prediction": 56.655, "confidence": 1.0, "latency_ms": 3.157}
{"timestamp": "2026-12-10T11:13:26.340010+00:00", "model_version": "1.0.0", "endpoint": "/predict/cancel-risk", "prediction": 1, "confidence": 0.536559, "latency_ms": 3.111}
{"timestamp": "2026-12-10T11:13:26.737357+00:00", "model_version": "1.0.0", "endpoint": "/support/ask", "prediction": "ZPOL-GC-04,ZPOL-RF-01", "confidence": 1.0, "latency_ms": 396.406}
{"timestamp": "2026-12-10T11:13:26.738575+00:00", "model_version": "1.0.0", "endpoint": "/support/ask", "prediction": "refused", "confidence": 0.0, "latency_ms": 0.012}
{"timestamp": "2026-12-10T11:13:26.746014+00:00", "model_version": "1.0.0", "endpoint": "/predict/eta", "prediction": 50.267, "confidence": 1.0, "latency_ms": 3.951}
{"timestamp": "2026-12-10T11:13:26.750649+00:00", "model_version": "1.0.0", "endpoint": "/predict/cancel-risk", "prediction": 0, "confidence": 0.978427, "latency_ms": 3.681}
{"timestamp": "2026-12-10T11:13:26.755845+00:00", "model_version": "1.0.0", "endpoint": "/predict/eta", "prediction": 56.913, "confidence": 1.0, "latency_ms": 4.326}
{"timestamp": "2026-12-10T11:13:26.760000+00:00", "model_version": "1.0.0", "endpoint": "/predict/cancel-risk", "prediction": 1, "confidence": 0.776786, "latency_ms": 3.264}
{"timestamp": "2026-12-10T11:13:26.764057+00:00", "model_version": "1.0.0", "endpoint": "/predict/eta", "prediction": 59.406, "confidence": 1.0, "latency_ms": 3.191}
{"timestamp": "2026-12-10T11:13:26.768154+00:00", "model_version": "1.0.0", "endpoint": "/predict/cancel-risk", "prediction": 0, "confidence": 0.990213, "latency_ms": 3.245}
{"timestamp": "2026-12-10T11:13:26.772488+00:00", "model_version": "1.0.0", "endpoint": "/predict/eta", "prediction": 34.45, "confidence": 1.0, "latency_ms": 3.494}
```

## 5. Container Packaging Note
Dockerfile is configured from `python:3.12-slim` installing pinned `requirements.txt` before copying application modules and launching `uvicorn app.main:app --host 0.0.0.0 --port 8000` (local Uvicorn & TestClient verification executed directly on macOS).
