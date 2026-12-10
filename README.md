# Zomato Order Intelligence & Support Assistant Platform

An end-to-end machine learning, retrieval-augmented support, and MLOps platform built for food-delivery operations across five Indian cities (Bengaluru, Mumbai, Delhi, Hyderabad, and Pune).

## Repository Layout

- `src/` — Shared feature engineering (`build_features`) embedded directly inside serialized Scikit-Learn pipelines.
- `app/` — FastAPI inference & support service (`app/main.py`) and Hybrid RRF + Cross-Encoder support engine (`app/assistant.py`).
- `guardrails/` — Two-level prompt-injection & harmful-content input guards (`input_guard.py`) plus regex PII masking & domain-allowlist output sanitiser (`output_guard.py`).
- `mlops/` — Automated data/model/output release gates (`pipeline_gates.py`), thread-safe JSONL latency/prediction monitor (`monitoring.py`), and PSI + KS drift detector (`drift.py`).
- `prompts/` — Zero-shot and few-shot ticket triage prompt templates and evaluation rubric.
- `scripts/` — Ordered end-to-end pipeline scripts (`partA_clean_and_audit.py` through `partE_evaluate.py`).
- `models/` — Serialized ETA regression pipeline (`eta_pipeline.joblib`), cancellation-risk classifier (`cancel_pipeline.joblib`), and tuned operating threshold (`cancel_threshold.json`).
- `reports/` — Generated technical evaluation reports for Parts A–E.
- `docs/` — Model cards (`model_card_eta.md`, `model_card_cancel_risk.md`), architecture decision records & risk register (`decisions.md`), and verbatim execution verification log (`verification_log.md`).
- `tests/` — FastAPI integration, schema validation (`422`), `< 1e-9` offline-vs-API parity, guardrail, and 200-request latency checks (`api_checks.py`).

## Data Dictionary

### Primary Table: `data/orders.csv` (12,000 raw orders $\rightarrow$ 11,960 cleaned orders)

| Column              | Type    | Description                                                                         |
| :------------------ | :------ | :---------------------------------------------------------------------------------- |
| `order_id`          | `int`   | Unique order identifier                                                             |
| `customer_id`       | `int`   | Unique customer account identifier                                                  |
| `restaurant_id`     | `int`   | Unique restaurant partner identifier                                                |
| `order_ts`          | `str`   | Order placement timestamp (`YYYY-MM-DD HH:MM`)                                      |
| `city`              | `str`   | Delivery city (`Bengaluru`, `Mumbai`, `Delhi`, `Hyderabad`, `Pune`)                 |
| `items`             | `int`   | Number of items in the order ($\ge 1$)                                              |
| `order_value_inr`   | `float` | Total order basket value in INR ($> 0$)                                             |
| `distance_km`       | `float` | Delivery distance in kilometres ($> 0$)                                             |
| `prep_time_min`     | `float` | Kitchen preparation time in minutes ($> 0$)                                         |
| `rider_load`        | `int`   | Concurrent active orders assigned to the rider ($\ge 0$)                            |
| `weather`           | `str`   | Weather condition (`clear`, `rain`, `heavy_rain`)                                   |
| `payment_mode`      | `str`   | Payment method (`upi`, `card`, `cod`, `wallet`)                                     |
| `promo_used`        | `int`   | Binary promotional voucher flag (`0` or `1`)                                        |
| `delivery_time_min` | `float` | Actual end-to-end delivery duration in minutes (ETA target)                         |
| `cancelled`         | `int`   | Binary cancellation outcome (`0` or `1`, cancellation target)                       |
| `refund_issued`     | `int`   | Binary refund flag (`0` or `1`, post-outcome leakage column excluded from features) |

### Supporting Datasets (`data/`)

- `customers.csv` — Customer-level behavioural aggregates (`monthly_orders`, `avg_order_value_inr`, `promo_share`, `late_night_share`).
- `restaurants.csv` — Merchant metadata (`cuisine`, `rating`, `avg_prep_min`, `price_tier`).
- `interactions.csv` — User–restaurant implicit/explicit rating matrix for recommendation experiments.
- `tickets.csv` — Customer support ticket texts labeled across six triage categories.
- `anomaly_truth.csv` — Ground-truth anomaly labels for operational outlier detection.
- `help_center.json` — Official Zomato policy knowledge base (`18` self-contained policy documents).
- `golden_set.json` & `oos_questions.json` — In-scope golden QA benchmark (`16` questions) and out-of-scope refusal benchmark (`8` questions).

## Stack Choices (Local Execution)

- **Tabular & Neural Modeling:** `scikit-learn`, `xgboost`, `imbalanced-learn`, `torch`, `shap`
- **Embeddings, Retrieval & Re-ranking:** `sentence-transformers` (`all-MiniLM-L6-v2`), `cross-encoder/ms-marco-MiniLM-L-6-v2`, `chromadb` (local cosine persistence), `rank-bm25`, `langchain-text-splitters`
- **Serving & MLOps:** `fastapi`, `uvicorn`, `pydantic`, `scipy` (KS + PSI drift), Docker (`python:3.12-slim`)

## Reproduction Order

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# Part A: Data cleaning, leakage removal & stratified 80/20 split
PYTHONPATH=. python scripts/partA_clean_and_audit.py

# Part B: ETA regression, cancellation risk, threshold tuning & neural baseline
PYTHONPATH=. python scripts/partB_eta.py
PYTHONPATH=. python scripts/partB_cancel.py
PYTHONPATH=. python scripts/partB_neural.py

# Part C: Customer segmentation, anomaly detection & hybrid recommender
PYTHONPATH=. python scripts/partC_intelligence.py

# Part D: Build ChromaDB vector index & evaluate triage, RRF retrieval, guardrails & judge
PYTHONPATH=. python scripts/partD_build_index.py
PYTHONPATH=. python scripts/partD_support.py

# Part E: API integration checks, release gates, drift audit, fairness & model cards
PYTHONPATH=. python tests/api_checks.py
PYTHONPATH=. python mlops/pipeline_gates.py
PYTHONPATH=. python scripts/partE_evaluate.py
```
