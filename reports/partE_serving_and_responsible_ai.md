# Part E — Serving, MLOps, Monitoring & Responsible AI

## 1. FastAPI Service & Latency Benchmarks (200 Simulated Requests)

- **Verification Output:** `API checks passed! Monitoring snapshot: {'total_predictions': 212, 'total_errors': 1, 'cancel_flag_rate_last_100': 0.26, 'latency_p50_ms': 3.298, 'latency_p95_ms': 4.299, 'latency_p99_ms': 11.648}`

- **Why P99 Matters More Than Mean Latency:** Average latency hides tail spikes caused by garbage collection, cold cache lookups, or concurrent load, whereas P99 guarantees that 99% of checkout requests complete well inside Zomato's sub-second SLA without timing out.

## 2. Drift Detection (Reference: `data/train.csv`)

### 2a. Unshifted Comparison (`data/test.csv`)

| Feature | Model Feature? | Bins Used | KS Stat | KS p-value | PSI | Status |
| :--- | :---: | :---: | ---: | ---: | ---: | :--- |
| `items` | Yes | 6 | 0.0080 | 0.9996 | `0.0007` | no drift |
| `order_value_inr` | Yes | 10 | 0.0133 | 0.8861 | `0.0017` | no drift |
| `distance_km` | Yes | 10 | 0.0142 | 0.8471 | `0.0031` | no drift |
| `prep_time_min` | Yes | 10 | 0.0144 | 0.8324 | `0.0030` | no drift |
| `rider_load` | Yes | 5 | 0.0048 | 1.0000 | `0.0009` | no drift |
| `promo_used` | Yes | 1 | 0.0080 | 0.9996 | `0.0000` | no drift |
| `weather (4 categories)` | Yes | 4 | N/A | N/A | `0.0007` | no drift |

### 2b. Shifted Comparison (`distance_km + 4.0`, `heavy_rain = 25%`)

| Feature | Model Feature? | Bins Used | KS Stat | KS p-value | PSI | Status |
| :--- | :---: | :---: | ---: | ---: | ---: | :--- |
| `items` | Yes | 6 | 0.0080 | 0.9996 | **`0.0007`** | **no drift** |
| `order_value_inr` | Yes | 10 | 0.0133 | 0.8861 | **`0.0017`** | **no drift** |
| `distance_km` | Yes | 10 | 0.6178 | 0.0000 | **`4.8945`** | **significant drift** |
| `prep_time_min` | Yes | 10 | 0.0144 | 0.8324 | **`0.0030`** | **no drift** |
| `rider_load` | Yes | 5 | 0.0048 | 1.0000 | **`0.0009`** | **no drift** |
| `promo_used` | Yes | 1 | 0.0080 | 0.9996 | **`0.0000`** | **no drift** |
| `weather (4 categories)` | Yes | 4 | N/A | N/A | **`0.2326`** | **significant drift** |

- **Retraining Policy:** If any core model feature exhibits PSI > 0.20 for two consecutive daily windows (or if rolling 7-day ETA RMSE / cancellation PR-AUC degrades past release-gate bounds), trigger an automated retraining pipeline on the latest 90-day window. Candidate models must pass all data, model, and output release gates in shadow mode before promoting weights.

## 3. Responsible AI: Fairness, Privacy & Human Oversight

### 3a. Fairness Across Cities (Test Set at Optimal Threshold = `0.10`)

| City | Orders | Actual Positives | Selection Rate | True Positive Rate | False Positive Rate | Precision |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| Bengaluru | 518 | 33 | 0.1873 | 0.5455 | 0.1629 | 0.1856 |
| Delhi | 450 | 25 | 0.1511 | 0.5200 | 0.1294 | 0.1912 |
| Hyderabad | 426 | 29 | 0.1737 | 0.6897 | 0.1360 | 0.2703 |
| Mumbai | 525 | 29 | 0.2248 | 0.6552 | 0.1996 | 0.1610 |
| Pune | 473 | 41 | 0.1607 | 0.5122 | 0.1273 | 0.2763 |

- **Aggregate Fairness Metrics:** Demographic Parity Difference = **`0.0737`**, Equal-Opportunity Difference = **`0.1775`**, Selection Ratio (min/max) = **`0.6723`**.

- **Interpretation & Mitigation:** Each city has ~25–38 positive cancellations in the test set, so single-order fluctuations move city-level TPR and selection rates. If sustained disparity appears, applying city-calibrated probability thresholds equalises selection/recall rates across cities.

### 3b. Data Privacy & PII Classification Table

| File | Column / Key | Classification | Rationale |
| :--- | :--- | :--- | :--- |
| `orders.csv` | `order_id`, `customer_id` | Direct identifier | Uniquely identifies an individual order or customer account |
| `orders.csv` | `restaurant_id`, `order_ts`, `city`, `order_value_inr`, `distance_km` | Quasi-identifier | Combination of city, exact timestamp, restaurant, and basket value can re-identify a trip |
| `orders.csv` | `items`, `prep_time_min`, `rider_load`, `weather`, `payment_mode`, `promo_used`, `delivery_time_min`, `cancelled`, `refund_issued` | Non-identifying | Operational/aggregate order attributes |
| `customers.csv` | `customer_id` | Direct identifier | Unique customer account key |
| `customers.csv` | `city`, `monthly_orders`, `avg_order_value_inr`, `promo_share`, `late_night_share` | Quasi-identifier | Behavioural profile + city could narrow down high-frequency individuals |
| `restaurants.csv` | `restaurant_id`, `cuisine`, `rating`, `avg_prep_min`, `price_tier` | Non-identifying | Merchant-level attributes |
| `interactions.csv` | `user_id` | Direct identifier | Unique panel user identifier |
| `interactions.csv` | `restaurant_id`, `rating` | Non-identifying | Aggregate rating value |
| `tickets.csv` | `ticket_id` | Direct identifier | Unique support ticket key |
| `tickets.csv` | `text`, `category` | Non-identifying (unless user types PII) | Free-text complaint scrubbed by output guard |
| `anomaly_truth.csv` | `order_id` | Direct identifier | Links directly to an individual order |
| `help_center.json` | `doc_id`, `text` | Non-identifying | Public policy corpus |
| `golden_set.json` | `question`, `expected_doc_id` | Non-identifying | Synthetic evaluation benchmark |

- **Logging Policy & Definitions:** Prediction logs store **no identifiers** (only timestamp, model version, endpoint, prediction, confidence, and latency). **Pseudonymisation** replaces direct identifiers with a reversible keyed hash/token under strict access controls, whereas **anonymisation** irreversibly strips or aggregates identifying attributes so individuals cannot be re-identified.

### 3c. Human Oversight Policy (Per 1,000 Orders)

| Risk Band | Probability Range | Automated / Human Action | Expected Orders / 1,000 | Cost Implication |
| :--- | :---: | :--- | ---: | :--- |
| **Low Risk** | $p < 0.10$ | No intervention (standard dispatch) | 819.0 | INR 0 upfront; rare unflagged cancellation costs INR 120 |
| **Moderate Risk** | $0.10 \le p < 0.30$ | Automated in-app / WhatsApp confirmation prompt | 148.0 | Low automated message cost prevents INR 120 wasted rider dispatch |
| **High Risk** | $p \ge 0.30$ | Priority human support agent confirmation call | 33.0 | INR 15 agent call cost justified by high cancellation probability |
