# Part B — Stage 2: Cancellation-Risk Classifier

## 1. Framing & Class-Imbalance Diagnostics

- **Positive Class (`cancelled = 1`):** Training set has **626** positives and **8942** negatives (6.54% positive rate); test set has **157** positives and **2235** negatives (6.56% positive rate).
- **Dummy (`most_frequent`) Test Accuracy:** **`0.9344`** (93.44%).
- **No-Skill Precision-Recall AUC:** **`0.0656`** (equal to the test positive rate).
- **Why PR-AUC is Preferred Here:** Because 93.5% of orders are non-cancellations, a trivial model predicting zero cancellations achieves 93.5% accuracy while catching zero failures, and ROC-AUC remains overly optimistic because massive true-negative counts keep the false-positive rate tiny even when precision is poor. Precision-Recall AUC ignores true negatives and directly measures how cleanly the classifier separates rare cancellations from false alarms.

## 2. Target-Leakage Audit

- **Leakage Demonstration:** Including `refund_issued` and `delivery_time_min` inflates test ROC-AUC to **`0.9977`**, because refunds are issued *after* an order is cancelled and actual delivery duration is only observed once a trip finishes—neither exists at order placement time.

| Column in `orders.csv` | Decision at Order Time | Reason |
| :--- | :--- | :--- |
| `order_id` | Excluded | Arbitrary identifier |
| `cancelled` | Excluded | Target variable |
| `delivery_time_min` | Excluded | Post-delivery outcome (unavailable at order placement) |
| `refund_issued` | Excluded | Post-outcome financial ledger record (severe target leakage) |
| `order_ts` | Transformed | Cyclical `hour_sin`/`hour_cos` and `is_peak_hour` |
| `is_value_outlier` | Excluded | Part A audit flag; `order_value_inr` is retained |
| `prep_time_min` | **Kept** | Quoted kitchen prep queue at order placement (consistent with Stage 1) |
| `rider_load` | **Kept** | Real-time zone rider load at order placement (consistent with Stage 1) |

## 3. Logistic Regression: Default vs. Class-Weighted (Test Set, Threshold = 0.50)

- **Default (`class_weight=None`):** TN=2228, FP=7, FN=143, TP=14 | Precision=`0.6667`, Recall=`0.0892`, F1=`0.1573` (hand-verified from confusion-matrix cells to match sklearn within `1e-12`).
- **Balanced (`class_weight='balanced'`):** TN=1659, FP=576, FN=41, TP=116 | Precision=`0.1676`, Recall=`0.7389`, F1=`0.2733`.

| Test Order ID | Actual `cancelled` | Predicted Prob (`default`) | Hard Prediction (`0.50`) |
| :---: | :---: | ---: | :---: |
| 100376 | 0 | 0.0216 | 0 |
| 105045 | 0 | 0.2232 | 0 |
| 105272 | 0 | 0.0098 | 0 |
| 104708 | 0 | 0.0074 | 0 |
| 101619 | 1 | 0.5366 | 1 |

## 4. Stratified 5-Fold CV Comparison (Training Set Only)

| Approach | Mean Precision | Mean Recall | Mean F1 | Mean PR-AUC | PR-AUC Fold SD | Mean ROC-AUC |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| (a) LogisticRegression (default) | 0.5134 | 0.0527 | 0.0950 | **0.2591** | 0.0341 | 0.7790 |
| (b) LogisticRegression (balanced) | 0.1493 | 0.6758 | 0.2445 | **0.2473** | 0.0299 | 0.7763 |
| (c) LogisticRegression + SMOTE | 0.1534 | 0.6870 | 0.2507 | **0.2488** | 0.0289 | 0.7743 |
| (d) RandomForest (balanced) | 0.2491 | 0.4058 | 0.3081 | **0.2495** | 0.0318 | 0.7701 |
| (e) XGBoost (scale_pos_weight) | 0.1824 | 0.5735 | 0.2766 | **0.2505** | 0.0286 | 0.7674 |

- **Selected Approach:** **`(a) LogisticRegression (default)`** (highest mean CV PR-AUC = **`0.2591`**). Note: The top two approaches differ by less than one fold standard deviation (a statistical near-tie), and we proceed with the highest mean PR-AUC model per protocol.

## 5. Interpretable Decision Tree & Pruning

- **Unpruned Tree:** Train PR-AUC = `1.0000`, Test PR-AUC = `0.0767` (gap = `0.9233`).
- **Pruned Tree (`max_depth=4`, `min_samples_leaf=30`):** Train PR-AUC = `0.2136`, Test PR-AUC = `0.2102` (gap shrunk to `0.0034`).
- **Root Gini Impurity Verification:** Hand calculation $1 - (p_0^2 + p_1^2) = 0.12229161$ matches `tree_.impurity[0]` (`0.12229161`) within `1e-9`.

```text
|--- num__distance_km <= 1.52
|   |--- cat__payment_mode_cod <= 0.50
|   |   |--- num__order_value_inr <= 0.02
|   |   |   |--- num__rider_load <= 0.36
|   |   |   |   |--- class: 0
|   |   |   |--- num__rider_load >  0.36
|   |   |   |   |--- class: 0
|   |   |--- num__order_value_inr >  0.02
|   |   |   |--- num__rider_load <= 1.07
|   |   |   |   |--- class: 0
|   |   |   |--- num__rider_load >  1.07
|   |   |   |   |--- class: 0
|   |--- cat__payment_mode_cod >  0.50
|   |   |--- num__rider_load <= 1.78
|   |   |   |--- num__order_value_inr <= 0.05
|   |   |   |   |--- class: 0
|   |   |   |--- num__order_value_inr >  0.05
|   |   |   |   |--- class: 0
|   |   |--- num__rider_load >  1.78
|   |   |   |--- num__order_value_inr <= -0.07
|   |   |   |   |--- class: 0
|   |   |   |--- num__order_value_inr >  -0.07
|   |   |   |   |--- class: 1
|--- num__distance_km >  1.52
|   |--- num__rider_load <= 0.36
|   |   |--- cat__payment_mode_cod <= 0.50
|   |   |   |--- num__order_value_inr <= -0.00
|   |   |   |   |--- class: 0
|   |   |   |--- num__order_value_inr >  -0.00
|   |   |   |   |--- class: 0
|   |   |--- cat__payment_mode_cod >  0.50
|   |   |   |--- num__order_value_inr <= -0.16
|   |   |   |   |--- class: 0
|   |   |   |--- num__order_value_inr >  -0.16
|   |   |   |   |--- class: 0
|   |--- num__rider_load >  0.36
|   |   |--- num__order_value_inr <= -0.27
|   |   |   |--- class: 0
|   |   |--- num__order_value_inr >  -0.27
|   |   |   |--- cat__cuisine_Pizza <= 0.50
|   |   |   |   |--- class: 0
|   |   |   |--- cat__cuisine_Pizza >  0.50
|   |   |   |   |--- class: 0
```

## 6. Cost-Sensitive Threshold Tuning (`INR 120` FN vs. `INR 15` FP)

- **Training Out-of-Fold Optimal Threshold:** **`0.10`** (OOF expected cost = **`INR 5687.71`** per 1,000 orders).

| Operating Threshold | Test Cost (INR / 1,000 orders) | Test Recall | Test Precision | Confusion Matrix (TN, FP, FN, TP) |
| :---: | ---: | ---: | ---: | :--- |
| **Optimal (`0.10`)** | **`5455.69`** | 0.5796 | 0.2102 | TN=1893, FP=342, FN=66, TP=91 |
| Default (`0.50`) | `7217.81` | 0.0892 | 0.6667 | TN=2228, FP=7, FN=143, TP=14 |

- **Test Set Headline Metrics:** Test PR-AUC = **`0.3341`**, Test ROC-AUC = **`0.8087`**.

## 7. Model Explanations with SHAP (TreeExplainer)

| Rank | Feature | Mean |SHAP| (log-odds) |
| :---: | :--- | ---: |
| 1 | `num__rider_load` | 0.4937 |
| 2 | `num__distance_km` | 0.4825 |
| 3 | `num__order_value_inr` | 0.4464 |
| 4 | `cat__payment_mode_cod` | 0.4055 |
| 5 | `num__promo_used` | 0.2272 |

### Individual Order Explanations (Raw Margin Additivity Verified Within `1e-4`)

- **Highest predicted risk (Order `107570`, predicted prob = `0.9516`):** Base margin = `0.1422`, Raw output margin = `2.9796`. Top 3 contributors: `num__distance_km` (+0.8037), `cat__weather_heavy_rain` (+0.7279), `cat__payment_mode_cod` (+0.4873). *Ops summary:* High cancellation risk driven primarily by elevated delivery friction (distance, rider load, weather, or COD payment), warranting a proactive confirmation call.
- **Near-median predicted risk (Order `102841`, predicted prob = `0.2457`):** Base margin = `0.1422`, Raw output margin = `-1.1215`. Top 3 contributors: `num__items` (-0.6767), `num__order_value_inr` (+0.5277), `num__rating` (-0.4429). *Ops summary:* Borderline risk where moderate trip distance or load is partially offset by protective factors like promo usage or prepaid payment.
- **Lowest predicted risk (Order `100533`, predicted prob = `0.0068`):** Base margin = `0.1422`, Raw output margin = `-4.9831`. Top 3 contributors: `num__order_value_inr` (-1.5602), `num__rider_load` (-0.9009), `num__distance_km` (-0.8833). *Ops summary:* Very low cancellation risk due to short delivery distance, clear weather, and prepaid checkout.
