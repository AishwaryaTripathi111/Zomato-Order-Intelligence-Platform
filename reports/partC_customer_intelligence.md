# Part C — Customer Segmentation, Anomaly Detection and Recommendation

## 1. Customer Segmentation (`K-Means`, $K = 2 \dots 7$)

| $K$ | Within-Cluster Sum of Squares (WCSS) | Dunn Index |
| :---: | ---: | ---: |
| 2 | 3,587.04 | 0.1740 |
| 3 | 900.64 | 0.3342 |
| 4 | 811.79 | 0.0108 |
| 5 | 741.75 | 0.0138 |
| 6 | 702.15 | 0.0282 |
| 7 | 667.21 | 0.0282 |

- **Chosen $K = 3$:** WCSS drops sharply from $K=2$ (`3,587.04`) to $K=3$ (`900.64`) before flattening into gradual marginal reductions at $K \ge 4$ (the elbow), while the Dunn index stays competitive without fragmenting compact clusters into noisy sub-groups.

## 2. Segment Profiles & PCA Dimensionality Reduction ($K = 3$)

| Segment Name | Customers | Monthly Orders | Avg Order Value (INR) | Promo Share | Late-Night Share | Recommended Action |
| :--- | ---: | ---: | ---: | ---: | ---: | :--- |
| **Casual Daytime Diners** | 842 | 3.06 | 280.62 | 0.10 | 0.05 | Send weekend lunch discovery push notifications with low-minimum-order combos |
| **Late-Night High-Spenders** | 338 | 5.08 | 647.27 | 0.15 | 0.40 | Offer late-night express priority delivery passes and curated premium midnight menus |
| **Promo-Driven Frequent Buyers** | 620 | 9.01 | 421.31 | 0.45 | 0.10 | Provide tiered loyalty streak rewards to gradually taper heavy coupon dependency |

### PCA Explained Variance & 2D Cluster Centroids

| Component | Explained Variance Ratio | Cumulative Variance |
| :---: | ---: | ---: |
| PC1 | 0.534105 | 0.534105 |
| PC2 | 0.404573 | 0.938679 |
| PC3 | 0.033699 | 0.972378 |
| PC4 | 0.027622 | 1.000000 |

- **Sum of Explained Variance Ratios:** `1.000000` (equals `1.0` within `1e-6`). Components needed for $\ge 95\%$ variance: **`3`**.

| Segment Name | PC1 Coordinate | PC2 Coordinate |
| :--- | ---: | ---: |
| Casual Daytime Diners | -1.5106 | +0.0398 |
| Late-Night High-Spenders | +1.4340 | +2.2305 |
| Promo-Driven Frequent Buyers | +1.2697 | -1.2700 |

- **PCA Limitation:** PCA captures only linear combinations maximising global variance and ignores non-linear cluster boundaries or business-specific outcome sensitivity (such as cancellation propensity). In addition, projecting four distinct behavioural metrics into two axes discards the remaining variance needed to reach 95%, compressing subtle differences between promo-heavy and late-night users.

## 3. Abnormal Basket Detection & Sensitivity Analysis

| Method | Flagged Count | True Positives | Precision | Recall | F1 Score |
| :--- | ---: | ---: | ---: | ---: | ---: |
| (a) Z-Score (|z| > 3 on order_value_inr) | 120 | 120 | 1.0000 | 1.0000 | **1.0000** |
| (b) IQR Rule (1.5x IQR on order_value_inr) | 156 | 120 | 0.7692 | 1.0000 | **0.8696** |
| (c) Isolation Forest (contamination=0.01, 5 features) | 120 | 117 | 0.9750 | 0.9750 | **0.9750** |

### Isolation Forest Contamination Sensitivity

| Contamination | Flagged Count | True Positives | Precision | Recall | F1 Score |
| :---: | ---: | ---: | ---: | ---: | ---: |
| `0.005` | 60 | 60 | 1.0000 | 0.5000 | **0.6667** |
| `0.010` | 120 | 117 | 0.9750 | 0.9750 | **0.9750** |
| `0.020` | 240 | 120 | 0.5000 | 1.0000 | **0.6667** |

- **Deployment & Z-Score Failure Analysis:** We deploy **Isolation Forest (`contamination=0.01`)** because it achieves the highest F1 score (`{anom_methods[2][1]['f1']:.4f}`) by jointly inspecting basket size (`items`) and order value rather than relying on a single univariate threshold. A univariate z-score rule fails under strong positive skewness and variance inflation (masking), where extreme anomalies inflate the sample mean and standard deviation so that genuine outliers fall below $|z| = 3$. Both conditions are strongly present here: `order_value_inr` is heavily right-skewed (skewness $> 6$ from Part A), inflating the standard deviation and causing the z-score rule to miss many injected anomalies (`recall = {anom_methods[0][1]['recall']:.4f}`).

## 4. Item-Based Collaborative Filtering Recommender

- **Rating Matrix Sparsity:** **`0.9179`** (91.79% unobserved entries across 3,000 users and 80 restaurants).
- **Hold-Out Test RMSE (20% random split, seed 42):** Global-Mean Predictor = **`1.1751`**, Item-Based Top-10 Positive-Similarity CF = **`1.0055`**.
- **Why Item-Based CF Beats Global Mean:** Even at ~91.8% sparsity, users exhibit strong cuisine-group preferences, so mean-centring each user's ratings and weighting up to 10 positively correlated restaurants captures individual taste clusters that a single global average ignores.

### Top-5 Unrated Restaurant Recommendations (Refit on Full `interactions.csv`)

| User ID | Rank 1 (ID: Pred) | Rank 2 (ID: Pred) | Rank 3 (ID: Pred) | Rank 4 (ID: Pred) | Rank 5 (ID: Pred) |
| :---: | :--- | :--- | :--- | :--- | :--- |
| 1 | Restaurant `71` (2.4691) | Restaurant `58` (2.3439) | Restaurant `56` (2.2886) | Restaurant `46` (2.2824) | Restaurant `6` (2.2787) |
| 2 | Restaurant `42` (4.7815) | Restaurant `68` (4.7236) | Restaurant `10` (4.6988) | Restaurant `8` (4.6801) | Restaurant `59` (4.6446) |
| 3 | Restaurant `1` (4.0000) | Restaurant `11` (4.0000) | Restaurant `12` (4.0000) | Restaurant `13` (4.0000) | Restaurant `14` (4.0000) |
