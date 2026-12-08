# Part B — Stage 1: Delivery-Time (ETA) Regression Model

## 1. Problem Framing & Baseline

- **ML Framing:** Supervised regression predicting `delivery_time_min` (continuous minutes) at order quoting time, evaluated by **RMSE** (minutes).
- **Baseline (Training Mean = 53.92 min):** Test RMSE = **`14.75` minutes** (reporting figure only).
- **Success Target ($\ge 30\%$ RMSE reduction):** $\le$ **`10.32` minutes**. Our final `XGBRegressor` achieves **`4.99` minutes** (`-66.1%`), exceeding the 30% reduction target.

## 2. Feature Engineering & Leakage Register

- **Design Matrix Full-Rank Verification:** With `OneHotEncoder(drop='first')` and an explicit intercept column, `np.linalg.matrix_rank` = **`32`** == column count **`32`** (full column rank).
- **Training-Only Counts:** `restaurant_freq` is computed strictly on `train.csv` and stored inside `FunctionTransformer(build_features, kw_args=...)` (uses no target, so safe across CV folds).

| Column in `orders.csv` | Decision | Reason |
| :--- | :--- | :--- |
| `order_id` | Excluded | Arbitrary surrogate identifier; carries no generalisable signal |
| `delivery_time_min` | Excluded | Regression target variable |
| `cancelled` | Excluded | Post-order outcome target (Stage 2) |
| `refund_issued` | Excluded | Recorded after order completion/cancellation (target leakage) |
| `order_ts` | Transformed | Raw timestamp replaced by cyclical `hour_sin`/`hour_cos` and `is_peak_hour` |
| `is_value_outlier` | Excluded | Audit flag derived in Part A; raw `order_value_inr` is retained |
| `prep_time_min` | **Kept** | Kitchen prep-queue estimate queried from restaurant telemetry at order-quoting time |
| `rider_load` | **Kept** | Active rider load in the zone queried from dispatch telemetry at order-quoting time |

## 3. Linear Regression & KNN Tuning (5-Fold CV)

| $k$ | Mean CV RMSE (min) | CV Std (min) |
| :---: | ---: | ---: |
| 3 | 7.7265 | 0.1823 |
| 5 | 7.3345 | 0.2028 |
| 7 | 7.1372 | 0.2596 |
| 9 | 7.0987 | 0.2568 |
| 11 | 7.0753 | 0.2348 |
| 13 | 7.0520 | 0.2366 |
| 15 | 7.0571 | 0.2415 |
| 17 | 7.0607 | 0.2412 |
| 19 | 7.0782 | 0.2427 |
| 21 | 7.0814 | 0.2420 |
| 23 | 7.0991 | 0.2403 |
| 25 | 7.1146 | 0.2452 |
| 27 | 7.1342 | 0.2370 |
| 29 | 7.1415 | 0.2322 |
| 31 | 7.1569 | 0.2416 |

- **Best KNN:** $k = 13$ (CV RMSE = 7.0520 min).
- **Top 3 OLS Coefficients (by magnitude):**
  - `cat__weather_heavy_rain`: **`+13.9297` min** (for one-hot dummies, shift relative to the dropped baseline category)
  - `num__distance_km`: **`+11.1042` min** (for one-hot dummies, shift relative to the dropped baseline category)
  - `cat__weather_rain`: **`+5.8617` min** (for one-hot dummies, shift relative to the dropped baseline category)

## 4. Regularisation (Ridge, Lasso, ElasticNet)

- **Lasso ($lpha = 0.00518$):** Zeroed out **`4`** features (num__price_tier, num__hour_sin, cat__city_Mumbai, cat__cuisine_Pizza). Lasso's $L_1$ penalty has diamond-shaped constraint corners on the coordinate axes that drive weak coefficients to exact zero (indicating no difference from the baseline category for dummies), whereas Ridge's spherical $L_2$ penalty shrinks coefficients proportionally without ever hitting exact zero.

## 5. Tree Ensembles & Feature Importance (80/20 ETA Validation Split)

- **Random Forest OOB vs. Validation:** OOB $R^2$ = **`0.8681`**, 20% ETA Validation $R^2$ = **`0.8656`** (Test $R^2$ reporting figure = `0.8680`).
- **XGBoost Early Stopping:** Stopped at best iteration **`147`** with validation RMSE = **`4.9303` min**.

| Rank | Impurity-Based Top 5 | Score | Permutation Top 5 (Validation) | Mean Drop |
| :---: | :--- | ---: | :--- | ---: |
| 1 | `num__distance_km` | 0.6562 | `num__distance_km` | 1.0373 |
| 2 | `num__prep_time_min` | 0.1491 | `num__prep_time_min` | 0.2198 |
| 3 | `num__dist_x_rain` | 0.0586 | `num__dist_x_rain` | 0.0911 |
| 4 | `num__rider_load` | 0.0271 | `num__rider_load` | 0.0410 |
| 5 | `num__is_peak_hour` | 0.0229 | `num__is_peak_hour` | 0.0400 |

Impurity importance favours high-cardinality continuous splitters on training data, whereas permutation importance measures true out-of-sample predictive degradation when a feature is shuffled.

## 6. Residual & Segment Error Analysis (Test Set)

- **Overall Test Residuals (Actual - Predicted):** Mean = **`+0.030` min**, SD = **`4.994` min**, Test MAE = **`3.60` min**, Test $R^2$ = **`0.8854`**.
- **Business Translation:** A typical delivery-time quote is off by roughly **3.6 minutes** (MAE), with root-mean-square error of **5.0 minutes**.

### Error by City
| City | Orders | Test RMSE (min) | Residual SD (min) |
| :--- | ---: | ---: | ---: |
| Bengaluru | 518 | 4.95 | 4.95 |
| Delhi | 450 | 4.63 | 4.64 |
| Hyderabad | 426 | 5.00 | 5.01 |
| Mumbai | 525 | 4.78 | 4.78 |
| Pune | 473 | 5.56 | 5.56 |

### Error by Distance Band (Heteroscedasticity Check)
| Distance Band | Orders | Test RMSE (min) | Residual SD (min) |
| :--- | ---: | ---: | ---: |
| Short (<= 3 km) | 950 | 3.61 | 3.61 |
| Medium (3-7 km) | 1021 | 4.27 | 4.27 |
| Long (> 7 km) | 330 | 5.78 | 5.79 |
| Distance missing | 91 | 13.91 | 13.98 |

- **Widening Error Spread & Product Implication:** Error spread widens noticeably with distance (and spikes when `distance_km` is missing), so the app should display a widening ETA range (e.g., `32–38 mins` on short trips vs. `48–60 mins` on long trips) rather than a single false-precision point estimate.
- **Model Limitations:** Predictions are least reliable when `distance_km` is missing (imputed to the median, masking true travel distance) and during sudden micro-local weather shifts not captured by coarse categorical weather flags.

## 7. Saved Model Artefact

- **Path:** `models/eta_pipeline.joblib` (0.07 MB < 25 MB limit)
- **SHA-256:** `a5fde4562a93c9f00f557522d07e2311c870bf64a55c0283a61c864d8d624f93`
- **Security Warning:** Never load `.joblib` or pickle files from untrusted sources because deserialisation can execute arbitrary code.
