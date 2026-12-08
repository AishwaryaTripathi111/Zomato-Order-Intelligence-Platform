# Part A — Data Foundation and Statistical Audit

## 1. Cleaning & Preprocessing Audit Log

| Step | Rows | Missing Cells (4 key cols) | Notes |
| :--- | ---: | ---: | :--- |
| Raw loaded | 12,400 | 1,245 | Loaded with keep_default_na=False, na_values=[''] |
| Cleaning step 1: Deduplicate | 12,000 | 1,200 | Removed exact duplicate rows (keep='first') |
| Cleaning step 2: Standardise strings & NA | 12,000 | 1,440 | Trimmed strings, title-cased city, mapped Bangalore->Bengaluru, converted 'NA' weather to NaN |
| Cleaning step 3: Correct types | 12,000 | 1,440 | Parsed order_value_inr to float and order_ts with explicit %Y-%m-%d and %d/%m/%Y formats |
| Cleaning step 4: Remove impossible values | 11,960 | 1,437 | Dropped rows with items == 0 or distance_km <= 0 |
| Outlier flagging (train IQR fences) | 11,960 | 1,437 | Flagged 124 train & 30 test rows (upper fence INR 2059.00) |
| Imputation (train medians & weather mode) | 11,960 | 0 | Applied train params: {'distance_km_median': 3.56, 'prep_time_min_median': 18.2, 'rider_load_median': 2.0, 'weather_mode': 'clear'} |

- **Outliers (Train IQR):** Q1=404.00, Q3=1066.00, IQR=662.00, Upper Fence=INR 2059.00 (124 train, 30 test flagged; all retained).
- **Imputation (Train only):** `{'distance_km_median': 3.56, 'prep_time_min_median': 18.2, 'rider_load_median': 2.0, 'weather_mode': 'clear'}`.

## 2. City & Weather Aggregations (Imputed Train Set)

| City | Weather | Mean ETA (min) | Orders | Cancel Rate |
| :--- | :--- | ---: | ---: | ---: |
| Bengaluru | clear | 51.68 | 1332 | 0.0593 |
| Bengaluru | heavy_rain | 65.62 | 140 | 0.1643 |
| Bengaluru | rain | 57.99 | 420 | 0.0524 |
| Delhi | clear | 51.39 | 1304 | 0.0521 |
| Delhi | heavy_rain | 64.71 | 149 | 0.1342 |
| Delhi | rain | 57.21 | 409 | 0.0465 |
| Hyderabad | clear | 51.42 | 1249 | 0.0568 |
| Hyderabad | heavy_rain | 65.84 | 119 | 0.1176 |
| Hyderabad | rain | 56.65 | 365 | 0.0630 |
| Mumbai | clear | 51.50 | 1502 | 0.0732 |
| Mumbai | heavy_rain | 64.61 | 186 | 0.1344 |
| Mumbai | rain | 58.15 | 431 | 0.0742 |
| Pune | clear | 51.62 | 1372 | 0.0510 |
| Pune | heavy_rain | 67.69 | 162 | 0.1605 |
| Pune | rain | 57.22 | 428 | 0.0561 |

### Orders > 60 Minutes by City (Pandas vs. NumPy)

| City | Pandas % > 60 min | NumPy % > 60 min | Abs Diff |
| :--- | ---: | ---: | ---: |
| Bengaluru | 30.2854% | 30.2854% | 0.00e+00 |
| Delhi | 30.7197% | 30.7197% | 3.55e-15 |
| Hyderabad | 29.1979% | 29.1979% | 3.55e-15 |
| Mumbai | 30.1085% | 30.1085% | 0.00e+00 |
| Pune | 30.0204% | 30.0204% | 0.00e+00 |

Max absolute difference across both checks: **`1.07e-13`**.

## 3. Exploratory Analysis & Data Quality Dimensions

| Variable | Raw Skewness | `log1p` Skewness |
| :--- | ---: | ---: |
| `delivery_time_min` | 0.7173 | -0.0730 |
| `order_value_inr` | 10.5778 | 0.6741 |

### Top 3 Features Correlated with `delivery_time_min`

| Rank | Feature | Pearson r |
| :---: | :--- | ---: |
| 1 | `distance_km` | 0.7820 |
| 2 | `prep_time_min` | 0.3703 |
| 3 | `rider_load` | 0.1915 |

### Data Quality Dimensions

| Dimension | Defect Found | Affected Rows | Fixed By |
| :--- | :--- | ---: | :--- |
| **Accuracy** | 25 rows with `items == 0` and 15 rows with `distance_km == -1.0` | 40 | Cleaning Step 4 |
| **Completeness** | 400 exact duplicates; 1,200 missing numeric cells + 240 `'NA'` strings in `weather` | 400 dupes / 1,440 missing | Cleaning Steps 1–2 & Train Imputation |
| **Consistency** | 2,400 `DD/MM/YYYY` timestamps, 1,800 city case/space/`Bangalore` variants, 1,200 `'INR 1,240'` strings | Up to 5,400 | Cleaning Steps 2–3 |
| **Timeliness** | Checked whether any `order_ts` fell outside `[2026-01-01, 2026-04-30]` or in the future | None found (0 rows) | Verified in Step 3 assertions |

## 4. Hypothesis Tests ($\alpha = 0.05$)

### Test 1: Clear vs. Rain Delivery Time (n = 500 each)
- **Shapiro-Wilk Normality:** Clear $W=0.9619$ ($p=4.3140e-10$), Rain $W=0.9763$ ($p=3.0709e-07$). Since normality is rejected ($p < 0.05$), we use **Mann-Whitney U test**.
- **$H_0$:** Clear and rain delivery times have identical distributions. **$H_1$:** Distributions differ.
- **Result:** Stat = `91352.00`, $p = 1.7300e-13$, $\alpha = 0.05$.
- **Decision:** Reject $H_0$ — rain significantly increases delivery duration, requiring dynamic weather buffers in customer ETAs.

### Test 2: Delivery Time Across Five Cities
- **Test:** **Kruskal-Wallis test**.
- **$H_0$:** Delivery-time distributions are identical across all five cities. **$H_1$:** At least one city differs.
- **Result:** Stat = `2.9936`, $p = 0.5589$, $\alpha = 0.05$.
- **Decision:** Fail to reject $H_0$ — baseline delivery times do not differ significantly across cities, supporting a unified baseline model.

### Test 3: Independence of `payment_mode` and `cancelled`
- **$H_0$:** Cancellation is independent of payment mode. **$H_1$:** Cancellation depends on payment mode.
- **Result:** $\chi^2 = 182.2249$ (df=3), $p = 2.9172e-39$, $\alpha = 0.05$.

| Payment Mode | Obs (0) | Exp (0) | Obs (1) | Exp (1) |
| :--- | ---: | ---: | ---: | ---: |
| card | 1841 | 1810.27 | 96 | 126.73 |
| cod | 1574 | 1701.86 | 247 | 119.14 |
| upi | 4653 | 4577.54 | 245 | 320.46 |
| wallet | 874 | 852.33 | 38 | 59.67 |

- **Decision:** Reject $H_0$ — payment mode is significantly associated with cancellation (COD cancels more often), though observational correlation does not prove causation because unmeasured factors like lower buyer commitment on COD may drive both.

### Test 4: 95% Confidence Interval & Error Definitions
- **95% CI for Mean ETA:** `53.92 ± 0.29` $\rightarrow$ **`[53.62, 54.21]` minutes**.
- **CI Interpretation:** 95% of intervals constructed this way from repeated random samples of 9,568 orders will capture the true population mean delivery time.
- **Type I vs. Type II Error (Test 1):** A Type I error falsely concludes rain delays orders when it does not (over-padding ETAs), whereas a Type II error misses a real rain delay (under-estimating ETAs and causing late deliveries).
