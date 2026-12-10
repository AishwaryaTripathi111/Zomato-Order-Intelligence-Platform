# Model Card — Delivery-Time (ETA) Regression (`eta_pipeline.joblib`)

- **Intended Use:** Predict order delivery duration (`delivery_time_min`) at checkout across five Indian cities.
- **Training Data:** 9,568 cleaned orders (`data/train.csv`, 80% stratified split, Jan–Apr 2026).
- **Metrics:** Overall Test RMSE = 4.99 min (66.1% reduction vs. 14.75 min baseline), MAE = 3.92 min, $R^2 = 0.885$.
- **Limitations & Ethical Considerations:** Coarse weather labels miss hyper-local traffic/flooding; customer UI should display confidence ranges rather than point estimates so riders are not pressured to speed.
