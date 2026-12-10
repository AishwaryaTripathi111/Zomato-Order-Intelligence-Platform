# Model Card — Cancellation-Risk Classifier (`cancel_pipeline.joblib`)

- **Intended Use:** Score order cancellation probability at placement to trigger proactive confirmation outreach.
- **Training Data:** 9,568 cleaned orders (`data/train.csv`, 6.53% positive cancellation rate).
- **Metrics:** 5-fold CV PR-AUC = 0.2591; operating threshold `0.10` tuned on OOF predictions for INR 120 FN / INR 15 FP business costs.
- **Limitations & Ethical Considerations:** Observational associations reflect correlation rather than causation; automated flags must trigger supportive confirmation rather than punitive order blocking.
