# Architecture Decision Records & Risk Register

## ADR-01: Embed `build_features` Inside Pickled Scikit-Learn Pipelines
- **Context:** Training-serving skew occurs if feature transformations or restaurant frequency encodings are reimplemented in the API.
- **Decision:** Wrap `build_features` in `FunctionTransformer` with frozen training `freq_counts` as step 1 of both `.joblib` pipelines.
- **Consequence:** Offline and FastAPI predictions match to within floating-point precision.

## ADR-02: Cost-Sensitive Threshold Selection (`0.10`) Over Default `0.50`
- **Context:** Cancellation rate is 6.53%, and an unflagged cancellation costs INR 120 vs. INR 15 for a confirmation call.
- **Decision:** Select threshold `0.10` via out-of-fold cost minimisation on training data only.
- **Consequence:** Substantially lowers expected operational loss per 1,000 orders.

## ADR-03: Hybrid RRF + Cross-Encoder Retrieval with Similarity Threshold Guardrail
- **Context:** Support queries mix informal phrasing with exact policy IDs (`ZPOL-*`) and out-of-scope questions.
- **Decision:** Fuse Dense Cosine + alphanumeric BM25 via RRF ($k=60$), re-rank top 10 with `ms-marco-MiniLM-L-6-v2`, and refuse queries below `0.35` cosine similarity.
- **Consequence:** High precision on both semantic and exact-code policy queries while blocking hallucinations on out-of-scope inputs.

## Risk Register
| Risk | Likelihood | Impact | Mitigation |
| :--- | :---: | :---: | :--- |
| Monsoon weather / distance distribution shift | Medium | High | Daily PSI monitoring (`mlops/drift.py`) + automated retraining gate |
| Prompt injection / PII leakage in support chat | Medium | High | Two-level input guard + regex/domain-allowlist output guard |
| City-level recall disparity due to small sample sizes | Low | Medium | Quarterly fairness audit + calibrated per-city thresholds |
