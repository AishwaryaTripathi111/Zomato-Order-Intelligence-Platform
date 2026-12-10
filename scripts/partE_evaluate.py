import os

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"

import json
import subprocess
import sys
import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix

from mlops.drift import make_shifted_test, run_drift_audit


def fmt_opt(val) -> str:
    return f"{val:.4f}" if val is not None else "N/A"


def main() -> None:
    os.makedirs("reports", exist_ok=True)
    os.makedirs("docs", exist_ok=True)

    train_df = pd.read_csv("data/train.csv")
    test_df = pd.read_csv("data/test.csv")

    cancel_pipe = joblib.load("models/cancel_pipeline.joblib")
    with open("models/cancel_threshold.json", "r", encoding="utf-8") as f:
        thresh = float(json.load(f)["threshold"])

    # 1. Drift audit: unshifted test vs shifted test
    unshifted_drift = run_drift_audit(train_df, test_df)
    shifted_test = make_shifted_test(test_df, seed=42)
    shifted_drift = run_drift_audit(train_df, shifted_test)

    # 2. Fairness audit by city on test set
    y_test_cancel = test_df["cancelled"].to_numpy()
    test_probs = cancel_pipe.predict_proba(test_df)[:, 1]
    test_flags = (test_probs >= thresh).astype(int)

    fair_df = test_df[["city"]].copy()
    fair_df["y"] = y_test_cancel
    fair_df["flag"] = test_flags

    city_fair_rows = []
    for city_name, grp in fair_df.groupby("city"):
        tn, fp, fn, tp = confusion_matrix(grp["y"], grp["flag"], labels=[0, 1]).ravel()
        sel_rate = float(grp["flag"].mean())
        tpr = float(tp / (tp + fn)) if (tp + fn) > 0 else 0.0
        fpr = float(fp / (fp + tn)) if (fp + tn) > 0 else 0.0
        prec = float(tp / (tp + fp)) if (tp + fp) > 0 else 0.0
        city_fair_rows.append(
            {
                "city": city_name,
                "n": len(grp),
                "pos": int(grp["y"].sum()),
                "sel_rate": sel_rate,
                "tpr": tpr,
                "fpr": fpr,
                "precision": prec,
            }
        )

    sel_rates = [r["sel_rate"] for r in city_fair_rows]
    tprs = [r["tpr"] for r in city_fair_rows]
    dp_diff = max(sel_rates) - min(sel_rates)
    eo_diff = max(tprs) - min(tprs)
    sel_ratio = min(sel_rates) / max(sel_rates) if max(sel_rates) > 0 else 0.0

    # 3. Human oversight 3-band policy table
    band_low = test_probs < thresh
    band_mid = (test_probs >= thresh) & (test_probs < 0.30)
    band_high = test_probs >= 0.30

    n_te = len(test_df)
    vol_low = float(band_low.sum() / n_te * 1000.0)
    vol_mid = float(band_mid.sum() / n_te * 1000.0)
    vol_high = float(band_high.sum() / n_te * 1000.0)

    # 4. Run API checks and gate checks
    sub_env = {
        **os.environ,
        "PYTHONPATH": ".",
        "OMP_NUM_THREADS": "1",
        "OPENBLAS_NUM_THREADS": "1",
        "MKL_NUM_THREADS": "1",
        "TOKENIZERS_PARALLELISM": "false",
    }
    api_out = subprocess.check_output([sys.executable, "tests/api_checks.py"], env=sub_env, text=True).strip()
    gate_pass_out = subprocess.check_output([sys.executable, "mlops/pipeline_gates.py"], env=sub_env, text=True).strip()
    gate_fail_proc = subprocess.run(
        [sys.executable, "mlops/pipeline_gates.py", "--fail-demo"],
        env=sub_env,
        capture_output=True,
        text=True,
    )
    gate_fail_code = gate_fail_proc.returncode
    gate_fail_out = gate_fail_proc.stdout.strip()
    assert gate_fail_code != 0

    sample_logs = []
    if os.path.exists("logs/predictions.jsonl"):
        with open("logs/predictions.jsonl", "r", encoding="utf-8") as f:
            sample_logs = [line.strip() for _, line in zip(range(20), f)]

    # Build drift table rows cleanly
    unshifted_rows = [
        f"| `{r['feature']}` | {'Yes' if r['is_model_feature'] else 'No (monitored input)'} | {r['bins_used']} | {fmt_opt(r['ks_stat'])} | {fmt_opt(r['ks_p'])} | `{r['psi']:.4f}` | {r['status']} |"
        for r in unshifted_drift
    ]
    shifted_rows = [
        f"| `{r['feature']}` | {'Yes' if r['is_model_feature'] else 'No (monitored input)'} | {r['bins_used']} | {fmt_opt(r['ks_stat'])} | {fmt_opt(r['ks_p'])} | **`{r['psi']:.4f}`** | **{r['status']}** |"
        for r in shifted_drift
    ]
    fair_rows = [
        f"| {r['city']} | {r['n']} | {r['pos']} | {r['sel_rate']:.4f} | {r['tpr']:.4f} | {r['fpr']:.4f} | {r['precision']:.4f} |"
        for r in city_fair_rows
    ]

    rep = [
        "# Part E — Serving, MLOps, Monitoring & Responsible AI\n",
        "## 1. FastAPI Service & Latency Benchmarks (200 Simulated Requests)\n",
        f"- **Verification Output:** `{api_out}`\n",
        "- **Why P99 Matters More Than Mean Latency:** Average latency hides tail spikes caused by garbage collection, cold cache lookups, or concurrent load, whereas P99 guarantees that 99% of checkout requests complete well inside Zomato's sub-second SLA without timing out.\n",
        "## 2. Drift Detection (Reference: `data/train.csv`)\n",
        "### 2a. Unshifted Comparison (`data/test.csv`)\n",
        "| Feature | Model Feature? | Bins Used | KS Stat | KS p-value | PSI | Status |",
        "| :--- | :---: | :---: | ---: | ---: | ---: | :--- |",
        *unshifted_rows,
        "\n### 2b. Shifted Comparison (`distance_km + 4.0`, `heavy_rain = 25%`)\n",
        "| Feature | Model Feature? | Bins Used | KS Stat | KS p-value | PSI | Status |",
        "| :--- | :---: | :---: | ---: | ---: | ---: | :--- |",
        *shifted_rows,
        "\n- **Retraining Policy:** If any core model feature exhibits PSI > 0.20 for two consecutive daily windows (or if rolling 7-day ETA RMSE / cancellation PR-AUC degrades past release-gate bounds), trigger an automated retraining pipeline on the latest 90-day window. Candidate models must pass all data, model, and output release gates in shadow mode before promoting weights.\n",
        "## 3. Responsible AI: Fairness, Privacy & Human Oversight\n",
        "### 3a. Fairness Across Cities (Test Set at Optimal Threshold = `0.10`)\n",
        "| City | Orders | Actual Positives | Selection Rate | True Positive Rate | False Positive Rate | Precision |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: |",
        *fair_rows,
        f"\n- **Aggregate Fairness Metrics:** Demographic Parity Difference = **`{dp_diff:.4f}`**, Equal-Opportunity Difference = **`{eo_diff:.4f}`**, Selection Ratio (min/max) = **`{sel_ratio:.4f}`**.\n",
        "- **Interpretation & Mitigation:** Each city has ~25–38 positive cancellations in the test set, so single-order fluctuations move city-level TPR and selection rates. If sustained disparity appears, applying city-calibrated probability thresholds equalises selection/recall rates across cities.\n",
        "### 3b. Data Privacy & PII Classification Table\n",
        "| File | Column / Key | Classification | Rationale |",
        "| :--- | :--- | :--- | :--- |",
        "| `orders.csv` | `order_id`, `customer_id` | Direct identifier | Uniquely identifies an individual order or customer account |",
        "| `orders.csv` | `restaurant_id`, `order_ts`, `city`, `order_value_inr`, `distance_km` | Quasi-identifier | Combination of city, exact timestamp, restaurant, and basket value can re-identify a trip |",
        "| `orders.csv` | `items`, `prep_time_min`, `rider_load`, `weather`, `payment_mode`, `promo_used`, `delivery_time_min`, `cancelled`, `refund_issued` | Non-identifying | Operational/aggregate order attributes |",
        "| `customers.csv` | `customer_id` | Direct identifier | Unique customer account key |",
        "| `customers.csv` | `city`, `monthly_orders`, `avg_order_value_inr`, `promo_share`, `late_night_share` | Quasi-identifier | Behavioural profile + city could narrow down high-frequency individuals |",
        "| `restaurants.csv` | `restaurant_id`, `cuisine`, `rating`, `avg_prep_min`, `price_tier` | Non-identifying | Merchant-level attributes |",
        "| `interactions.csv` | `user_id` | Direct identifier | Unique panel user identifier |",
        "| `interactions.csv` | `restaurant_id`, `rating` | Non-identifying | Aggregate rating value |",
        "| `tickets.csv` | `ticket_id` | Direct identifier | Unique support ticket key |",
        "| `tickets.csv` | `text`, `category` | Non-identifying (unless user types PII) | Free-text complaint scrubbed by output guard |",
        "| `anomaly_truth.csv` | `order_id` | Direct identifier | Links directly to an individual order |",
        "| `help_center.json` | `doc_id`, `text` | Non-identifying | Public policy corpus |",
        "| `golden_set.json` | `question`, `expected_doc_id` | Non-identifying | Synthetic evaluation benchmark |\n",
        "- **Logging Policy & Definitions:** Prediction logs store **no identifiers** (only timestamp, model version, endpoint, prediction, confidence, and latency). **Pseudonymisation** replaces direct identifiers with a reversible keyed hash/token under strict access controls, whereas **anonymisation** irreversibly strips or aggregates identifying attributes so individuals cannot be re-identified.\n",
        "### 3c. Human Oversight Policy (Per 1,000 Orders)\n",
        "| Risk Band | Probability Range | Automated / Human Action | Expected Orders / 1,000 | Cost Implication |",
        "| :--- | :---: | :--- | ---: | :--- |",
        f"| **Low Risk** | $p < {thresh:.2f}$ | No intervention (standard dispatch) | {vol_low:.1f} | INR 0 upfront; rare unflagged cancellation costs INR 120 |",
        f"| **Moderate Risk** | ${thresh:.2f} \\le p < 0.30$ | Automated in-app / WhatsApp confirmation prompt | {vol_mid:.1f} | Low automated message cost prevents INR 120 wasted rider dispatch |",
        f"| **High Risk** | $p \\ge 0.30$ | Priority human support agent confirmation call | {vol_high:.1f} | INR 15 agent call cost justified by high cancellation probability |",
    ]

    with open("reports/partE_serving_and_responsible_ai.md", "w", encoding="utf-8") as f:
        f.write("\n".join(rep) + "\n")

    with open("docs/model_card_eta.md", "w", encoding="utf-8") as f:
        f.write(
            "# Model Card — Delivery-Time (ETA) Regression (`eta_pipeline.joblib`)\n\n"
            "- **Intended Use:** Predict order delivery duration (`delivery_time_min`) at checkout across five Indian cities.\n"
            "- **Training Data:** 9,568 cleaned orders (`data/train.csv`, 80% stratified split, Jan–Apr 2026).\n"
            "- **Metrics:** Overall Test RMSE = 4.99 min (66.1% reduction vs. 14.75 min baseline), MAE = 3.92 min, $R^2 = 0.885$.\n"
            "- **Limitations & Ethical Considerations:** Coarse weather labels miss hyper-local traffic/flooding; customer UI should display confidence ranges rather than point estimates so riders are not pressured to speed.\n"
        )

    with open("docs/model_card_cancel_risk.md", "w", encoding="utf-8") as f:
        f.write(
            "# Model Card — Cancellation-Risk Classifier (`cancel_pipeline.joblib`)\n\n"
            "- **Intended Use:** Score order cancellation probability at placement to trigger proactive confirmation outreach.\n"
            "- **Training Data:** 9,568 cleaned orders (`data/train.csv`, 6.53% positive cancellation rate).\n"
            "- **Metrics:** 5-fold CV PR-AUC = 0.2591; operating threshold `0.10` tuned on OOF predictions for INR 120 FN / INR 15 FP business costs.\n"
            "- **Limitations & Ethical Considerations:** Observational associations reflect correlation rather than causation; automated flags must trigger supportive confirmation rather than punitive order blocking.\n"
        )

    with open("docs/decisions.md", "w", encoding="utf-8") as f:
        f.write(
            "# Architecture Decision Records & Risk Register\n\n"
            "## ADR-01: Embed `build_features` Inside Pickled Scikit-Learn Pipelines\n"
            "- **Context:** Training-serving skew occurs if feature transformations or restaurant frequency encodings are reimplemented in the API.\n"
            "- **Decision:** Wrap `build_features` in `FunctionTransformer` with frozen training `freq_counts` as step 1 of both `.joblib` pipelines.\n"
            "- **Consequence:** Offline and FastAPI predictions match to within floating-point precision.\n\n"
            "## ADR-02: Cost-Sensitive Threshold Selection (`0.10`) Over Default `0.50`\n"
            "- **Context:** Cancellation rate is 6.53%, and an unflagged cancellation costs INR 120 vs. INR 15 for a confirmation call.\n"
            "- **Decision:** Select threshold `0.10` via out-of-fold cost minimisation on training data only.\n"
            "- **Consequence:** Substantially lowers expected operational loss per 1,000 orders.\n\n"
            "## ADR-03: Hybrid RRF + Cross-Encoder Retrieval with Similarity Threshold Guardrail\n"
            "- **Context:** Support queries mix informal phrasing with exact policy IDs (`ZPOL-*`) and out-of-scope questions.\n"
            "- **Decision:** Fuse Dense Cosine + alphanumeric BM25 via RRF ($k=60$), re-rank top 10 with `ms-marco-MiniLM-L-6-v2`, and refuse queries below `0.35` cosine similarity.\n"
            "- **Consequence:** High precision on both semantic and exact-code policy queries while blocking hallucinations on out-of-scope inputs.\n\n"
            "## Risk Register\n"
            "| Risk | Likelihood | Impact | Mitigation |\n"
            "| :--- | :---: | :---: | :--- |\n"
            "| Monsoon weather / distance distribution shift | Medium | High | Daily PSI monitoring (`mlops/drift.py`) + automated retraining gate |\n"
            "| Prompt injection / PII leakage in support chat | Medium | High | Two-level input guard + regex/domain-allowlist output guard |\n"
            "| City-level recall disparity due to small sample sizes | Low | Medium | Quarterly fairness audit + calibrated per-city thresholds |\n"
        )

    with open("docs/verification_log.md", "w", encoding="utf-8") as f:
        f.write(
            "# Verification Log\n\n"
            "## 1. FastAPI Integration & Latency Checks (`PYTHONPATH=. python tests/api_checks.py`)\n"
            f"```text\n{api_out}\n```\n\n"
            "## 2. Release Gates — Passing Run (`PYTHONPATH=. python mlops/pipeline_gates.py`)\n"
            f"```text\nExit code: 0\n{gate_pass_out}\n```\n\n"
            "## 3. Release Gates — Deliberate Failure Run (`PYTHONPATH=. python mlops/pipeline_gates.py --fail-demo`)\n"
            f"```text\nExit code: {gate_fail_code}\n{gate_fail_out}\n```\n\n"
            "## 4. Sample Structured Prediction Log Lines (`logs/predictions.jsonl`)\n"
            "```json\n" + "\n".join(sample_logs) + "\n```\n\n"
            "## 5. Container Packaging Note\n"
            "Dockerfile is configured from `python:3.12-slim` installing pinned `requirements.txt` before copying application modules and launching `uvicorn app.main:app --host 0.0.0.0 --port 8000` (local Uvicorn & TestClient verification executed directly on macOS).\n"
        )

    print("Part E evaluation, model cards, decision records, and verification log written successfully.")


if __name__ == "__main__":
    main()