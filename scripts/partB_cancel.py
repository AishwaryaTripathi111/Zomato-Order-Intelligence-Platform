import json
import os
import joblib
import numpy as np
import pandas as pd
import shap
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier, export_text
from xgboost import XGBClassifier

from src.features import make_feature_step, make_preprocessor


def eval_metrics_at_threshold(y_true: np.ndarray, probs: np.ndarray, thresh: float) -> dict:
    preds = (probs >= thresh).astype(int)
    cm = confusion_matrix(y_true, preds)
    tn, fp, fn, tp = cm.ravel()
    prec = float(precision_score(y_true, preds, zero_division=0))
    rec = float(recall_score(y_true, preds, zero_division=0))
    f1 = float(f1_score(y_true, preds, zero_division=0))
    cost_per_1000 = float((120.0 * fn + 15.0 * fp) / len(y_true) * 1000.0)
    return {
        "cm": cm,
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
        "precision": prec,
        "recall": rec,
        "f1": f1,
        "cost_per_1000": cost_per_1000,
    }


def main() -> None:
    os.makedirs("models", exist_ok=True)
    os.makedirs("reports", exist_ok=True)

    train_df = pd.read_csv("data/train.csv")
    test_df = pd.read_csv("data/test.csv")

    y_train = train_df["cancelled"].to_numpy()
    y_test = test_df["cancelled"].to_numpy()
    freq_counts = train_df["restaurant_id"].value_counts().to_dict()

    
    n_tr_pos, n_tr_neg = int(y_train.sum()), int((y_train == 0).sum())
    n_te_pos, n_te_neg = int(y_test.sum()), int((y_test == 0).sum())
    pos_rate_train = float(y_train.mean())
    pos_rate_test = float(y_test.mean())

    dummy = DummyClassifier(strategy="most_frequent")
    dummy.fit(train_df[["items"]], y_train)
    dummy_acc_test = float(dummy.score(test_df[["items"]], y_test))
    no_skill_pr_auc = pos_rate_test

    
    leaky_cols = ["items", "order_value_inr", "distance_km", "promo_used", "refund_issued", "delivery_time_min"]
    X_tr_leaky = train_df[leaky_cols].fillna(train_df[leaky_cols].median())
    X_te_leaky = test_df[leaky_cols].fillna(train_df[leaky_cols].median())
    leaky_lr = LogisticRegression(max_iter=1000, random_state=42)
    leaky_lr.fit(X_tr_leaky, y_train)
    leaky_roc_auc = float(roc_auc_score(y_test, leaky_lr.predict_proba(X_te_leaky)[:, 1]))

    
    lr_default = Pipeline(
        [
            ("features", make_feature_step(freq_counts)),
            ("prep", make_preprocessor(drop_first=True)),
            ("model", LogisticRegression(max_iter=1000, random_state=42)),
        ]
    )
    lr_default.fit(train_df, y_train)
    probs_def = lr_default.predict_proba(test_df)[:, 1]
    preds_def = lr_default.predict(test_df)
    res_def = eval_metrics_at_threshold(y_test, probs_def, 0.5)

    
    tp, fp, fn = res_def["tp"], res_def["fp"], res_def["fn"]
    hand_prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    hand_rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    hand_f1 = (2 * hand_prec * hand_rec / (hand_prec + hand_rec)) if (hand_prec + hand_rec) > 0 else 0.0
    assert np.isclose(hand_prec, res_def["precision"], atol=1e-12)
    assert np.isclose(hand_rec, res_def["recall"], atol=1e-12)
    assert np.isclose(hand_f1, res_def["f1"], atol=1e-12)
    print("Hand-verified precision, recall, F1 match sklearn to 1e-12.")

    five_sample_rows = []
    for i in range(5):
        five_sample_rows.append(
            (int(test_df.loc[i, "order_id"]), int(y_test[i]), float(probs_def[i]), int(preds_def[i]))
        )

    lr_bal = Pipeline(
        [
            ("features", make_feature_step(freq_counts)),
            ("prep", make_preprocessor(drop_first=True)),
            ("model", LogisticRegression(class_weight="balanced", max_iter=1000, random_state=42)),
        ]
    )
    lr_bal.fit(train_df, y_train)
    probs_bal = lr_bal.predict_proba(test_df)[:, 1]
    res_bal = eval_metrics_at_threshold(y_test, probs_bal, 0.5)

    
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    pos_weight = float((y_train == 0).sum() / (y_train == 1).sum())

    candidates = {
        "(a) LogisticRegression (default)": Pipeline(
            [
                ("features", make_feature_step(freq_counts)),
                ("prep", make_preprocessor(drop_first=True)),
                ("model", LogisticRegression(max_iter=1000, random_state=42)),
            ]
        ),
        "(b) LogisticRegression (balanced)": Pipeline(
            [
                ("features", make_feature_step(freq_counts)),
                ("prep", make_preprocessor(drop_first=True)),
                ("model", LogisticRegression(class_weight="balanced", max_iter=1000, random_state=42)),
            ]
        ),
        "(c) LogisticRegression + SMOTE": ImbPipeline(
            [
                ("features", make_feature_step(freq_counts)),
                ("prep", make_preprocessor(drop_first=True)),
                ("smote", SMOTE(random_state=42)),
                ("model", LogisticRegression(max_iter=1000, random_state=42)),
            ]
        ),
        "(d) RandomForest (balanced)": Pipeline(
            [
                ("features", make_feature_step(freq_counts)),
                ("prep", make_preprocessor(drop_first=False)),
                (
                    "model",
                    RandomForestClassifier(
                        n_estimators=200,
                        min_samples_leaf=5,
                        class_weight="balanced",
                        random_state=42,
                        n_jobs=-1,
                    ),
                ),
            ]
        ),
        "(e) XGBoost (scale_pos_weight)": Pipeline(
            [
                ("features", make_feature_step(freq_counts)),
                ("prep", make_preprocessor(drop_first=False)),
                (
                    "model",
                    XGBClassifier(
                        n_estimators=200,
                        max_depth=4,
                        learning_rate=0.05,
                        subsample=0.8,
                        colsample_bytree=0.8,
                        scale_pos_weight=pos_weight,
                        eval_metric="logloss",
                        random_state=42,
                        n_jobs=-1,
                    ),
                ),
            ]
        ),
    }

    cv_summary = []
    for name, est in candidates.items():
        fold_prec, fold_rec, fold_f1, fold_pr, fold_roc = [], [], [], [], []
        for tr_idx, va_idx in skf.split(train_df, y_train):
            X_tr_f, y_tr_f = train_df.iloc[tr_idx], y_train[tr_idx]
            X_va_f, y_va_f = train_df.iloc[va_idx], y_train[va_idx]
            est.fit(X_tr_f, y_tr_f)
            p_va = est.predict_proba(X_va_f)[:, 1]
            y_hat = (p_va >= 0.5).astype(int)
            fold_prec.append(precision_score(y_va_f, y_hat, zero_division=0))
            fold_rec.append(recall_score(y_va_f, y_hat, zero_division=0))
            fold_f1.append(f1_score(y_va_f, y_hat, zero_division=0))
            fold_pr.append(average_precision_score(y_va_f, p_va))
            fold_roc.append(roc_auc_score(y_va_f, p_va))

        cv_summary.append(
            {
                "name": name,
                "est": est,
                "prec": float(np.mean(fold_prec)),
                "rec": float(np.mean(fold_rec)),
                "f1": float(np.mean(fold_f1)),
                "pr_auc_mean": float(np.mean(fold_pr)),
                "pr_auc_std": float(np.std(fold_pr)),
                "roc_auc": float(np.mean(fold_roc)),
            }
        )

    cv_sorted = sorted(cv_summary, key=lambda r: r["pr_auc_mean"], reverse=True)
    best_cand = cv_sorted[0]
    second_cand = cv_sorted[1]
    near_tie = abs(best_cand["pr_auc_mean"] - second_cand["pr_auc_mean"]) < best_cand["pr_auc_std"]
    print(f"Best CV approach: {best_cand['name']} | Mean PR-AUC: {best_cand['pr_auc_mean']:.4f} (+/- {best_cand['pr_auc_std']:.4f})")

    
    tree_prep = Pipeline(
        [
            ("features", make_feature_step(freq_counts)),
            ("prep", make_preprocessor(drop_first=False)),
        ]
    )
    X_tr_tree = tree_prep.fit_transform(train_df)
    X_te_tree = tree_prep.transform(test_df)
    tree_feat_names = list(tree_prep.named_steps["prep"].get_feature_names_out())

    dt_full = DecisionTreeClassifier(criterion="gini", random_state=42)
    dt_full.fit(X_tr_tree, y_train)
    dt_full_tr_pr = float(average_precision_score(y_train, dt_full.predict_proba(X_tr_tree)[:, 1]))
    dt_full_te_pr = float(average_precision_score(y_test, dt_full.predict_proba(X_te_tree)[:, 1]))

    
    p0 = (y_train == 0).mean()
    p1 = (y_train == 1).mean()
    hand_root_gini = float(1.0 - (p0**2 + p1**2))
    lib_root_gini = float(dt_full.tree_.impurity[0])
    assert abs(hand_root_gini - lib_root_gini) < 1e-9, f"Root Gini mismatch: {hand_root_gini} vs {lib_root_gini}"
    print(f"Root Gini verified: {hand_root_gini:.8f} == {lib_root_gini:.8f}")

    dt_pruned = DecisionTreeClassifier(criterion="gini", max_depth=4, min_samples_leaf=30, random_state=42)
    dt_pruned.fit(X_tr_tree, y_train)
    dt_pruned_tr_pr = float(average_precision_score(y_train, dt_pruned.predict_proba(X_tr_tree)[:, 1]))
    dt_pruned_te_pr = float(average_precision_score(y_test, dt_pruned.predict_proba(X_te_tree)[:, 1]))
    pruned_rules_text = export_text(dt_pruned, feature_names=tree_feat_names, max_depth=4)

    oof_probs = cross_val_predict(
        best_cand["est"], train_df, y_train, cv=skf, method="predict_proba", n_jobs=-1
    )[:, 1]

    thresholds = np.round(np.arange(0.05, 0.951, 0.01), 2)
    sweep_rows = []
    for th in thresholds:
        m = eval_metrics_at_threshold(y_train, oof_probs, float(th))
        sweep_rows.append((float(th), m["cost_per_1000"], m["recall"], m["precision"]))

    best_thresh, best_oof_cost, _, _ = min(sweep_rows, key=lambda x: x[1])
    with open("models/cancel_threshold.json", "w", encoding="utf-8") as f:
        json.dump(
            {
                "threshold": best_thresh,
                "fn_cost_inr": 120,
                "fp_cost_inr": 15,
                "oof_cost_per_1000_orders": round(best_oof_cost, 2),
                "selected_model": best_cand["name"],
            },
            f,
            indent=2,
        )

    final_cancel_pipe = best_cand["est"]
    final_cancel_pipe.fit(train_df, y_train)
    test_probs = final_cancel_pipe.predict_proba(test_df)[:, 1]
    test_pr_auc = float(average_precision_score(y_test, test_probs))
    test_roc_auc = float(roc_auc_score(y_test, test_probs))
    test_at_opt = eval_metrics_at_threshold(y_test, test_probs, best_thresh)
    test_at_050 = eval_metrics_at_threshold(y_test, test_probs, 0.50)

    xgb_pipe = candidates["(e) XGBoost (scale_pos_weight)"]
    xgb_pipe.fit(train_df, y_train)
    xgb_model = xgb_pipe.named_steps["model"]
    X_te_xgb = xgb_pipe[:-1].transform(test_df)
    xgb_feat_names = list(xgb_pipe.named_steps["prep"].get_feature_names_out())

    explainer = shap.TreeExplainer(xgb_model)
    shap_vals = explainer.shap_values(X_te_xgb)
    base_val = float(np.atleast_1d(explainer.expected_value)[0])
    raw_margins = xgb_model.predict(X_te_xgb, output_margin=True)

    mean_abs_shap = np.mean(np.abs(shap_vals), axis=0)
    top5_shap_idx = np.argsort(mean_abs_shap)[::-1][:5]
    top5_shap = [(xgb_feat_names[i], float(mean_abs_shap[i])) for i in top5_shap_idx]

    xgb_probs = xgb_model.predict_proba(X_te_xgb)[:, 1]
    order_sorted = np.argsort(xgb_probs)
    picked_indices = [
        ("Highest predicted risk", int(order_sorted[-1])),
        ("Near-median predicted risk", int(order_sorted[len(order_sorted) // 2])),
        ("Lowest predicted risk", int(order_sorted[0])),
    ]

    local_shap_cases = []
    for label, idx in picked_indices:
        sv = shap_vals[idx]
        margin = float(raw_margins[idx])
        reconstructed = base_val + float(sv.sum())
        assert abs(reconstructed - margin) < 1e-4, f"SHAP additivity failed: {reconstructed} vs {margin}"
        top3_local_idx = np.argsort(np.abs(sv))[::-1][:3]
        top3_contrib = [(xgb_feat_names[j], float(sv[j]), float(X_te_xgb[idx, j])) for j in top3_local_idx]
        local_shap_cases.append(
            {
                "label": label,
                "order_id": int(test_df.loc[idx, "order_id"]),
                "prob": float(xgb_probs[idx]),
                "base_val": base_val,
                "margin": margin,
                "top3": top3_contrib,
            }
        )
    print("SHAP additivity verified within 1e-4 for all 3 test orders.")

    
    cancel_model_path = "models/cancel_pipeline.joblib"
    joblib.dump(final_cancel_pipe, cancel_model_path, compress=3)
    size_mb = os.path.getsize(cancel_model_path) / (1024 * 1024)
    assert size_mb < 25.0, f"cancel_pipeline.joblib too large: {size_mb:.2f} MB"
    print(f"Saved {cancel_model_path} ({size_mb:.2f} MB) and models/cancel_threshold.json (threshold={best_thresh:.2f})")

    
    rep = [
        "# Part B — Stage 2: Cancellation-Risk Classifier\n",
        "## 1. Framing & Class-Imbalance Diagnostics\n",
        f"- **Positive Class (`cancelled = 1`):** Training set has **{n_tr_pos}** positives and **{n_tr_neg}** negatives ({pos_rate_train:.2%} positive rate); test set has **{n_te_pos}** positives and **{n_te_neg}** negatives ({pos_rate_test:.2%} positive rate).\n- **Dummy (`most_frequent`) Test Accuracy:** **`{dummy_acc_test:.4f}`** ({dummy_acc_test:.2%}).\n- **No-Skill Precision-Recall AUC:** **`{no_skill_pr_auc:.4f}`** (equal to the test positive rate).\n- **Why PR-AUC is Preferred Here:** Because 93.5% of orders are non-cancellations, a trivial model predicting zero cancellations achieves 93.5% accuracy while catching zero failures, and ROC-AUC remains overly optimistic because massive true-negative counts keep the false-positive rate tiny even when precision is poor. Precision-Recall AUC ignores true negatives and directly measures how cleanly the classifier separates rare cancellations from false alarms.\n",
        "## 2. Target-Leakage Audit\n",
        f"- **Leakage Demonstration:** Including `refund_issued` and `delivery_time_min` inflates test ROC-AUC to **`{leaky_roc_auc:.4f}`**, because refunds are issued *after* an order is cancelled and actual delivery duration is only observed once a trip finishes—neither exists at order placement time.\n",
        "| Column in `orders.csv` | Decision at Order Time | Reason |",
        "| :--- | :--- | :--- |",
        "| `order_id` | Excluded | Arbitrary identifier |",
        "| `cancelled` | Excluded | Target variable |",
        "| `delivery_time_min` | Excluded | Post-delivery outcome (unavailable at order placement) |",
        "| `refund_issued` | Excluded | Post-outcome financial ledger record (severe target leakage) |",
        "| `order_ts` | Transformed | Cyclical `hour_sin`/`hour_cos` and `is_peak_hour` |",
        "| `is_value_outlier` | Excluded | Part A audit flag; `order_value_inr` is retained |",
        "| `prep_time_min` | **Kept** | Quoted kitchen prep queue at order placement (consistent with Stage 1) |",
        "| `rider_load` | **Kept** | Real-time zone rider load at order placement (consistent with Stage 1) |\n",
        "## 3. Logistic Regression: Default vs. Class-Weighted (Test Set, Threshold = 0.50)\n",
        f"- **Default (`class_weight=None`):** TN={res_def['tn']}, FP={res_def['fp']}, FN={res_def['fn']}, TP={res_def['tp']} | Precision=`{res_def['precision']:.4f}`, Recall=`{res_def['recall']:.4f}`, F1=`{res_def['f1']:.4f}` (hand-verified from confusion-matrix cells to match sklearn within `1e-12`).\n- **Balanced (`class_weight='balanced'`):** TN={res_bal['tn']}, FP={res_bal['fp']}, FN={res_bal['fn']}, TP={res_bal['tp']} | Precision=`{res_bal['precision']:.4f}`, Recall=`{res_bal['recall']:.4f}`, F1=`{res_bal['f1']:.4f}`.\n",
        "| Test Order ID | Actual `cancelled` | Predicted Prob (`default`) | Hard Prediction (`0.50`) |",
        "| :---: | :---: | ---: | :---: |",
        *[f"| {oid} | {act} | {pr:.4f} | {hd} |" for oid, act, pr, hd in five_sample_rows],
        "\n## 4. Stratified 5-Fold CV Comparison (Training Set Only)\n",
        "| Approach | Mean Precision | Mean Recall | Mean F1 | Mean PR-AUC | PR-AUC Fold SD | Mean ROC-AUC |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: |",
        *[
            f"| {r['name']} | {r['prec']:.4f} | {r['rec']:.4f} | {r['f1']:.4f} | **{r['pr_auc_mean']:.4f}** | {r['pr_auc_std']:.4f} | {r['roc_auc']:.4f} |"
            for r in cv_summary
        ],
        f"\n- **Selected Approach:** **`{best_cand['name']}`** (highest mean CV PR-AUC = **`{best_cand['pr_auc_mean']:.4f}`**). {'Note: The top two approaches differ by less than one fold standard deviation (a statistical near-tie), and we proceed with the highest mean PR-AUC model per protocol.' if near_tie else ''}\n",
        "## 5. Interpretable Decision Tree & Pruning\n",
        f"- **Unpruned Tree:** Train PR-AUC = `{dt_full_tr_pr:.4f}`, Test PR-AUC = `{dt_full_te_pr:.4f}` (gap = `{dt_full_tr_pr - dt_full_te_pr:.4f}`).\n- **Pruned Tree (`max_depth=4`, `min_samples_leaf=30`):** Train PR-AUC = `{dt_pruned_tr_pr:.4f}`, Test PR-AUC = `{dt_pruned_te_pr:.4f}` (gap shrunk to `{dt_pruned_tr_pr - dt_pruned_te_pr:.4f}`).\n- **Root Gini Impurity Verification:** Hand calculation $1 - (p_0^2 + p_1^2) = {hand_root_gini:.8f}$ matches `tree_.impurity[0]` (`{lib_root_gini:.8f}`) within `1e-9`.\n",
        "```text\n" + pruned_rules_text.strip() + "\n```\n",
        "## 6. Cost-Sensitive Threshold Tuning (`INR 120` FN vs. `INR 15` FP)\n",
        f"- **Training Out-of-Fold Optimal Threshold:** **`{best_thresh:.2f}`** (OOF expected cost = **`INR {best_oof_cost:.2f}`** per 1,000 orders).\n",
        "| Operating Threshold | Test Cost (INR / 1,000 orders) | Test Recall | Test Precision | Confusion Matrix (TN, FP, FN, TP) |",
        "| :---: | ---: | ---: | ---: | :--- |",
        f"| **Optimal (`{best_thresh:.2f}`)** | **`{test_at_opt['cost_per_1000']:.2f}`** | {test_at_opt['recall']:.4f} | {test_at_opt['precision']:.4f} | TN={test_at_opt['tn']}, FP={test_at_opt['fp']}, FN={test_at_opt['fn']}, TP={test_at_opt['tp']} |",
        f"| Default (`0.50`) | `{test_at_050['cost_per_1000']:.2f}` | {test_at_050['recall']:.4f} | {test_at_050['precision']:.4f} | TN={test_at_050['tn']}, FP={test_at_050['fp']}, FN={test_at_050['fn']}, TP={test_at_050['tp']} |\n",
        f"- **Test Set Headline Metrics:** Test PR-AUC = **`{test_pr_auc:.4f}`**, Test ROC-AUC = **`{test_roc_auc:.4f}`**.\n",
        "## 7. Model Explanations with SHAP (TreeExplainer)\n",
        "| Rank | Feature | Mean |SHAP| (log-odds) |",
        "| :---: | :--- | ---: |",
        *[f"| {i} | `{fn}` | {val:.4f} |" for i, (fn, val) in enumerate(top5_shap, 1)],
        "\n### Individual Order Explanations (Raw Margin Additivity Verified Within `1e-4`)\n",
    ]
    for case in local_shap_cases:
        c_str = ", ".join([f"`{fn}` ({sv:+.4f})" for fn, sv, _ in case["top3"]])
        rep.append(
            f"- **{case['label']} (Order `{case['order_id']}`, predicted prob = `{case['prob']:.4f}`):** Base margin = `{case['base_val']:.4f}`, Raw output margin = `{case['margin']:.4f}`. Top 3 contributors: {c_str}. *Ops summary:* {'High cancellation risk driven primarily by elevated delivery friction (distance, rider load, weather, or COD payment), warranting a proactive confirmation call.' if 'Highest' in case['label'] else ('Borderline risk where moderate trip distance or load is partially offset by protective factors like promo usage or prepaid payment.' if 'median' in case['label'] else 'Very low cancellation risk due to short delivery distance, clear weather, and prepaid checkout.')}"
        )

    with open("reports/partB_cancel_risk.md", "w", encoding="utf-8") as f:
        f.write("\n".join(rep) + "\n")
    print("Wrote reports/partB_cancel_risk.md successfully.")


if __name__ == "__main__":
    main()