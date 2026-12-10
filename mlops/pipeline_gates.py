import sys
import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, root_mean_squared_error


def run_data_gate(
    train_df: pd.DataFrame,
    eta_pipe,
    expected_feature_count: int = 19,
    min_minority_share: float = 0.05,
) -> tuple[bool, list[str]]:
    reasons = []
    # Transform through build_features + ColumnTransformer
    feat_df = eta_pipe.named_steps["features"].transform(train_df)
    if feat_df.shape[1] != expected_feature_count:
        reasons.append(f"Expected {expected_feature_count} engineered features, got {feat_df.shape[1]}.")

    X_imp = eta_pipe.named_steps["prep"].transform(feat_df)
    if np.isnan(X_imp).any():
        reasons.append("Missing values remain after pipeline imputation.")

    target_vals = set(train_df["cancelled"].dropna().unique().tolist())
    if not target_vals.issubset({0, 1}) or len(target_vals) < 2:
        reasons.append(f"Target 'cancelled' is not binary {0, 1}: {target_vals}.")

    # Check constant features
    for col in feat_df.columns:
        if feat_df[col].nunique(dropna=True) <= 1:
            reasons.append(f"Feature '{col}' is constant (<= 1 distinct value).")

    minority_share = float(train_df["cancelled"].mean())
    if minority_share < min_minority_share:
        reasons.append(
            f"Minority class share {minority_share:.4f} is below threshold {min_minority_share:.4f}."
        )

    return len(reasons) == 0, reasons


def run_model_gate(train_df: pd.DataFrame, test_df: pd.DataFrame, eta_pipe, cancel_pipe) -> tuple[bool, list[str]]:
    reasons = []
    y_tr_eta = train_df["delivery_time_min"].to_numpy()
    y_te_eta = test_df["delivery_time_min"].to_numpy()
    baseline_rmse = float(root_mean_squared_error(y_te_eta, np.full_like(y_te_eta, y_tr_eta.mean())))
    eta_preds = eta_pipe.predict(test_df)
    model_rmse = float(root_mean_squared_error(y_te_eta, eta_preds))
    if model_rmse > 0.70 * baseline_rmse:
        reasons.append(f"ETA test RMSE {model_rmse:.2f} fails 30% reduction target (<= {0.70 * baseline_rmse:.2f}).")

    y_te_cancel = test_df["cancelled"].to_numpy()
    pos_rate = float(y_te_cancel.mean())
    cancel_probs = cancel_pipe.predict_proba(test_df)[:, 1]
    if np.isnan(cancel_probs).any():
        reasons.append("Cancel-risk predicted probabilities contain NaN.")
    pr_auc = float(average_precision_score(y_te_cancel, cancel_probs))
    if pr_auc < 2.0 * pos_rate:
        reasons.append(f"Cancel-risk PR-AUC {pr_auc:.4f} is less than 2x positive rate ({2.0 * pos_rate:.4f}).")

    return len(reasons) == 0, reasons


def run_output_gate(eta_preds: np.ndarray, cancel_labels: np.ndarray) -> tuple[bool, list[str]]:
    reasons = []
    if not set(np.unique(cancel_labels).tolist()).issubset({0, 1}):
        reasons.append(f"Invalid cancel labels emitted: {np.unique(cancel_labels).tolist()}.")
    if not (eta_preds > 0).all():
        reasons.append("Non-positive ETA prediction emitted.")
    return len(reasons) == 0, reasons


def evaluate_all_gates(train_df: pd.DataFrame, test_df: pd.DataFrame) -> tuple[bool, dict]:
    eta_pipe = joblib.load("models/eta_pipeline.joblib")
    cancel_pipe = joblib.load("models/cancel_pipeline.joblib")

    d_ok, d_reasons = run_data_gate(train_df, eta_pipe)
    m_ok, m_reasons = run_model_gate(train_df, test_df, eta_pipe, cancel_pipe)

    eta_preds = eta_pipe.predict(test_df)
    cancel_probs = cancel_pipe.predict_proba(test_df)[:, 1]
    cancel_labels = (cancel_probs >= 0.10).astype(int)
    o_ok, o_reasons = run_output_gate(eta_preds, cancel_labels)

    all_ok = d_ok and m_ok and o_ok
    return all_ok, {
        "data_gate": {"passed": d_ok, "reasons": d_reasons},
        "model_gate": {"passed": m_ok, "reasons": m_reasons},
        "output_gate": {"passed": o_ok, "reasons": o_reasons},
    }


if __name__ == "__main__":
    train_data = pd.read_csv("data/train.csv")
    test_data = pd.read_csv("data/test.csv")
    if "--fail-demo" in sys.argv:
        train_data["items"] = 1  # Deliberately make 'items' constant
    passed, report = evaluate_all_gates(train_data, test_data)
    print(f"Release gates passed={passed}: {report}")
    sys.exit(0 if passed else 1)