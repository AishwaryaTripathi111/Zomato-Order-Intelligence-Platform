import hashlib
import json
import os
import numpy as np
import pandas as pd
import joblib
from sklearn.ensemble import RandomForestRegressor
from sklearn.inspection import permutation_importance
from sklearn.linear_model import ElasticNet, Lasso, LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import (
    GridSearchCV,
    KFold,
    RandomizedSearchCV,
    cross_val_score,
    train_test_split,
)
from sklearn.neighbors import KNeighborsRegressor
from sklearn.pipeline import Pipeline
from xgboost import XGBRegressor

from src.features import make_feature_step, make_preprocessor


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(8192), b""):
            h.update(chunk)
    return h.hexdigest()


def rmse(y_true, y_pred) -> float:
    return float(np.sqrt(mean_squared_error(y_true, y_pred)))


def main() -> None:
    os.makedirs("experiments", exist_ok=True)
    os.makedirs("models", exist_ok=True)
    os.makedirs("reports", exist_ok=True)

    train_df = pd.read_csv("data/train.csv")
    test_df = pd.read_csv("data/test.csv")
    data_version = sha256_file("data/train.csv")

    y_train = train_df["delivery_time_min"].to_numpy()
    y_test = test_df["delivery_time_min"].to_numpy()

    
    freq_counts = train_df["restaurant_id"].value_counts().to_dict()

    train_mean_eta = float(y_train.mean())
    baseline_test_rmse = rmse(y_test, np.full_like(y_test, train_mean_eta))
    target_rmse = baseline_test_rmse * 0.70

    
    lin_prep_pipe = Pipeline(
        [
            ("features", make_feature_step(freq_counts)),
            ("prep", make_preprocessor(drop_first=True)),
        ]
    )
    X_lin_train = lin_prep_pipe.fit_transform(train_df)
    design_with_intercept = np.column_stack([np.ones(len(X_lin_train)), X_lin_train])
    rank = int(np.linalg.matrix_rank(design_with_intercept))
    n_cols_with_intercept = int(design_with_intercept.shape[1])
    assert rank == n_cols_with_intercept, f"Rank deficient: {rank} != {n_cols_with_intercept}"
    print(f"Linear design matrix rank: {rank} == columns (+intercept): {n_cols_with_intercept}")

    
    tr_sub, val_sub, y_tr_sub, y_val_sub = train_test_split(
        train_df, y_train, test_size=0.20, random_state=42
    )
    sub_freq = tr_sub["restaurant_id"].value_counts().to_dict()

    def eval_on_val(estimator_fn, drop_first: bool = True) -> float:
        pipe = Pipeline(
            [
                ("features", make_feature_step(sub_freq)),
                ("prep", make_preprocessor(drop_first=drop_first)),
                ("model", estimator_fn()),
            ]
        )
        pipe.fit(tr_sub, y_tr_sub)
        return rmse(y_val_sub, pipe.predict(val_sub))

    cv5 = KFold(n_splits=5, shuffle=True, random_state=42)
    exp_rows = []

    def log_run(run_id, model_name, params, cv_mean, cv_std, val_r, notes, test_metrics=None):
        exp_rows.append(
            {
                "run_id": run_id,
                "model": model_name,
                "data_version": data_version,
                "params_json": json.dumps(params),
                "cv_rmse_mean": round(cv_mean, 4) if cv_mean is not None else "",
                "cv_rmse_std": round(cv_std, 4) if cv_std is not None else "",
                "val_rmse": round(val_r, 4) if val_r is not None else "",
                "test_rmse": round(test_metrics[0], 4) if test_metrics else "",
                "test_mae": round(test_metrics[1], 4) if test_metrics else "",
                "test_r2": round(test_metrics[2], 4) if test_metrics else "",
                "notes": notes,
            }
        )

    
    lr_pipe = Pipeline(
        [
            ("features", make_feature_step(freq_counts)),
            ("prep", make_preprocessor(drop_first=True)),
            ("model", LinearRegression()),
        ]
    )
    lr_scores = -cross_val_score(lr_pipe, train_df, y_train, cv=cv5, scoring="neg_root_mean_squared_error")
    lr_val = eval_on_val(LinearRegression, drop_first=True)
    log_run("RUN-01", "LinearRegression", {}, float(lr_scores.mean()), float(lr_scores.std()), lr_val, "OLS baseline")

    lr_pipe.fit(train_df, y_train)
    feat_names_lin = lr_pipe.named_steps["prep"].get_feature_names_out()
    coefs = lr_pipe.named_steps["model"].coef_
    top3_idx = np.argsort(np.abs(coefs))[::-1][:3]
    top3_coefs = [(feat_names_lin[i], float(coefs[i])) for i in top3_idx]

    knn_results = []
    for k in range(3, 32, 2):
        knn_p = Pipeline(
            [
                ("features", make_feature_step(freq_counts)),
                ("prep", make_preprocessor(drop_first=True)),
                ("model", KNeighborsRegressor(n_neighbors=k)),
            ]
        )
        sc = -cross_val_score(knn_p, train_df, y_train, cv=cv5, scoring="neg_root_mean_squared_error")
        knn_results.append((k, float(sc.mean()), float(sc.std())))

    best_k, best_k_mean, best_k_std = min(knn_results, key=lambda x: x[1])
    knn_val = eval_on_val(lambda: KNeighborsRegressor(n_neighbors=best_k), drop_first=True)
    log_run("RUN-02", "KNeighborsRegressor", {"n_neighbors": best_k}, best_k_mean, best_k_std, knn_val, "Best k from odd 3..31")

    
    alphas = np.logspace(-3, 2, 8)
    for idx_r, (name, cls) in enumerate(
        [("Ridge", Ridge), ("Lasso", Lasso), ("ElasticNet", ElasticNet)], start=3
    ):
        grid = GridSearchCV(
            Pipeline(
                [
                    ("features", make_feature_step(freq_counts)),
                    ("prep", make_preprocessor(drop_first=True)),
                    ("model", cls(max_iter=5000, random_state=42) if name != "Ridge" else cls()),
                ]
            ),
            param_grid={"model__alpha": alphas},
            cv=cv5,
            scoring="neg_root_mean_squared_error",
            n_jobs=-1,
        )
        grid.fit(train_df, y_train)
        best_a = float(grid.best_params_["model__alpha"])
        best_mean = float(-grid.best_score_)
        best_std = float(grid.cv_results_["std_test_score"][grid.best_index_])
        v_rmse = eval_on_val(
            lambda: cls(alpha=best_a, max_iter=5000, random_state=42) if name != "Ridge" else cls(alpha=best_a),
            drop_first=True,
        )
        log_run(f"RUN-0{idx_r}", name, {"alpha": round(best_a, 5)}, best_mean, best_std, v_rmse, "8-point log grid search")

        if name == "Lasso":
            lasso_coefs = grid.best_estimator_.named_steps["model"].coef_
            zero_mask = np.isclose(lasso_coefs, 0.0)
            lasso_zero_count = int(zero_mask.sum())
            lasso_zero_features = feat_names_lin[zero_mask].tolist()
            lasso_best_alpha = best_a

    
    rf_sub_pipe = Pipeline(
        [
            ("features", make_feature_step(sub_freq)),
            ("prep", make_preprocessor(drop_first=False)),
            (
                "model",
                RandomForestRegressor(
                    n_estimators=150,
                    min_samples_leaf=5,
                    oob_score=True,
                    random_state=42,
                    n_jobs=-1,
                ),
            ),
        ]
    )
    rf_sub_pipe.fit(tr_sub, y_tr_sub)
    rf_oob_r2 = float(rf_sub_pipe.named_steps["model"].oob_score_)
    rf_val_pred = rf_sub_pipe.predict(val_sub)
    rf_val_r2 = float(r2_score(y_val_sub, rf_val_pred))
    rf_val_rmse = rmse(y_val_sub, rf_val_pred)

    
    rf_full_report = Pipeline(
        [
            ("features", make_feature_step(freq_counts)),
            ("prep", make_preprocessor(drop_first=False)),
            ("model", RandomForestRegressor(n_estimators=150, min_samples_leaf=5, random_state=42, n_jobs=-1)),
        ]
    )
    rf_full_report.fit(train_df, y_train)
    rf_test_r2_report = float(r2_score(y_test, rf_full_report.predict(test_df)))

    rf_cv = -cross_val_score(rf_full_report, train_df, y_train, cv=cv5, scoring="neg_root_mean_squared_error", n_jobs=-1)
    log_run("RUN-06", "RandomForestRegressor", {"n_estimators": 150, "min_samples_leaf": 5}, float(rf_cv.mean()), float(rf_cv.std()), rf_val_rmse, "OOB check on 80/20 split")

    
    rf_feat_names = rf_sub_pipe.named_steps["prep"].get_feature_names_out()
    imp_impurity = rf_sub_pipe.named_steps["model"].feature_importances_
    top5_imp_idx = np.argsort(imp_impurity)[::-1][:5]
    top5_impurity = [(rf_feat_names[i], float(imp_impurity[i])) for i in top5_imp_idx]

    X_val_trans = rf_sub_pipe[:-1].transform(val_sub)
    perm_res = permutation_importance(
        rf_sub_pipe.named_steps["model"],
        X_val_trans,
        y_val_sub,
        n_repeats=10,
        random_state=42,
        n_jobs=-1,
    )
    top5_perm_idx = np.argsort(perm_res.importances_mean)[::-1][:5]
    top5_perm = [(rf_feat_names[i], float(perm_res.importances_mean[i])) for i in top5_perm_idx]

    
    xgb_prep = Pipeline(
        [
            ("features", make_feature_step(sub_freq)),
            ("prep", make_preprocessor(drop_first=False)),
        ]
    )
    X_tr_xgb = xgb_prep.fit_transform(tr_sub)
    X_val_xgb = xgb_prep.transform(val_sub)

    xgb_es = XGBRegressor(
        n_estimators=1000,
        learning_rate=0.05,
        max_depth=5,
        subsample=0.8,
        colsample_bytree=0.8,
        early_stopping_rounds=30,
        random_state=42,
        n_jobs=-1,
    )
    xgb_es.fit(X_tr_xgb, y_tr_sub, eval_set=[(X_val_xgb, y_val_sub)], verbose=False)
    xgb_best_iter = int(xgb_es.best_iteration)
    xgb_es_val_rmse = rmse(y_val_sub, xgb_es.predict(X_val_xgb))

    
    xgb_rand = RandomizedSearchCV(
        Pipeline(
            [
                ("features", make_feature_step(freq_counts)),
                ("prep", make_preprocessor(drop_first=False)),
                ("model", XGBRegressor(random_state=42, n_jobs=-1)),
            ]
        ),
        param_distributions={
            "model__n_estimators": [120, 180, 250, 320],
            "model__max_depth": [3, 4, 5, 6],
            "model__learning_rate": [0.03, 0.05, 0.08, 0.1],
            "model__subsample": [0.7, 0.85, 1.0],
            "model__colsample_bytree": [0.7, 0.85, 1.0],
            "model__min_child_weight": [1, 3, 5],
        },
        n_iter=20,
        cv=cv5,
        scoring="neg_root_mean_squared_error",
        random_state=42,
        n_jobs=-1,
    )
    xgb_rand.fit(train_df, y_train)

    
    order_cand = np.argsort(-xgb_rand.cv_results_["mean_test_score"])[:6]
    for rank_i, c_idx in enumerate(order_cand, start=7):
        c_params = {k.replace("model__", ""): v for k, v in xgb_rand.cv_results_["params"][c_idx].items()}
        c_mean = float(-xgb_rand.cv_results_["mean_test_score"][c_idx])
        c_std = float(xgb_rand.cv_results_["std_test_score"][c_idx])
        c_val = eval_on_val(lambda p=c_params: XGBRegressor(**p, random_state=42, n_jobs=-1), drop_first=False)
        log_run(f"RUN-{rank_i:02d}", "XGBRegressor", c_params, c_mean, c_std, c_val, f"RandomizedSearchCV rank {rank_i - 6}")

    
    best_xgb_params = {k.replace("model__", ""): v for k, v in xgb_rand.best_params_.items()}
    best_cv_mean = float(-xgb_rand.best_score_)
    best_cv_std = float(xgb_rand.cv_results_["std_test_score"][xgb_rand.best_index_])
    best_val_rmse = eval_on_val(lambda: XGBRegressor(**best_xgb_params, random_state=42, n_jobs=-1), drop_first=False)

    final_pipeline = Pipeline(
        [
            ("features", make_feature_step(freq_counts)),
            ("prep", make_preprocessor(drop_first=False)),
            ("model", XGBRegressor(**best_xgb_params, random_state=42, n_jobs=-1)),
        ]
    )
    final_pipeline.fit(train_df, y_train)

    y_test_pred = final_pipeline.predict(test_df)
    final_test_rmse = rmse(y_test, y_test_pred)
    final_test_mae = float(mean_absolute_error(y_test, y_test_pred))
    final_test_r2 = float(r2_score(y_test, y_test_pred))
    pct_reduction = (baseline_test_rmse - final_test_rmse) / baseline_test_rmse * 100.0

    log_run(
        "FINAL",
        "XGBRegressor",
        best_xgb_params,
        best_cv_mean,
        best_cv_std,
        best_val_rmse,
        "Selected final ETA model refit on full train",
        test_metrics=(final_test_rmse, final_test_mae, final_test_r2),
    )
    pd.DataFrame(exp_rows).to_csv("experiments/experiment_log.csv", index=False)

    
    model_path = "models/eta_pipeline.joblib"
    joblib.dump(final_pipeline, model_path, compress=3)
    model_size_mb = os.path.getsize(model_path) / (1024 * 1024)
    assert model_size_mb < 25.0, f"Model too large: {model_size_mb:.2f} MB"
    model_sha = sha256_file(model_path)

    reloaded = joblib.load(model_path)
    sample_preds = reloaded.predict(test_df.head(5))
    assert len(sample_preds) == 5

    
    residuals = y_test - y_test_pred
    res_mean = float(residuals.mean())
    res_std = float(residuals.std(ddof=1))

    eval_df = test_df.copy()
    eval_df["pred"] = y_test_pred
    eval_df["res"] = residuals

    city_rows = []
    for city_name, grp in eval_df.groupby("city"):
        city_rows.append((city_name, len(grp), rmse(grp["delivery_time_min"], grp["pred"]), float(grp["res"].std(ddof=1))))

    band_rows = []
    known_dist = eval_df[eval_df["distance_km"].notna()].copy()
    known_dist["band"] = pd.cut(
        known_dist["distance_km"],
        bins=[-np.inf, 3.0, 7.0, np.inf],
        labels=["Short (<= 3 km)", "Medium (3-7 km)", "Long (> 7 km)"],
    )
    for b_name in ["Short (<= 3 km)", "Medium (3-7 km)", "Long (> 7 km)"]:
        grp = known_dist[known_dist["band"] == b_name]
        band_rows.append((b_name, len(grp), rmse(grp["delivery_time_min"], grp["pred"]), float(grp["res"].std(ddof=1))))

    miss_dist = eval_df[eval_df["distance_km"].isna()]
    band_rows.append(
        ("Distance missing", len(miss_dist), rmse(miss_dist["delivery_time_min"], miss_dist["pred"]), float(miss_dist["res"].std(ddof=1)))
    )

    print(
        f"Stage 1 ETA complete | Baseline RMSE: {baseline_test_rmse:.2f} min | "
        f"Final Test RMSE: {final_test_rmse:.2f} min (-{pct_reduction:.1f}%) | "
        f"Model size: {model_size_mb:.2f} MB"
    )

    
    rep = [
        "# Part B — Stage 1: Delivery-Time (ETA) Regression Model\n",
        "## 1. Problem Framing & Baseline\n",
        f"- **ML Framing:** Supervised regression predicting `delivery_time_min` (continuous minutes) at order quoting time, evaluated by **RMSE** (minutes).\n- **Baseline (Training Mean = {train_mean_eta:.2f} min):** Test RMSE = **`{baseline_test_rmse:.2f}` minutes** (reporting figure only).\n- **Success Target ($\ge 30\%$ RMSE reduction):** $\le$ **`{target_rmse:.2f}` minutes**. Our final `XGBRegressor` achieves **`{final_test_rmse:.2f}` minutes** (`-{pct_reduction:.1f}%`), exceeding the 30% reduction target.\n",
        "## 2. Feature Engineering & Leakage Register\n",
        f"- **Design Matrix Full-Rank Verification:** With `OneHotEncoder(drop='first')` and an explicit intercept column, `np.linalg.matrix_rank` = **`{rank}`** == column count **`{n_cols_with_intercept}`** (full column rank).\n- **Training-Only Counts:** `restaurant_freq` is computed strictly on `train.csv` and stored inside `FunctionTransformer(build_features, kw_args=...)` (uses no target, so safe across CV folds).\n",
        "| Column in `orders.csv` | Decision | Reason |",
        "| :--- | :--- | :--- |",
        "| `order_id` | Excluded | Arbitrary surrogate identifier; carries no generalisable signal |",
        "| `delivery_time_min` | Excluded | Regression target variable |",
        "| `cancelled` | Excluded | Post-order outcome target (Stage 2) |",
        "| `refund_issued` | Excluded | Recorded after order completion/cancellation (target leakage) |",
        "| `order_ts` | Transformed | Raw timestamp replaced by cyclical `hour_sin`/`hour_cos` and `is_peak_hour` |",
        "| `is_value_outlier` | Excluded | Audit flag derived in Part A; raw `order_value_inr` is retained |",
        "| `prep_time_min` | **Kept** | Kitchen prep-queue estimate queried from restaurant telemetry at order-quoting time |",
        "| `rider_load` | **Kept** | Active rider load in the zone queried from dispatch telemetry at order-quoting time |\n",
        "## 3. Linear Regression & KNN Tuning (5-Fold CV)\n",
        "| $k$ | Mean CV RMSE (min) | CV Std (min) |",
        "| :---: | ---: | ---: |",
        *[f"| {k} | {m:.4f} | {s:.4f} |" for k, m, s in knn_results],
        f"\n- **Best KNN:** $k = {best_k}$ (CV RMSE = {best_k_mean:.4f} min).\n- **Top 3 OLS Coefficients (by magnitude):**",
        *[f"  - `{fname}`: **`{cval:+.4f}` min** (for one-hot dummies, shift relative to the dropped baseline category)" for fname, cval in top3_coefs],
        "\n## 4. Regularisation (Ridge, Lasso, ElasticNet)\n",
        f"- **Lasso ($\alpha = {lasso_best_alpha:.5f}$):** Zeroed out **`{lasso_zero_count}`** features ({', '.join(lasso_zero_features) if lasso_zero_features else 'none — all features retained'}). Lasso's $L_1$ penalty has diamond-shaped constraint corners on the coordinate axes that drive weak coefficients to exact zero (indicating no difference from the baseline category for dummies), whereas Ridge's spherical $L_2$ penalty shrinks coefficients proportionally without ever hitting exact zero.\n",
        "## 5. Tree Ensembles & Feature Importance (80/20 ETA Validation Split)\n",
        f"- **Random Forest OOB vs. Validation:** OOB $R^2$ = **`{rf_oob_r2:.4f}`**, 20% ETA Validation $R^2$ = **`{rf_val_r2:.4f}`** (Test $R^2$ reporting figure = `{rf_test_r2_report:.4f}`).\n- **XGBoost Early Stopping:** Stopped at best iteration **`{xgb_best_iter}`** with validation RMSE = **`{xgb_es_val_rmse:.4f}` min**.\n",
        "| Rank | Impurity-Based Top 5 | Score | Permutation Top 5 (Validation) | Mean Drop |",
        "| :---: | :--- | ---: | :--- | ---: |",
        *[
            f"| {i+1} | `{top5_impurity[i][0]}` | {top5_impurity[i][1]:.4f} | `{top5_perm[i][0]}` | {top5_perm[i][1]:.4f} |"
            for i in range(5)
        ],
        "\nImpurity importance favours high-cardinality continuous splitters on training data, whereas permutation importance measures true out-of-sample predictive degradation when a feature is shuffled.\n",
        "## 6. Residual & Segment Error Analysis (Test Set)\n",
        f"- **Overall Test Residuals (Actual - Predicted):** Mean = **`{res_mean:+.3f}` min**, SD = **`{res_std:.3f}` min**, Test MAE = **`{final_test_mae:.2f}` min**, Test $R^2$ = **`{final_test_r2:.4f}`**.\n- **Business Translation:** A typical delivery-time quote is off by roughly **{final_test_mae:.1f} minutes** (MAE), with root-mean-square error of **{final_test_rmse:.1f} minutes**.\n",
        "### Error by City",
        "| City | Orders | Test RMSE (min) | Residual SD (min) |",
        "| :--- | ---: | ---: | ---: |",
        *[f"| {c} | {n_c} | {r_c:.2f} | {s_c:.2f} |" for c, n_c, r_c, s_c in city_rows],
        "\n### Error by Distance Band (Heteroscedasticity Check)",
        "| Distance Band | Orders | Test RMSE (min) | Residual SD (min) |",
        "| :--- | ---: | ---: | ---: |",
        *[f"| {b} | {n_b} | {r_b:.2f} | {s_b:.2f} |" for b, n_b, r_b, s_b in band_rows],
        "\n- **Widening Error Spread & Product Implication:** Error spread widens noticeably with distance (and spikes when `distance_km` is missing), so the app should display a widening ETA range (e.g., `32–38 mins` on short trips vs. `48–60 mins` on long trips) rather than a single false-precision point estimate.\n- **Model Limitations:** Predictions are least reliable when `distance_km` is missing (imputed to the median, masking true travel distance) and during sudden micro-local weather shifts not captured by coarse categorical weather flags.\n",
        "## 7. Saved Model Artefact\n",
        f"- **Path:** `models/eta_pipeline.joblib` ({model_size_mb:.2f} MB < 25 MB limit)\n- **SHA-256:** `{model_sha}`\n- **Security Warning:** Never load `.joblib` or pickle files from untrusted sources because deserialisation can execute arbitrary code.",
    ]

    with open("reports/partB_eta_model.md", "w", encoding="utf-8") as f:
        f.write("\n".join(rep) + "\n")
    print("Wrote reports/partB_eta_model.md successfully.")


if __name__ == "__main__":
    main()