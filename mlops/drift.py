import numpy as np
import pandas as pd
from scipy.stats import ks_2samp

MONITORED_NUMERIC_COLS = [
    ("items", True),
    ("order_value_inr", True),
    ("distance_km", True),
    ("prep_time_min", True),
    ("rider_load", True),
    ("promo_used", True),
]


def classify_psi(psi: float) -> str:
    if psi < 0.10:
        return "no drift"
    if psi <= 0.20:
        return "monitor"
    return "significant drift"


def compute_numeric_psi_and_ks(ref_s: pd.Series, cur_s: pd.Series) -> dict:
    ref = ref_s.dropna().to_numpy(dtype=float)
    cur = cur_s.dropna().to_numpy(dtype=float)
    ks_stat, ks_p = ks_2samp(ref, cur)

    raw_edges = np.quantile(ref, np.linspace(0.0, 1.0, 11))
    edges = np.unique(raw_edges)
    if len(edges) <= 2:
        return {
            "bins_used": 1,
            "psi": 0.0,
            "ks_stat": float(ks_stat),
            "ks_p": float(ks_p),
            "status": "no drift",
        }

    edges[0] = -np.inf
    edges[-1] = np.inf
    ref_counts, _ = np.histogram(ref, bins=edges)
    cur_counts, _ = np.histogram(cur, bins=edges)

    ref_share = np.where(ref_counts == 0, 1e-4, ref_counts / len(ref))
    cur_share = np.where(cur_counts == 0, 1e-4, cur_counts / len(cur))
    psi = float(np.sum((cur_share - ref_share) * np.log(cur_share / ref_share)))

    return {
        "bins_used": int(len(edges) - 1),
        "psi": psi,
        "ks_stat": float(ks_stat),
        "ks_p": float(ks_p),
        "status": classify_psi(psi),
    }


def compute_weather_psi(ref_w: pd.Series, cur_w: pd.Series) -> dict:
    cats = ["clear", "rain", "heavy_rain", "missing"]
    r_clean = ref_w.fillna("missing").astype(str)
    c_clean = cur_w.fillna("missing").astype(str)

    psi = 0.0
    for c in cats:
        r_sh = max(float((r_clean == c).mean()), 1e-4)
        c_sh = max(float((c_clean == c).mean()), 1e-4)
        psi += (c_sh - r_sh) * np.log(c_sh / r_sh)

    return {
        "bins_used": 4,
        "psi": float(psi),
        "ks_stat": None,
        "ks_p": None,
        "status": classify_psi(float(psi)),
    }


def make_shifted_test(test_df: pd.DataFrame, seed: int = 42) -> pd.DataFrame:
    shifted = test_df.copy()
    shifted["distance_km"] = shifted["distance_km"] + 4.0

    rng = np.random.default_rng(seed)
    n_total = len(shifted)
    target_heavy = int(round(0.25 * n_total))
    is_heavy = (shifted["weather"].fillna("missing") == "heavy_rain").to_numpy()
    current_heavy = int(is_heavy.sum())
    n_to_flip = max(0, target_heavy - current_heavy)

    non_heavy_idx = np.where(~is_heavy)[0]
    chosen = rng.choice(non_heavy_idx, size=n_to_flip, replace=False)
    shifted.iloc[chosen, shifted.columns.get_loc("weather")] = "heavy_rain"
    return shifted


def run_drift_audit(ref_df: pd.DataFrame, cur_df: pd.DataFrame) -> list[dict]:
    rows = []
    for col, is_model_feat in MONITORED_NUMERIC_COLS:
        res = compute_numeric_psi_and_ks(ref_df[col], cur_df[col])
        rows.append({"feature": col, "is_model_feature": is_model_feat, **res})
    w_res = compute_weather_psi(ref_df["weather"], cur_df["weather"])
    rows.append({"feature": "weather (4 categories)", "is_model_feature": True, **w_res})
    return rows