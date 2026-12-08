import numpy as np
import pandas as pd
from typing import List, Tuple, Dict, Any

MISSING_COLS = ["distance_km", "prep_time_min", "rider_load", "weather"]
NUMERIC_IMPUTE_COLS = ["distance_km", "prep_time_min", "rider_load"]

def count_missing_cells(df: pd.DataFrame) -> int:
    """Count total missing cells across the four target columns."""
    return int(df[MISSING_COLS].isna().sum().sum())

def load_raw_orders(path: str="data/orders.csv") -> pd.DataFrame:
    """Load raw orders preserving literal 'NA' strings while keeping empty cells as NaN."""
    df = pd.read_csv(path, keep_default_na=False, na_values=[""])
    for col in ["items", "distance_km", "prep_time_min", "rider_load", "delivery_time_min", "cancelled", "promo_used", "refund_issued"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    return df

def clean_orders(df: pd.DataFrame) -> Tuple[pd.DataFrame, List[Dict[str, Any]]]:
    """Apply the four required cleaning steps in order and record step-by-step audit counts."""
    audit_log: List[Dict[str, Any]] = [
        {
            "step": "Raw loaded",
            "rows": int(len(df)),
            "missing_cells": count_missing_cells(df),
            "notes": "Loaded with keep_default_na=False, na_values=['']",
        }
    ]
    cleaned = df.copy()

    cleaned = cleaned.drop_duplicates(keep="first").reset_index(drop=True)
    audit_log.append(
        {
            "step": "Cleaning step 1: Deduplicate",
            "rows": int(len(cleaned)),
            "missing_cells": count_missing_cells(cleaned),
            "notes": "Removed exact duplicate rows (keep='first')",
        }
    )

    cleaned["city"] = (
        cleaned["city"]
        .astype(str)
        .str.strip()
        .str.title()
        .replace({"Bangalore": "Bengaluru"})
    )
    cleaned["weather"] = cleaned["weather"].astype(str).str.strip()
    cleaned.loc[cleaned["weather"] == "NA", "weather"] = np.nan
    cleaned["payment_mode"] = cleaned["payment_mode"].astype(str).str.strip().str.lower()

    audit_log.append(
        {
            "step": "Cleaning step 2: Standardise strings & NA",
            "rows": int(len(cleaned)),
            "missing_cells": count_missing_cells(cleaned),
            "notes": "Trimmed strings, title-cased city, mapped Bangalore->Bengaluru, converted 'NA' weather to NaN",
        }
    )

    cleaned["order_value_inr"] = (
        cleaned["order_value_inr"]
        .astype(str)
        .str.replace("INR", "", regex=False)
        .str.replace(",", "", regex=False)
        .str.strip()
        .astype(float)
    )

    ts_raw = cleaned["order_ts"].astype(str).str.strip()
    has_slash = ts_raw.str.contains("/", regex=False)
    parsed_ts = pd.Series(pd.NaT, index=cleaned.index, dtype="datetime64[ns]")
    parsed_ts.loc[~has_slash] = pd.to_datetime(ts_raw.loc[~has_slash], format="%Y-%m-%d %H:%M")
    parsed_ts.loc[has_slash] = pd.to_datetime(ts_raw.loc[has_slash], format="%d/%m/%Y %H:%M")
    cleaned["order_ts"] = parsed_ts

    audit_log.append(
        {
            "step": "Cleaning step 3: Correct types",
            "rows": int(len(cleaned)),
            "missing_cells": count_missing_cells(cleaned),
            "notes": "Parsed order_value_inr to float and order_ts with explicit %Y-%m-%d and %d/%m/%Y formats",
        }
    )

    valid_items = cleaned["items"] >= 1
    valid_dist = cleaned["distance_km"].isna() | (cleaned["distance_km"] > 0)
    cleaned = cleaned.loc[valid_items & valid_dist].reset_index(drop=True)

    audit_log.append(
        {
            "step": "Cleaning step 4: Remove impossible values",
            "rows": int(len(cleaned)),
            "missing_cells": count_missing_cells(cleaned),
            "notes": "Dropped rows with items == 0 or distance_km <= 0",
        }
    )

    return cleaned, audit_log

def flag_outliers(
    train: pd.DataFrame, test: pd.DataFrame
) -> Tuple[pd.DataFrame, pd.DataFrame, Dict[str, Any]]:
    """Compute IQR fences for order_value_inr on train only and add is_value_outlier to both."""
    train_out = train.copy()
    test_out = test.copy()

    q1 = float(train_out["order_value_inr"].quantile(0.25))
    q3 = float(train_out["order_value_inr"].quantile(0.75))
    iqr = q3 - q1
    lower_fence = q1 - 1.5 * iqr
    upper_fence = q3 + 1.5 * iqr

    train_out["is_value_outlier"] = (
        (train_out["order_value_inr"] < lower_fence) | (train_out["order_value_inr"] > upper_fence)
    ).astype(int)
    test_out["is_value_outlier"] = (
        (test_out["order_value_inr"] < lower_fence) | (test_out["order_value_inr"] > upper_fence)
    ).astype(int)

    stats = {
        "q1": q1,
        "q3": q3,
        "iqr": iqr,
        "lower_fence": lower_fence,
        "upper_fence": upper_fence,
        "train_flagged": int(train_out["is_value_outlier"].sum()),
        "test_flagged": int(test_out["is_value_outlier"].sum()),
    }
    return train_out, test_out, stats

def impute_train_test(
    train: pd.DataFrame, test: pd.DataFrame
) -> Tuple[pd.DataFrame, pd.DataFrame, Dict[str, Any]]:
    """Impute numeric medians and weather mode learned strictly from train."""
    train_imp = train.copy()
    test_imp = test.copy()

    learned_params: Dict[str, Any] = {}
    for col in NUMERIC_IMPUTE_COLS:
        med = float(train_imp[col].median())
        learned_params[f"{col}_median"] = med
        train_imp[col] = train_imp[col].fillna(med)
        test_imp[col] = test_imp[col].fillna(med)

    weather_mode = str(train_imp["weather"].mode(dropna=True).iloc[0])
    learned_params["weather_mode"] = weather_mode
    train_imp["weather"] = train_imp["weather"].fillna(weather_mode)
    test_imp["weather"] = test_imp["weather"].fillna(weather_mode)

    assert int(train_imp.isna().sum().sum()) == 0, "Imputed train set still contains missing values!"
    assert int(test_imp.isna().sum().sum()) == 0, "Imputed test set still contains missing values!"

    return train_imp, test_imp, learned_params
