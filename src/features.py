import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

NUMERIC_FEATURES = [
    "items",
    "order_value_inr",
    "distance_km",
    "prep_time_min",
    "rider_load",
    "promo_used",
    "rating",
    "avg_prep_min",
    "price_tier",
    "hour_sin",
    "hour_cos",
    "is_peak_hour",
    "restaurant_freq",
    "dist_x_rain",
]

CATEGORICAL_FEATURES = [
    "city",
    "weather",
    "payment_mode",
    "cuisine",
    "distance_band",
]


def build_features(
    df: pd.DataFrame,
    freq_counts: dict | None = None,
    restaurants_path: str = "data/restaurants.csv",
) -> pd.DataFrame:
    """
    Leak-free feature engineering shared identically across training and serving.
    """
    out = df.copy()
    freq_counts = freq_counts or {}

    
    rest_cols = ["cuisine", "rating", "avg_prep_min", "price_tier"]
    if not all(c in out.columns for c in rest_cols):
        rest = pd.read_csv(restaurants_path)[["restaurant_id"] + rest_cols]
        out = out.merge(rest, on="restaurant_id", how="left")

   
    ts = pd.to_datetime(out["order_ts"])
    hour = ts.dt.hour
    out["is_peak_hour"] = ((hour >= 19) & (hour <= 21)).astype(int)

    
    out["hour_sin"] = np.sin(2.0 * np.pi * hour / 24.0)
    out["hour_cos"] = np.cos(2.0 * np.pi * hour / 24.0)

    
    out["restaurant_freq"] = (
        out["restaurant_id"].map(freq_counts).fillna(0).astype(float)
    )

    
    is_rain = out["weather"].isin(["rain", "heavy_rain"]).astype(float)
    out["dist_x_rain"] = out["distance_km"].fillna(0.0) * is_rain

    out["distance_band"] = pd.cut(
        out["distance_km"],
        bins=[-np.inf, 3.0, 7.0, np.inf],
        labels=["short", "medium", "long"],
    ).astype(object)
    out["distance_band"] = out["distance_band"].fillna("missing")

    return out[NUMERIC_FEATURES + CATEGORICAL_FEATURES]


def make_preprocessor(drop_first: bool = True) -> ColumnTransformer:
    """
    Builds ColumnTransformer: median imputation + StandardScaler for numerics,
    most_frequent imputation + OneHotEncoder for categoricals.
    """
    num_pipe = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    cat_pipe = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="most_frequent")),
            (
                "ohe",
                OneHotEncoder(
                    drop="first" if drop_first else None,
                    handle_unknown="ignore",
                    sparse_output=False,
                ),
            ),
        ]
    )
    return ColumnTransformer(
        transformers=[
            ("num", num_pipe, NUMERIC_FEATURES),
            ("cat", cat_pipe, CATEGORICAL_FEATURES),
        ]
    )


def make_feature_step(freq_counts: dict) -> FunctionTransformer:
    return FunctionTransformer(
        build_features, kw_args={"freq_counts": freq_counts}, validate=False
    )