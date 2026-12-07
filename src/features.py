from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import ElasticNet, Lasso, LinearRegression, Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_RESTAURANTS_PATH = PROJECT_ROOT / "data" / "restaurants.csv"
TARGET_COL = "delivery_time_min"

EXCLUDED_RAW_ORDER_COLS: dict[str, str] = {
    "order_id": "Identifier column; no predictive signal across unseen orders.",
    "customer_id": "Entity identifier; excluded to avoid ID memorization and keep serving features generalizable.",
    "order_ts": "Raw timestamp string/datetime; decomposed into hour, is_peak_hour, hour_sin, and hour_cos.",
    "prep_time_min": "Excluded: actual realized kitchen prep time is not known upfront when showing initial ETA (restaurant avg_prep_min is used instead).",
    "delivery_time_min": "Regression target for Stage 1 ETA prediction.",
    "cancelled": "Post-outcome / target-adjacent variable; not known at ETA estimation time.",
    "refund_issued": "Post-outcome leaky variable; reflects post-fulfillment/cancellation events.",
}


def compute_restaurant_freq_counts(train_df: pd.DataFrame) -> dict[Any, int]:
    """Compute {restaurant_id: training_order_count} once from train (no target used)."""
    if "restaurant_id" not in train_df.columns:
        return {}
    counts = train_df["restaurant_id"].value_counts(dropna=False)
    return {k: int(v) for k, v in counts.items()}


def build_features(df: pd.DataFrame, freq_counts: dict[Any, int] | None = None) -> pd.DataFrame:
    """Create ETA features from order rows + restaurants lookup + training freq_counts."""
    out = df.copy()
    counts = freq_counts if freq_counts is not None else {}

    # (a) Join restaurants.csv
    if DEFAULT_RESTAURANTS_PATH.exists():
        rest_df = pd.read_csv(DEFAULT_RESTAURANTS_PATH)
        overlap = [c for c in rest_df.columns if c != "restaurant_id" and c in out.columns]
        if overlap:
            rest_df = rest_df.drop(columns=overlap)
        if "restaurant_id" in out.columns:
            out = out.merge(rest_df, on="restaurant_id", how="left")

    # (b) Extract hour and peak-hour flag (19 to 21 inclusive) from order_ts
    if "order_ts" in out.columns:
        ts = pd.to_datetime(out["order_ts"], errors="coerce")
        hour = ts.dt.hour.fillna(12).astype(int)
    elif "hour" in out.columns:
        hour = out["hour"].fillna(12).astype(int)
    else:
        hour = pd.Series(12, index=out.index, dtype=int)

    out["hour"] = hour
    out["is_peak_hour"] = out["hour"].between(19, 21, inclusive="both").astype(int)

    # (c) Cyclical sine and cosine encoding of hour
    angle = 2.0 * np.pi * out["hour"].astype(float) / 24.0
    out["hour_sin"] = np.sin(angle)
    out["hour_cos"] = np.cos(angle)

    # (d) Frequency-encode restaurant_id using training-set counts (unseen -> 0)
    if "restaurant_id" in out.columns:
        out["restaurant_freq"] = out["restaurant_id"].map(counts).fillna(0).astype(int)
    else:
        out["restaurant_freq"] = 0

    # (e) Interaction feature (distance_km * wet weather indicator) and binned feature
    if "distance_km" in out.columns:
        dist = pd.to_numeric(out["distance_km"], errors="coerce")
        if "weather" in out.columns:
            is_wet = (
                out["weather"]
                .astype(str)
                .str.strip()
                .str.lower()
                .isin({"rain", "heavy_rain"})
                .astype(float)
            )
        else:
            is_wet = pd.Series(0.0, index=out.index, dtype=float)
        out["distance_x_wet_weather"] = dist * is_wet
        out["distance_bin"] = pd.cut(
            dist,
            bins=[-np.inf, 2.0, 5.0, 10.0, np.inf],
            labels=["0_2km", "2_5km", "5_10km", "10km_plus"],
        ).astype(str)

    drop_cols = [
        c
        for c in [
            "order_id",
            "customer_id",
            "restaurant_id",
            "order_ts",
            "prep_time_min",
            "delivery_time_min",
            "cancelled",
            "refund_issued",
            "is_value_outlier",
        ]
        if c in out.columns
    ]
    return out.drop(columns=drop_cols)


def make_feature_transformer(freq_counts: dict[Any, int]) -> FunctionTransformer:
    """Wrap build_features so training frequency counts travel inside pickled pipelines."""
    return FunctionTransformer(
        build_features,
        kw_args={"freq_counts": freq_counts},
        validate=False,
    )


def build_preprocessor(
    engineered_train_df: pd.DataFrame,
    drop_first_ohe: bool = False,
) -> ColumnTransformer:
    """Build ColumnTransformer for numeric imputation+scaling and categorical one-hot encoding."""
    feature_df = engineered_train_df.drop(columns=[TARGET_COL], errors="ignore")
    cat_cols = feature_df.select_dtypes(include=["object", "category", "string", "bool"]).columns.tolist()
    num_cols = [c for c in feature_df.columns if c not in cat_cols]

    num_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    cat_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            (
                "ohe",
                OneHotEncoder(
                    drop="first" if drop_first_ohe else None,
                    handle_unknown="ignore",
                    sparse_output=False,
                ),
            ),
        ]
    )

    return ColumnTransformer(
        transformers=[
            ("num", num_pipe, num_cols),
            ("cat", cat_pipe, cat_cols),
        ],
        remainder="drop",
    )


def verify_linear_design_matrix_rank(
    preprocessor: ColumnTransformer,
    engineered_train_df: pd.DataFrame,
) -> tuple[int, int, bool]:
    """Fit preprocessor on training features and compare intercept-augmented rank to X.shape[1] + 1."""
    X_train = engineered_train_df.drop(columns=[TARGET_COL], errors="ignore")
    X_transformed = preprocessor.fit_transform(X_train)
    X_dense = (
        X_transformed.toarray()
        if hasattr(X_transformed, "toarray")
        else np.asarray(X_transformed, dtype=float)
    )
    X_with_intercept = np.column_stack([np.ones(len(X_dense), dtype=float), X_dense])
    rank = int(np.linalg.matrix_rank(X_with_intercept))
    expected_rank = int(X_dense.shape[1] + 1)
    return rank, expected_rank, rank == expected_rank


def is_linear_model(estimator: Any) -> bool:
    """Check whether an estimator belongs to the linear family."""
    return isinstance(estimator, (LinearRegression, Ridge, Lasso, ElasticNet))


from sklearn.pipeline import Pipeline


def build_eta_pipeline(
    estimator: Any,
    freq_counts: dict[Any, int],
    engineered_sample_df: pd.DataFrame,
    drop_first_ohe: bool = False,
) -> Pipeline:
    """Build end-to-end Pipeline: build_features -> ColumnTransformer -> estimator."""
    feat_step = make_feature_transformer(freq_counts)
    preprocessor = build_preprocessor(engineered_sample_df, drop_first_ohe=drop_first_ohe)
    return Pipeline(
        steps=[
            ("features", feat_step),
            ("preprocess", preprocessor),
            ("model", estimator),
        ]
    )


def get_feature_names_and_baselines(
    preprocessor: ColumnTransformer,
) -> tuple[list[str], dict[str, str]]:
    """Extract output feature names and dropped baseline categories (when drop='first')."""
    feature_names: list[str] = []
    baselines: dict[str, str] = {}

    num_cols = list(preprocessor.transformers_[0][2])
    feature_names.extend(num_cols)

    cat_cols = list(preprocessor.transformers_[1][2])
    cat_pipe = preprocessor.named_transformers_["cat"]
    ohe: OneHotEncoder = cat_pipe.named_steps["ohe"]

    for col_idx, col_name in enumerate(cat_cols):
        cats = list(ohe.categories_[col_idx])
        if ohe.drop == "first" and len(cats) > 0:
            baselines[col_name] = str(cats[0])
            kept_cats = cats[1:]
        else:
            kept_cats = cats
        for cat_val in kept_cats:
            feature_names.append(f"{col_name}={cat_val}")

    return feature_names, baselines

from sklearn.model_selection import train_test_split


def get_eta_validation_split(
    train_df: pd.DataFrame,
    test_size: float = 0.2,
    random_state: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Define the shared 80/20 ETA train/validation split once from train_df."""
    sub_train_df, val_df = train_test_split(
        train_df,
        test_size=test_size,
        random_state=random_state,
        shuffle=True,
    )
    return sub_train_df.reset_index(drop=True), val_df.reset_index(drop=True)
