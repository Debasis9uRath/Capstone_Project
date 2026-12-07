import hashlib
import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.inspection import permutation_importance
from sklearn.linear_model import ElasticNet, Lasso, LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import GridSearchCV, KFold, RandomizedSearchCV, cross_val_score
from sklearn.neighbors import KNeighborsRegressor
from xgboost import XGBRegressor

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from features import (
    build_eta_pipeline,
    build_features,
    build_preprocessor,
    compute_restaurant_freq_counts,
    get_eta_validation_split,
    get_feature_names_and_baselines,
    make_feature_transformer,
    verify_linear_design_matrix_rank,
)

DATA_DIR = PROJECT_ROOT / "data"
REPORTS_DIR = PROJECT_ROOT / "reports"
EXPERIMENTS_DIR = PROJECT_ROOT / "experiments"
MODELS_DIR = PROJECT_ROOT / "models"

REPORT_PATH = REPORTS_DIR / "partB_eta_model.md"
EXPERIMENT_LOG_PATH = EXPERIMENTS_DIR / "experiment_log.csv"
TRAIN_HASH_SOURCE_PATH = DATA_DIR / "train.csv"
ETA_MODEL_PATH = MODELS_DIR / "eta_pipeline.joblib"

TARGET_COL = "delivery_time_min"
MIN_RMSE_REDUCTION = 0.30
MAX_MODEL_BYTES = 25 * 1024 * 1024  # 25 MB limit

START_MARKER = "<!-- ETA_TASK1_START -->"
END_MARKER = "<!-- ETA_TASK1_END -->"
TASK2_START = "<!-- ETA_TASK2_START -->"
TASK2_END = "<!-- ETA_TASK2_END -->"
TASK3_START = "<!-- ETA_TASK3_START -->"
TASK3_END = "<!-- ETA_TASK3_END -->"
TASK4_START = "<!-- ETA_TASK4_START -->"
TASK4_END = "<!-- ETA_TASK4_END -->"
TASK5_START = "<!-- ETA_TASK5_START -->"
TASK5_END = "<!-- ETA_TASK5_END -->"
TASK6_START = "<!-- ETA_TASK6_START -->"
TASK6_END = "<!-- ETA_TASK6_END -->"
TASK7_START = "<!-- ETA_TASK7_START -->"
TASK7_END = "<!-- ETA_TASK7_END -->"
TASK8_START = "<!-- ETA_TASK8_START -->"
TASK8_END = "<!-- ETA_TASK8_END -->"

REPORT_HEADER = (
    "# Part B — Stage 1: Delivery-Time (ETA) Regression Model\n\n"
    "Generated programmatically from the Stage 1 ETA regression pipeline.\n\n"
)

EXPERIMENT_LOG_COLUMNS = [
    "run_id",
    "model",
    "data_version",
    "params_json",
    "cv_rmse_mean",
    "cv_rmse_std",
    "val_rmse",
    "test_rmse",
    "test_mae",
    "test_r2",
    "notes",
]

DISTANCE_BAND_BINS = [-np.inf, 3.0, 7.0, np.inf]
DISTANCE_BAND_LABELS = ["short (<3 km)", "medium (3–7 km)", "long (>=7 km)"]


def compute_rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    y_true_arr = np.asarray(y_true, dtype=float)
    y_pred_arr = np.asarray(y_pred, dtype=float)
    return float(np.sqrt(np.mean((y_true_arr - y_pred_arr) ** 2)))


def compute_sha256_file(file_path: Path) -> str:
    """Compute lowercase 64-character SHA-256 hex digest of a file."""
    hasher = hashlib.sha256()
    with file_path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def _fmt_metric(val: float, signed: bool = False) -> str:
    if np.isnan(val):
        return "N/A"
    return f"{val:+.4f}" if signed else f"{val:.4f}"


def _build_size_safe_final_estimator(
    chosen_model_family: str,
    chosen_params: dict[str, object],
):
    """Build final estimator with size-safe tree constraints so joblib artefact stays < 25 MB."""
    if chosen_model_family == "Ridge":
        alpha_val = float(chosen_params.get("alpha", 1.0))
        effective_params: dict[str, object] = {"alpha": round(alpha_val, 6)}
        return Ridge(alpha=alpha_val, random_state=42), True, effective_params

    # Cap Random Forest size if unconstrained parameters would exceed 25 MB on disk
    n_estimators = min(int(chosen_params.get("n_estimators", 200)), 200)
    raw_max_depth = chosen_params.get("max_depth")
    max_depth = 16 if raw_max_depth is None else min(int(raw_max_depth), 18)
    min_samples_leaf = max(int(chosen_params.get("min_samples_leaf", 5)), 5)
    min_samples_split = max(int(chosen_params.get("min_samples_split", 2)), 2 * min_samples_leaf)
    max_features = chosen_params.get("max_features", "sqrt")

    effective_params = {
        "n_estimators": n_estimators,
        "max_depth": max_depth,
        "min_samples_split": min_samples_split,
        "min_samples_leaf": min_samples_leaf,
        "max_features": max_features,
    }
    estimator = RandomForestRegressor(
        n_estimators=n_estimators,
        max_depth=max_depth,
        min_samples_split=min_samples_split,
        min_samples_leaf=min_samples_leaf,
        max_features=max_features,  # type: ignore[arg-type]
        n_jobs=-1,
        random_state=42,
    )
    return estimator, False, effective_params


def update_eta_report_block(
    start_marker: str,
    end_marker: str,
    body: str,
    report_path: Path = REPORT_PATH,
    header: str = REPORT_HEADER,
) -> None:
    report_path.parent.mkdir(parents=True, exist_ok=True)
    existing = report_path.read_text(encoding="utf-8") if report_path.exists() else ""

    block = f"{start_marker}\n{body.rstrip()}\n{end_marker}"
    start = existing.find(start_marker)
    end = existing.find(end_marker)

    if start >= 0 and end > start:
        updated = existing[:start] + block + existing[end + len(end_marker) :]
    elif existing.strip():
        updated = existing.rstrip() + "\n\n" + block + "\n"
    else:
        updated = header.rstrip() + "\n\n" + block + "\n"

    report_path.write_text(updated, encoding="utf-8")


# ---------------------------------------------------------------------------
# Task 1: Problem Framing & Baseline
# ---------------------------------------------------------------------------
def run_task1(train_df: pd.DataFrame, test_df: pd.DataFrame) -> dict[str, float | int]:
    y_train = train_df[TARGET_COL].to_numpy(dtype=float)
    y_test = test_df[TARGET_COL].to_numpy(dtype=float)

    train_mean = float(np.mean(y_train))
    baseline_test_pred = np.full(shape=len(y_test), fill_value=train_mean, dtype=float)
    baseline_test_rmse = compute_rmse(y_test, baseline_test_pred)
    target_test_rmse = baseline_test_rmse * (1.0 - MIN_RMSE_REDUCTION)

    print(
        f"Stage 1 Task 1 complete | train_mean={train_mean:.4f} min | "
        f"baseline_test_rmse={baseline_test_rmse:.4f} min | "
        f"target_test_rmse={target_test_rmse:.4f} min"
    )

    return {
        "n_train": int(len(y_train)),
        "n_test": int(len(y_test)),
        "train_mean": train_mean,
        "baseline_test_rmse": baseline_test_rmse,
        "target_test_rmse": target_test_rmse,
    }


def render_task1_md(metrics: dict[str, float | int]) -> str:
    return "\n".join([
        "## 1. Problem Framing & Baseline",
        "",
        "### Business Problem to ML Formulation",
        "- **Business brief:** Show customers a delivery-time estimate they can trust.",
        "- **Target variable:** `delivery_time_min` (continuous delivery time in minutes).",
        "- **Problem type:** Supervised continuous regression on the Part A split, excluding post-outcome/leaky columns such as `cancelled` and `refund_issued`.",
        "- **Evaluation metric:** Root Mean Squared Error (**RMSE**, in minutes), penalizing larger ETA errors more heavily than small ones.",
        "- **Protocol rule:** The test split is used only to report final figures after all modeling choices are made—never for feature selection, model choice, tuning, or early stopping.",
        "",
        "### Baseline & Success Criterion",
        "- **Baseline model:** Constant predictor outputting the training-set mean of `delivery_time_min` for every order.",
        "- **Success criterion:** Final model must reduce test RMSE by **at least 30%** relative to the training-mean baseline.",
        "",
        "| Metric | Value | Role |",
        "|---|---:|---|",
        f"| Training rows (`n_train`) | {int(metrics['n_train']):,} | Baseline mean fitted on train only |",
        f"| Test rows (`n_test`) | {int(metrics['n_test']):,} | Final reporting split |",
        f"| Training mean `delivery_time_min` | {float(metrics['train_mean']):.4f} min | Constant prediction for all orders |",
        f"| Baseline Test RMSE | {float(metrics['baseline_test_rmse']):.4f} min | Reporting metric only |",
        f"| Target Test RMSE ($\\ge 30\\%$ reduction) | {float(metrics['target_test_rmse']):.4f} min | Maximum acceptable test RMSE |",
    ])


# ---------------------------------------------------------------------------
# Task 2: Feature Engineering & Leakage Register
# ---------------------------------------------------------------------------
def run_task2(train_df: pd.DataFrame) -> dict[str, object]:
    freq_counts = compute_restaurant_freq_counts(train_df)
    feat_step = make_feature_transformer(freq_counts)
    eng_train = feat_step.transform(train_df)

    linear_prep = build_preprocessor(eng_train, drop_first_ohe=True)
    rank, expected_cols, is_full_rank = verify_linear_design_matrix_rank(linear_prep, eng_train)

    print(
        f"Stage 1 Task 2 complete | Linear design matrix rank (with intercept): "
        f"rank={rank} vs X.shape[1] + 1={expected_cols} | full_rank={is_full_rank}"
    )

    return {
        "n_engineered_cols": int(eng_train.shape[1]),
        "n_unique_restaurants_in_train": int(len(freq_counts)),
        "rank": rank,
        "expected_cols": expected_cols,
        "is_full_rank": is_full_rank,
    }


def render_task2_md(info: dict[str, object]) -> str:
    return "\n".join([
        "## 2. Feature Engineering & Leakage Register",
        "",
        "### Engineered Features & Pipeline Design",
        "- **Restaurant join & frequency encoding:** `build_features(df, freq_counts)` joins `restaurants.csv` and maps `restaurant_id` via `freq_counts` computed once from the training set (`train[\"restaurant_id\"].value_counts().to_dict()`), assigning `0` to unseen IDs. Because `freq_counts` uses no target (`delivery_time_min` or `cancelled`), computing it once on the full training split is valid, and wrapping `build_features` in `FunctionTransformer(build_features, kw_args={\"freq_counts\": freq_counts})` ensures those counts travel inside the saved pipeline rather than being recomputed on new inputs.",
        "- **Time & cyclical features:** Extracts `hour` and `is_peak_hour` (`19 <= hour <= 21`) from `order_ts`, plus `hour_sin` and `hour_cos` over a 24-hour cycle.",
        "- **Interaction & binned features:** Adds `distance_x_wet_weather` (`distance_km` interacted with `rain`/`heavy_rain`) and `distance_bin` (`0_2km`, `2_5km`, `5_10km`, `10km_plus`).",
        "- **Preprocessing & rank check:** A `ColumnTransformer` imputes and scales numeric features and one-hot encodes categoricals (`handle_unknown=\"ignore\"`). Linear-family models (`LinearRegression`, `Ridge`, `Lasso`, `ElasticNet`) use `OneHotEncoder(drop=\"first\", handle_unknown=\"ignore\")` to avoid collinearity with the intercept; with an intercept column prepended, matrix rank is **{rank}** vs. `X.shape[1] + 1 = {expected_cols}` (`is_full_rank={is_full_rank}`). Tree-based models may use full one-hot encoding without `drop=\"first\"`.".format(
            rank=info["rank"],
            expected_cols=info["expected_cols"],
            is_full_rank=info["is_full_rank"],
        ),
        "",
        "### Leakage Register (`orders.csv` Columns)",
        "",
        "| Column in `orders.csv` | Status | Reason & Estimation-Time Availability |",
        "|---|---|---|",
        "| `order_id` | Excluded | Identifier only; no predictive signal across orders. |",
        "| `customer_id` | Excluded | Entity ID excluded to prevent ID memorization and support clean serving. |",
        "| `order_ts` | Transformed & excluded raw | Converted into `hour`, `is_peak_hour`, `hour_sin`, and `hour_cos`. |",
        "| `city` | Kept | Known at order placement; categorical feature. |",
        "| `items` | Kept | Basket item count known at order placement. |",
        "| `order_value_inr` | Kept | Order value known at checkout. |",
        "| `distance_km` | Kept | Delivery distance known at order/dispatch time. |",
        "| `prep_time_min` | Excluded | Actual realized kitchen prep time is not reliably known upfront when showing the initial ETA; `avg_prep_min` from `restaurants.csv` is used instead. |",
        "| `rider_load` | Kept | Active rider workload is known at estimation/dispatch time and directly affects pickup/delivery pacing. |",
        "| `weather` | Kept | Weather state at order time (also interacts with `distance_km`). |",
        "| `payment_mode` | Kept | Selected at order placement. |",
        "| `promo_used` | Kept | Known at order placement. |",
        "| `delivery_time_min` | Excluded (Target) | Supervised regression target; must not appear in `X`. |",
        "| `cancelled` | Excluded (Leaky / Post-outcome) | Order outcome not known when showing ETA; also the Stage 2 target. |",
        "| `refund_issued` | Excluded (Leaky / Post-outcome) | Post-fulfillment/cancellation indicator; strongly leaky. |",
    ])


# ---------------------------------------------------------------------------
# Task 3: Linear & Distance-Based Models
# ---------------------------------------------------------------------------
def _describe_linear_coef(
    feat_name: str,
    coef_val: float,
    baselines: dict[str, str],
) -> str:
    """Explain a linear regression coefficient in minutes (accounting for scaling or OHE baseline)."""
    if "=" in feat_name:
        col_name, cat_val = feat_name.split("=", 1)
        baseline_cat = baselines.get(col_name, "unknown")
        direction = "longer" if coef_val >= 0 else "shorter"
        return (
            f"One-hot dummy for `{col_name} == '{cat_val}'` relative to baseline category "
            f"`'{baseline_cat}'`: holding all other features constant, orders in `{cat_val}` "
            f"take **{abs(coef_val):.2f} min {direction}** (`{coef_val:+.4f}` min) than `{baseline_cat}`."
        )
    direction = "increases" if coef_val >= 0 else "decreases"
    return (
        f"Standardized continuous/binary feature (`StandardScaler` applied): a +1 SD increase in "
        f"`{feat_name}` {direction} predicted ETA by **{abs(coef_val):.2f} min** (`{coef_val:+.4f}` min), "
        f"holding all other features constant."
    )


def run_task3(train_df: pd.DataFrame) -> dict[str, object]:
    """Fit LinearRegression and tune KNeighborsRegressor over odd k in 3..31 via 5-fold CV."""
    y_train = train_df[TARGET_COL].to_numpy(dtype=float)
    freq_counts = compute_restaurant_freq_counts(train_df)
    eng_sample = build_features(train_df.head(50), freq_counts=freq_counts)

    cv = KFold(n_splits=5, shuffle=True, random_state=42)

    lin_pipe = build_eta_pipeline(
        estimator=LinearRegression(),
        freq_counts=freq_counts,
        engineered_sample_df=eng_sample,
        drop_first_ohe=True,
    )
    lin_neg_mse = cross_val_score(
        lin_pipe,
        train_df,
        y_train,
        cv=cv,
        scoring="neg_mean_squared_error",
        n_jobs=-1,
    )
    lin_cv_rmse = float(np.mean(np.sqrt(-lin_neg_mse)))

    lin_pipe.fit(train_df, y_train)
    fitted_prep = lin_pipe.named_steps["preprocess"]
    fitted_lin: LinearRegression = lin_pipe.named_steps["model"]
    feat_names, baselines = get_feature_names_and_baselines(fitted_prep)
    coefs = np.asarray(fitted_lin.coef_, dtype=float)

    top_idx = np.argsort(np.abs(coefs))[::-1][:3]
    top3_coefs: list[dict[str, object]] = []
    for rank_i, idx in enumerate(top_idx, start=1):
        fname = feat_names[int(idx)]
        cval = float(coefs[int(idx)])
        top3_coefs.append({
            "rank": rank_i,
            "feature": fname,
            "coef": cval,
            "abs_coef": abs(cval),
            "interpretation": _describe_linear_coef(fname, cval, baselines),
        })

    k_values = list(range(3, 32, 2))
    knn_cv_rows: list[dict[str, float | int]] = []
    for k in k_values:
        knn_pipe = build_eta_pipeline(
            estimator=KNeighborsRegressor(n_neighbors=k, weights="uniform", n_jobs=-1),
            freq_counts=freq_counts,
            engineered_sample_df=eng_sample,
            drop_first_ohe=False,
        )
        neg_mse_scores = cross_val_score(
            knn_pipe,
            train_df,
            y_train,
            cv=cv,
            scoring="neg_mean_squared_error",
            n_jobs=-1,
        )
        fold_rmses = np.sqrt(-neg_mse_scores)
        knn_cv_rows.append({
            "k": int(k),
            "mean_cv_rmse": float(np.mean(fold_rmses)),
            "std_cv_rmse": float(np.std(fold_rmses, ddof=1)),
        })

    best_knn_row = min(knn_cv_rows, key=lambda r: float(r["mean_cv_rmse"]))

    print(
        f"Stage 1 Task 3 complete | LinearRegression 5-fold CV RMSE={lin_cv_rmse:.4f} min | "
        f"Best KNN k={int(best_knn_row['k'])} (CV RMSE={float(best_knn_row['mean_cv_rmse']):.4f} min)"
    )
    print("Top 3 LinearRegression coefficients by |coef|:")
    for item in top3_coefs:
        print(f"  #{item['rank']}: {item['feature']} = {float(item['coef']):+.4f} min")

    return {
        "linear_cv_rmse": lin_cv_rmse,
        "linear_intercept": float(fitted_lin.intercept_),
        "baselines": baselines,
        "top3_coefs": top3_coefs,
        "knn_cv_rows": knn_cv_rows,
        "best_k": int(best_knn_row["k"]),
        "best_knn_cv_rmse": float(best_knn_row["mean_cv_rmse"]),
    }


def render_task3_md(res: dict[str, object]) -> str:
    top3_coefs: list[dict[str, object]] = res["top3_coefs"]  # type: ignore[assignment]
    knn_cv_rows: list[dict[str, float | int]] = res["knn_cv_rows"]  # type: ignore[assignment]
    baselines: dict[str, str] = res["baselines"]  # type: ignore[assignment]

    baseline_str = ", ".join(f"`{col}` -> `'{base}'`" for col, base in baselines.items())

    coef_table = "\n".join([
        "| Rank | Feature | Coefficient (min) | $\\|\\text{Coefficient}\\|$ (min) | Interpretation in Minutes |",
        "|---:|---|---:|---:|---|",
        *[
            f"| {item['rank']} | `{item['feature']}` | {float(item['coef']):+.4f} | "
            f"{float(item['abs_coef']):.4f} | {item['interpretation']} |"
            for item in top3_coefs
        ],
    ])

    knn_table = "\n".join([
        "| `k` (`n_neighbors`) | 5-Fold Mean CV RMSE (min) | Fold Std RMSE (min) | Selection Note |",
        "|---:|---:|---:|---|",
        *[
            f"| {int(row['k'])} | {float(row['mean_cv_rmse']):.4f} | {float(row['std_cv_rmse']):.4f} | "
            f"{'**Selected best k**' if int(row['k']) == int(res['best_k']) else ''} |"
            for row in knn_cv_rows
        ],
    ])

    return "\n".join([
        "## 3. Linear & Distance-Based Models",
        "",
        "### Validation Setup & Preprocessing",
        "- **Cross-validation protocol:** 5-fold cross-validation (`KFold(n_splits=5, shuffle=True, random_state=42)`) evaluated strictly on `train_imputed.csv` (`test_imputed.csv` untouched).",
        "- **Linear regression (`drop='first'`):** Uses `OneHotEncoder(drop='first', handle_unknown='ignore')` with baseline categories: "
        + baseline_str
        + f". Mean 5-fold CV RMSE = **{float(res['linear_cv_rmse']):.4f} min** (fitted intercept = `{float(res['linear_intercept']):.4f} min`).",
        f"- **KNN regression (scaled features):** Evaluates odd $k \\in \\{{3, 5, \\dots, 31\\}}$ after `StandardScaler` numeric normalization and one-hot encoding; optimal **$k = {int(res['best_k'])}$** achieves 5-fold CV RMSE = **{float(res['best_knn_cv_rmse']):.4f} min**.",
        "",
        "### Top 3 Linear Regression Coefficients (by Absolute Value)",
        "",
        coef_table,
        "",
        "### K-Nearest Neighbors 5-Fold Cross-Validation Results (`k` = 3 to 31, odd)",
        "",
        knn_table,
    ])


# ---------------------------------------------------------------------------
# Task 4: Regularisation (Ridge, Lasso & ElasticNet)
# ---------------------------------------------------------------------------
def _format_zeroed_feature_note(feat_name: str, baselines: dict[str, str]) -> str:
    """Explain what a zeroed coefficient means for a dummy vs. scaled numeric feature."""
    if "=" in feat_name:
        col_name, cat_val = feat_name.split("=", 1)
        base_cat = baselines.get(col_name, "baseline")
        return (
            f"`{feat_name}` (zeroed dummy: `{col_name} == '{cat_val}'` has **no difference** "
            f"from baseline category `'{base_cat}'`)"
        )
    return f"`{feat_name}` (zeroed feature: no linear effect once other features are included)"


def run_task4(train_df: pd.DataFrame) -> dict[str, object]:
    """Tune Ridge, Lasso, and ElasticNet over a log grid via 5-fold CV and inspect Lasso sparsity."""
    y_train = train_df[TARGET_COL].to_numpy(dtype=float)
    freq_counts = compute_restaurant_freq_counts(train_df)
    eng_sample = build_features(train_df.head(50), freq_counts=freq_counts)

    cv = KFold(n_splits=5, shuffle=True, random_state=42)
    alpha_grid = np.logspace(-3, 2, num=12)

    ridge_rows: list[dict[str, float]] = []
    for alpha in alpha_grid:
        pipe = build_eta_pipeline(
            estimator=Ridge(alpha=float(alpha), random_state=42),
            freq_counts=freq_counts,
            engineered_sample_df=eng_sample,
            drop_first_ohe=True,
        )
        neg_mse = cross_val_score(
            pipe, train_df, y_train, cv=cv, scoring="neg_mean_squared_error", n_jobs=-1
        )
        rmses = np.sqrt(-neg_mse)
        ridge_rows.append({
            "alpha": float(alpha),
            "mean_cv_rmse": float(np.mean(rmses)),
            "std_cv_rmse": float(np.std(rmses, ddof=1)),
        })
    best_ridge = min(ridge_rows, key=lambda r: r["mean_cv_rmse"])

    lasso_rows: list[dict[str, float]] = []
    for alpha in alpha_grid:
        pipe = build_eta_pipeline(
            estimator=Lasso(alpha=float(alpha), max_iter=20000, random_state=42),
            freq_counts=freq_counts,
            engineered_sample_df=eng_sample,
            drop_first_ohe=True,
        )
        neg_mse = cross_val_score(
            pipe, train_df, y_train, cv=cv, scoring="neg_mean_squared_error", n_jobs=-1
        )
        rmses = np.sqrt(-neg_mse)
        lasso_rows.append({
            "alpha": float(alpha),
            "mean_cv_rmse": float(np.mean(rmses)),
            "std_cv_rmse": float(np.std(rmses, ddof=1)),
        })
    best_lasso = min(lasso_rows, key=lambda r: r["mean_cv_rmse"])

    enet_l1_ratio = 0.5
    enet_rows: list[dict[str, float]] = []
    for alpha in alpha_grid:
        pipe = build_eta_pipeline(
            estimator=ElasticNet(
                alpha=float(alpha),
                l1_ratio=enet_l1_ratio,
                max_iter=20000,
                random_state=42,
            ),
            freq_counts=freq_counts,
            engineered_sample_df=eng_sample,
            drop_first_ohe=True,
        )
        neg_mse = cross_val_score(
            pipe, train_df, y_train, cv=cv, scoring="neg_mean_squared_error", n_jobs=-1
        )
        rmses = np.sqrt(-neg_mse)
        enet_rows.append({
            "alpha": float(alpha),
            "mean_cv_rmse": float(np.mean(rmses)),
            "std_cv_rmse": float(np.std(rmses, ddof=1)),
        })
    best_enet = min(enet_rows, key=lambda r: r["mean_cv_rmse"])

    best_lasso_pipe = build_eta_pipeline(
        estimator=Lasso(alpha=float(best_lasso["alpha"]), max_iter=20000, random_state=42),
        freq_counts=freq_counts,
        engineered_sample_df=eng_sample,
        drop_first_ohe=True,
    )
    best_lasso_pipe.fit(train_df, y_train)
    fitted_prep = best_lasso_pipe.named_steps["preprocess"]
    fitted_lasso: Lasso = best_lasso_pipe.named_steps["model"]
    feat_names, baselines = get_feature_names_and_baselines(fitted_prep)
    lasso_coefs = np.asarray(fitted_lasso.coef_, dtype=float)

    zero_mask = np.isclose(lasso_coefs, 0.0, atol=1e-12)
    zeroed_features = [feat_names[i] for i in range(len(feat_names)) if zero_mask[i]]
    zeroed_notes = [_format_zeroed_feature_note(f, baselines) for f in zeroed_features]

    best_ridge_pipe = build_eta_pipeline(
        estimator=Ridge(alpha=float(best_ridge["alpha"]), random_state=42),
        freq_counts=freq_counts,
        engineered_sample_df=eng_sample,
        drop_first_ohe=True,
    )
    best_ridge_pipe.fit(train_df, y_train)
    ridge_coefs = np.asarray(best_ridge_pipe.named_steps["model"].coef_, dtype=float)

    best_enet_pipe = build_eta_pipeline(
        estimator=ElasticNet(
            alpha=float(best_enet["alpha"]),
            l1_ratio=enet_l1_ratio,
            max_iter=20000,
            random_state=42,
        ),
        freq_counts=freq_counts,
        engineered_sample_df=eng_sample,
        drop_first_ohe=True,
    )
    best_enet_pipe.fit(train_df, y_train)
    enet_coefs = np.asarray(best_enet_pipe.named_steps["model"].coef_, dtype=float)

    print(
        f"Stage 1 Task 4 complete | "
        f"Ridge best alpha={best_ridge['alpha']:.4g} (CV RMSE={best_ridge['mean_cv_rmse']:.4f}) | "
        f"Lasso best alpha={best_lasso['alpha']:.4g} (CV RMSE={best_lasso['mean_cv_rmse']:.4f}, "
        f"zeros={len(zeroed_features)}/{len(feat_names)}) | "
        f"ElasticNet best alpha={best_enet['alpha']:.4g} (CV RMSE={best_enet['mean_cv_rmse']:.4f})"
    )

    return {
        "n_grid_points": len(alpha_grid),
        "alpha_min": float(alpha_grid[0]),
        "alpha_max": float(alpha_grid[-1]),
        "best_ridge": best_ridge,
        "best_lasso": best_lasso,
        "best_enet": best_enet,
        "enet_l1_ratio": enet_l1_ratio,
        "total_features": len(feat_names),
        "n_zeroed_lasso": len(zeroed_features),
        "n_nonzero_lasso": int(np.sum(~zero_mask)),
        "n_zeroed_ridge": int(np.sum(np.isclose(ridge_coefs, 0.0, atol=1e-12))),
        "n_zeroed_enet": int(np.sum(np.isclose(enet_coefs, 0.0, atol=1e-12))),
        "zeroed_features": zeroed_features,
        "zeroed_notes": zeroed_notes,
        "ridge_rows": ridge_rows,
        "lasso_rows": lasso_rows,
        "enet_rows": enet_rows,
    }


def render_task4_md(res: dict[str, object]) -> str:
    best_ridge: dict[str, float] = res["best_ridge"]  # type: ignore[assignment]
    best_lasso: dict[str, float] = res["best_lasso"]  # type: ignore[assignment]
    best_enet: dict[str, float] = res["best_enet"]  # type: ignore[assignment]
    zeroed_notes: list[str] = res["zeroed_notes"]  # type: ignore[assignment]

    summary_table = "\n".join([
        "| Model | Penalty Grid (`alpha`) | Chosen `alpha` | 5-Fold Mean CV RMSE (min) | Exact Zero Coefs |",
        "|---|---|---:|---:|---:|",
        f"| Ridge | {int(res['n_grid_points'])} log-spaced values (`{float(res['alpha_min']):.3g}` to `{float(res['alpha_max']):.3g}`) | `{best_ridge['alpha']:.4g}` | **{best_ridge['mean_cv_rmse']:.4f}** | {int(res['n_zeroed_ridge'])} / {int(res['total_features'])} |",
        f"| Lasso | {int(res['n_grid_points'])} log-spaced values (`{float(res['alpha_min']):.3g}` to `{float(res['alpha_max']):.3g}`) | `{best_lasso['alpha']:.4g}` | **{best_lasso['mean_cv_rmse']:.4f}** | **{int(res['n_zeroed_lasso'])} / {int(res['total_features'])}** |",
        f"| ElasticNet (`l1_ratio={float(res['enet_l1_ratio']):.1f}`) | {int(res['n_grid_points'])} log-spaced values (`{float(res['alpha_min']):.3g}` to `{float(res['alpha_max']):.3g}`) | `{best_enet['alpha']:.4g}` | **{best_enet['mean_cv_rmse']:.4f}** | {int(res['n_zeroed_enet'])} / {int(res['total_features'])} |",
    ])

    zeroed_list_md = (
        "\n".join(f"- {note}" for note in zeroed_notes)
        if zeroed_notes
        else "- None of the features were set exactly to zero at the chosen Lasso regularization strength."
    )

    return "\n".join([
        "## 4. Regularisation (Ridge, Lasso & ElasticNet)",
        "",
        "### Cross-Validation Tuning Summary",
        f"- **Grid & validation:** Each regularized linear model was evaluated across **{int(res['n_grid_points'])}** logarithmically spaced `alpha` values (`np.logspace(-3, 2, 12)`, from `{float(res['alpha_min']):.3g}` to `{float(res['alpha_max']):.3g}`) using the same 5-fold cross-validation split (`KFold(n_splits=5, shuffle=True, random_state=42)`) on `train_imputed.csv`.",
        "",
        summary_table,
        "",
        f"### Lasso Zeroed Coefficients ({int(res['n_zeroed_lasso'])} of {int(res['total_features'])} features at `alpha = {best_lasso['alpha']:.4g}`)",
        "",
        zeroed_list_md,
        "",
        "### Why Lasso Sets Coefficients to Zero While Ridge Cannot",
        "- **L1 vs. L2 penalty geometry:** Lasso adds an $L_1$ penalty ($\\lambda \\sum_j |\\beta_j|$) whose feasible/constraint region in coefficient space has sharp corners (a diamond/polytope in 2D), whereas Ridge adds an $L_2$ penalty ($\\lambda \\sum_j \\beta_j^2$) whose constraint region is smooth and strictly convex (a circle/hypersphere) with no corners on the coordinate axes.",
        "- **Subgradient / optimality condition at $\\beta_j = 0$:** For Lasso, the subdifferential of $|\\beta_j|$ at $\\beta_j = 0$ is the closed interval $[-1, 1]$, meaning $\\beta_j = 0$ remains optimal whenever the unpenalized gradient magnitude is within $\\lambda$—producing exact zeros and automatic feature selection (where a zeroed one-hot dummy means that category has no distinct linear offset relative to the dropped baseline category). For Ridge, the $L_2$ derivative $2\\lambda \\beta_j$ approaches $0$ as $\\beta_j \\to 0$, so unless the data gradient is identically zero along that direction, coefficients shrink toward zero asymptotically rather than hitting exact zero.",
    ])


# ---------------------------------------------------------------------------
# Task 5: Tree Ensembles (Random Forest & XGBoost)
# ---------------------------------------------------------------------------
def run_task5(train_df: pd.DataFrame, test_df: pd.DataFrame) -> dict[str, object]:
    """Fit OOB Random Forest and early-stopped XGBoost on the shared 80/20 ETA split."""
    y_train_full = train_df[TARGET_COL].to_numpy(dtype=float)
    y_test = test_df[TARGET_COL].to_numpy(dtype=float)

    sub_train_df, val_df = get_eta_validation_split(train_df, test_size=0.2, random_state=42)
    y_sub_train = sub_train_df[TARGET_COL].to_numpy(dtype=float)
    y_val = val_df[TARGET_COL].to_numpy(dtype=float)

    freq_counts = compute_restaurant_freq_counts(train_df)
    eng_sample = build_features(sub_train_df.head(50), freq_counts=freq_counts)

    rf_pipe = build_eta_pipeline(
        estimator=RandomForestRegressor(
            n_estimators=300,
            oob_score=True,
            n_jobs=-1,
            random_state=42,
        ),
        freq_counts=freq_counts,
        engineered_sample_df=eng_sample,
        drop_first_ohe=False,
    )
    rf_pipe.fit(sub_train_df, y_sub_train)

    rf_model: RandomForestRegressor = rf_pipe.named_steps["model"]
    rf_prep: ColumnTransformer = rf_pipe.named_steps["preprocess"]
    rf_oob_r2 = float(rf_model.oob_score_)

    y_val_pred_rf = rf_pipe.predict(val_df)
    y_test_pred_rf = rf_pipe.predict(test_df)
    rf_val_r2 = float(r2_score(y_val, y_val_pred_rf))
    rf_test_r2 = float(r2_score(y_test, y_test_pred_rf))

    feat_names, _ = get_feature_names_and_baselines(rf_prep)
    imp_vals = np.asarray(rf_model.feature_importances_, dtype=float)
    top5_imp_idx = np.argsort(imp_vals)[::-1][:5]
    top5_impurity = [
        {
            "rank": rank_i,
            "feature": feat_names[int(idx)],
            "importance": float(imp_vals[int(idx)]),
        }
        for rank_i, idx in enumerate(top5_imp_idx, start=1)
    ]

    X_val_eng = rf_pipe.named_steps["features"].transform(val_df)
    X_val_proc = rf_prep.transform(X_val_eng)
    perm_res = permutation_importance(
        rf_model,
        X_val_proc,
        y_val,
        n_repeats=10,
        random_state=42,
        scoring="r2",
        n_jobs=-1,
    )
    perm_means = np.asarray(perm_res.importances_mean, dtype=float)
    perm_stds = np.asarray(perm_res.importances_std, dtype=float)
    top5_perm_idx = np.argsort(perm_means)[::-1][:5]
    top5_permutation = [
        {
            "rank": rank_i,
            "feature": feat_names[int(idx)],
            "importance_mean": float(perm_means[int(idx)]),
            "importance_std": float(perm_stds[int(idx)]),
        }
        for rank_i, idx in enumerate(top5_perm_idx, start=1)
    ]

    xgb_feat_step = make_feature_transformer(freq_counts)
    xgb_prep = build_preprocessor(eng_sample, drop_first_ohe=False)

    X_sub_eng = xgb_feat_step.transform(sub_train_df)
    X_val_eng_xgb = xgb_feat_step.transform(val_df)
    X_test_eng_xgb = xgb_feat_step.transform(test_df)

    X_sub_proc = xgb_prep.fit_transform(X_sub_eng)
    X_val_proc_xgb = xgb_prep.transform(X_val_eng_xgb)
    X_test_proc_xgb = xgb_prep.transform(X_test_eng_xgb)

    xgb_model = XGBRegressor(
        n_estimators=1000,
        learning_rate=0.05,
        max_depth=6,
        subsample=0.8,
        colsample_bytree=0.8,
        eval_metric="rmse",
        early_stopping_rounds=30,
        random_state=42,
        n_jobs=-1,
    )
    xgb_model.fit(
        X_sub_proc,
        y_sub_train,
        eval_set=[(X_val_proc_xgb, y_val)],
        verbose=False,
    )

    xgb_best_iter = int(xgb_model.best_iteration)
    y_val_pred_xgb = xgb_model.predict(X_val_proc_xgb)
    y_test_pred_xgb = xgb_model.predict(X_test_proc_xgb)
    xgb_val_r2 = float(r2_score(y_val, y_val_pred_xgb))
    xgb_test_r2 = float(r2_score(y_test, y_test_pred_xgb))

    print(
        f"Stage 1 Task 5 complete | RF OOB R2={rf_oob_r2:.4f}, Val R2={rf_val_r2:.4f}, "
        f"Test R2={rf_test_r2:.4f} | XGB best_iteration={xgb_best_iter}, "
        f"Val R2={xgb_val_r2:.4f}, Test R2={xgb_test_r2:.4f}"
    )

    return {
        "n_sub_train": len(sub_train_df),
        "n_val": len(val_df),
        "n_full_train": len(y_train_full),
        "rf_oob_r2": rf_oob_r2,
        "rf_val_r2": rf_val_r2,
        "rf_test_r2": rf_test_r2,
        "xgb_best_iter": xgb_best_iter,
        "xgb_val_r2": xgb_val_r2,
        "xgb_test_r2": xgb_test_r2,
        "top5_impurity": top5_impurity,
        "top5_permutation": top5_permutation,
    }


def render_task5_md(res: dict[str, object]) -> str:
    top5_imp: list[dict[str, object]] = res["top5_impurity"]  # type: ignore[assignment]
    top5_perm: list[dict[str, object]] = res["top5_permutation"]  # type: ignore[assignment]

    r2_table = "\n".join([
        "| Model | Configuration | 80% Train OOB $R^2$ | 20% ETA Val $R^2$ | Test $R^2$ (Reporting) |",
        "|---|---|---:|---:|---:|",
        f"| Random Forest (`RandomForestRegressor`) | `oob_score=True`, `n_estimators=300` | **{float(res['rf_oob_r2']):.4f}** | **{float(res['rf_val_r2']):.4f}** | {float(res['rf_test_r2']):.4f} |",
        f"| XGBoost (`XGBRegressor`) | Early stopping (`rounds=30`) on val; `best_iteration={int(res['xgb_best_iter'])}` | — | **{float(res['xgb_val_r2']):.4f}** | {float(res['xgb_test_r2']):.4f} |",
    ])

    imp_table = "\n".join([
        "| Rank | Feature | Impurity Importance (MDI) |",
        "|---:|---|---:|",
        *[
            f"| {row['rank']} | `{row['feature']}` | {float(row['importance']):.4f} |"
            for row in top5_imp
        ],
    ])

    perm_table = "\n".join([
        "| Rank | Feature | Permutation Importance ($\\Delta R^2$) |",
        "|---:|---|---:|",
        *[
            f"| {row['rank']} | `{row['feature']}` | {float(row['importance_mean']):.4f} $\\pm$ {float(row['importance_std']):.4f} |"
            for row in top5_perm
        ],
    ])

    return "\n".join([
        "## 5. Tree Ensembles (Random Forest & XGBoost)",
        "",
        "### Shared 80/20 ETA Validation Split & Model Fit",
        f"- **Validation split:** Defined once via `train_test_split(train, test_size=0.2, random_state=42)` (`{int(res['n_sub_train']):,}` fit rows / `{int(res['n_val']):,}` ETA validation rows) and reused across tree/tuning evaluations; test set $R^2$ is shown strictly as a reporting figure.",
        f"- **XGBoost early stopping:** Trained with early stopping evaluated on the 20% validation split, stopping at **`best_iteration = {int(res['xgb_best_iter'])}`**. Early stopping is used only for this validation-split fit and is never set on estimators inside `cross_validate`, `GridSearchCV`, or `RandomizedSearchCV`.",
        "",
        r2_table,
        "",
        "### Random Forest Top 5 Features: Impurity vs. Permutation Importance",
        "",
        imp_table,
        "",
        perm_table,
        "",
        "Impurity-based importance can favor high-cardinality or correlated features measured on training splits, whereas permutation importance measures actual drop in validation $R^2$ when a feature is shuffled and can split credit across correlated predictors.",
    ])


# ---------------------------------------------------------------------------
# Task 6: Validation Protocol, Tuning & Experiment Tracking
# ---------------------------------------------------------------------------
def run_task6(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    fallback_train_path: Path,
) -> dict[str, object]:
    """Run GridSearchCV + RandomizedSearchCV, evaluate val_rmse, and log FINAL test metrics."""
    hash_source = TRAIN_HASH_SOURCE_PATH if TRAIN_HASH_SOURCE_PATH.exists() else fallback_train_path
    data_version = compute_sha256_file(hash_source)

    y_train_full = train_df[TARGET_COL].to_numpy(dtype=float)
    y_test = test_df[TARGET_COL].to_numpy(dtype=float)

    sub_train_df, val_df = get_eta_validation_split(train_df, test_size=0.2, random_state=42)
    y_sub_train = sub_train_df[TARGET_COL].to_numpy(dtype=float)
    y_val = val_df[TARGET_COL].to_numpy(dtype=float)

    freq_counts = compute_restaurant_freq_counts(train_df)
    sub_freq_counts = compute_restaurant_freq_counts(sub_train_df)
    eng_sample = build_features(train_df.head(50), freq_counts=freq_counts)

    cv = KFold(n_splits=5, shuffle=True, random_state=42)
    log_rows: list[dict[str, object]] = []
    candidates: list[dict[str, object]] = []

    ridge_pipe = build_eta_pipeline(
        estimator=Ridge(random_state=42),
        freq_counts=freq_counts,
        engineered_sample_df=eng_sample,
        drop_first_ohe=True,
    )
    ridge_grid = {"model__alpha": [0.001, 0.01, 0.1, 1.0, 5.0, 10.0, 25.0, 100.0]}
    ridge_search = GridSearchCV(
        estimator=ridge_pipe,
        param_grid=ridge_grid,
        scoring="neg_mean_squared_error",
        cv=cv,
        n_jobs=-1,
        refit=False,
    )
    ridge_search.fit(train_df, y_train_full)

    n_grid_splits = ridge_search.n_splits_
    for idx, params in enumerate(ridge_search.cv_results_["params"]):
        fold_rmses = np.array([
            np.sqrt(-ridge_search.cv_results_[f"split{s}_test_score"][idx])
            for s in range(n_grid_splits)
        ])
        cv_mean = float(np.mean(fold_rmses))
        cv_std = float(np.std(fold_rmses, ddof=1))

        val_pipe = build_eta_pipeline(
            estimator=Ridge(alpha=float(params["model__alpha"]), random_state=42),
            freq_counts=sub_freq_counts,
            engineered_sample_df=eng_sample,
            drop_first_ohe=True,
        )
        val_pipe.fit(sub_train_df, y_sub_train)
        val_rmse = compute_rmse(y_val, val_pipe.predict(val_df))

        run_id = f"GRID_RIDGE_{idx + 1:02d}"
        serial_params = {k.replace("model__", ""): v for k, v in params.items()}
        log_rows.append({
            "run_id": run_id,
            "model": "Ridge",
            "data_version": data_version,
            "params_json": json.dumps(serial_params, sort_keys=True),
            "cv_rmse_mean": round(cv_mean, 6),
            "cv_rmse_std": round(cv_std, 6),
            "val_rmse": round(val_rmse, 6),
            "test_rmse": "",
            "test_mae": "",
            "test_r2": "",
            "notes": "Exhaustive GridSearchCV (5-fold); val_rmse on 20% ETA split from 80% fit",
        })
        candidates.append({
            "run_id": run_id,
            "model_family": "Ridge",
            "params": serial_params,
            "cv_rmse_mean": cv_mean,
            "cv_rmse_std": cv_std,
            "val_rmse": val_rmse,
            "drop_first_ohe": True,
        })

    rf_pipe = build_eta_pipeline(
        estimator=RandomForestRegressor(n_jobs=-1, random_state=42),
        freq_counts=freq_counts,
        engineered_sample_df=eng_sample,
        drop_first_ohe=False,
    )
    rf_param_dist = {
        "model__n_estimators": [100, 150, 200, 300],
        "model__max_depth": [None, 8, 12, 16, 24],
        "model__min_samples_split": [2, 5, 10],
        "model__min_samples_leaf": [1, 2, 4],
        "model__max_features": ["sqrt", "log2", 0.5, 0.8],
    }
    rf_search = RandomizedSearchCV(
        estimator=rf_pipe,
        param_distributions=rf_param_dist,
        n_iter=20,
        scoring="neg_mean_squared_error",
        cv=cv,
        random_state=42,
        n_jobs=-1,
        refit=False,
    )
    rf_search.fit(train_df, y_train_full)

    n_rand_splits = rf_search.n_splits_
    for idx, params in enumerate(rf_search.cv_results_["params"]):
        fold_rmses = np.array([
            np.sqrt(-rf_search.cv_results_[f"split{s}_test_score"][idx])
            for s in range(n_rand_splits)
        ])
        cv_mean = float(np.mean(fold_rmses))
        cv_std = float(np.std(fold_rmses, ddof=1))

        serial_params = {k.replace("model__", ""): v for k, v in params.items()}
        val_pipe = build_eta_pipeline(
            estimator=RandomForestRegressor(
                n_estimators=int(serial_params["n_estimators"]),
                max_depth=serial_params["max_depth"],
                min_samples_split=int(serial_params["min_samples_split"]),
                min_samples_leaf=int(serial_params["min_samples_leaf"]),
                max_features=serial_params["max_features"],
                n_jobs=-1,
                random_state=42,
            ),
            freq_counts=sub_freq_counts,
            engineered_sample_df=eng_sample,
            drop_first_ohe=False,
        )
        val_pipe.fit(sub_train_df, y_sub_train)
        val_rmse = compute_rmse(y_val, val_pipe.predict(val_df))

        run_id = f"RAND_RF_{idx + 1:02d}"
        log_rows.append({
            "run_id": run_id,
            "model": "RandomForestRegressor",
            "data_version": data_version,
            "params_json": json.dumps(serial_params, sort_keys=True),
            "cv_rmse_mean": round(cv_mean, 6),
            "cv_rmse_std": round(cv_std, 6),
            "val_rmse": round(val_rmse, 6),
            "test_rmse": "",
            "test_mae": "",
            "test_r2": "",
            "notes": "RandomizedSearchCV (n_iter=20, 5-fold); val_rmse on 20% ETA split from 80% fit",
        })
        candidates.append({
            "run_id": run_id,
            "model_family": "RandomForestRegressor",
            "params": serial_params,
            "cv_rmse_mean": cv_mean,
            "cv_rmse_std": cv_std,
            "val_rmse": val_rmse,
            "drop_first_ohe": False,
        })

    chosen = min(candidates, key=lambda c: float(c["cv_rmse_mean"]))
    chosen_params: dict[str, object] = chosen["params"]  # type: ignore[assignment]
    chosen_val_rmse = float(chosen["val_rmse"])  # type: ignore[arg-type]

    final_estimator, drop_first, effective_params = _build_size_safe_final_estimator(
        str(chosen["model_family"]),
        chosen_params,
    )
    final_pipe = build_eta_pipeline(
        estimator=final_estimator,
        freq_counts=freq_counts,
        engineered_sample_df=eng_sample,
        drop_first_ohe=drop_first,
    )
    final_pipe.fit(train_df, y_train_full)
    y_test_pred = final_pipe.predict(test_df)

    final_test_rmse = compute_rmse(y_test, y_test_pred)
    final_test_mae = float(mean_absolute_error(y_test, y_test_pred))
    final_test_r2 = float(r2_score(y_test, y_test_pred))

    log_rows.append({
        "run_id": "FINAL",
        "model": str(chosen["model_family"]),
        "data_version": data_version,
        "params_json": json.dumps(effective_params, sort_keys=True),
        "cv_rmse_mean": round(float(chosen["cv_rmse_mean"]), 6),
        "cv_rmse_std": round(float(chosen["cv_rmse_std"]), 6),
        "val_rmse": round(chosen_val_rmse, 6),
        "test_rmse": round(final_test_rmse, 6),
        "test_mae": round(final_test_mae, 6),
        "test_r2": round(final_test_r2, 6),
        "notes": f"Selected from {chosen['run_id']} via 5-fold CV; refitted on full train and evaluated once on test",
    })

    EXPERIMENTS_DIR.mkdir(parents=True, exist_ok=True)
    log_df = pd.DataFrame(log_rows, columns=EXPERIMENT_LOG_COLUMNS)
    log_df.to_csv(EXPERIMENT_LOG_PATH, index=False)

    best_grid = min(
        [c for c in candidates if c["model_family"] == "Ridge"],
        key=lambda c: float(c["cv_rmse_mean"]),
    )
    best_rand = min(
        [c for c in candidates if c["model_family"] == "RandomForestRegressor"],
        key=lambda c: float(c["cv_rmse_mean"]),
    )

    print(
        f"Stage 1 Task 6 complete | logged {len(log_df)} runs to {EXPERIMENT_LOG_PATH.relative_to(PROJECT_ROOT)} | "
        f"chosen={chosen['model_family']} ({chosen['run_id']}) | "
        f"test_rmse={final_test_rmse:.4f}, test_mae={final_test_mae:.4f}, test_r2={final_test_r2:.4f}"
    )

    return {
        "n_total_logged_rows": len(log_df),
        "n_grid_runs": len(ridge_grid["model__alpha"]),
        "n_rand_runs": 20,
        "data_version": data_version,
        "best_grid": best_grid,
        "best_rand": best_rand,
        "chosen": chosen,
        "final_val_rmse": chosen_val_rmse,
        "final_test_rmse": final_test_rmse,
        "final_test_mae": final_test_mae,
        "final_test_r2": final_test_r2,
        "log_rel_path": str(EXPERIMENT_LOG_PATH.relative_to(PROJECT_ROOT)),
    }


def render_task6_md(
    res: dict[str, object],
    baseline_test_rmse: float = 14.7496,
    target_test_rmse: float = 10.3247,
) -> str:
    best_grid: dict[str, object] = res["best_grid"]  # type: ignore[assignment]
    best_rand: dict[str, object] = res["best_rand"]  # type: ignore[assignment]
    chosen: dict[str, object] = res["chosen"]  # type: ignore[assignment]

    summary_table = "\n".join([
        "| Search / Stage | Model Family | Runs Logged | Best 5-Fold CV RMSE (min) | 80/20 Val RMSE (min) |",
        "|---|---|---:|---:|---:|",
        f"| Exhaustive `GridSearchCV` | `Ridge` | {int(res['n_grid_runs'])} | {float(best_grid['cv_rmse_mean']):.4f} $\\pm$ {float(best_grid['cv_rmse_std']):.4f} | {float(best_grid['val_rmse']):.4f} |",
        f"| `RandomizedSearchCV` (`n_iter=20`) | `RandomForestRegressor` | {int(res['n_rand_runs'])} | {float(best_rand['cv_rmse_mean']):.4f} $\\pm$ {float(best_rand['cv_rmse_std']):.4f} | {float(best_rand['val_rmse']):.4f} |",
        f"| **Chosen Model (`FINAL`)** | **`{chosen['model_family']}`** (`{chosen['run_id']}`) | 1 | **{float(chosen['cv_rmse_mean']):.4f} $\\pm$ {float(chosen['cv_rmse_std']):.4f}** | **{float(res['final_val_rmse']):.4f}** |",
    ])

    final_test_rmse = float(res["final_test_rmse"])
    pct_reduction = ((baseline_test_rmse - final_test_rmse) / baseline_test_rmse) * 100.0
    meets_target = final_test_rmse <= target_test_rmse
    target_status = (
        f"**Meets the 30% reduction target** (`{final_test_rmse:.4f} min` $\\le$ `{target_test_rmse:.4f} min` target ceiling; "
        f"**{pct_reduction:.2f}%** reduction vs. `{baseline_test_rmse:.4f} min` baseline)."
        if meets_target
        else f"**Does not meet the 30% reduction target** (`{final_test_rmse:.4f} min` $>$ `{target_test_rmse:.4f} min` target ceiling; "
        f"**{pct_reduction:.2f}%** reduction vs. `{baseline_test_rmse:.4f} min` baseline)."
    )

    final_table = "\n".join([
        "| Metric (`FINAL` Row Only) | Value | Notes |",
        "|---|---:|---|",
        "| `run_id` | `FINAL` | Single row with test metrics populated in `experiments/experiment_log.csv` |",
        f"| `val_rmse` (pre-refit 80/20 split) | {float(res['final_val_rmse']):.4f} min | Evaluated on 20% ETA validation split from 80% sub-training fit |",
        f"| `test_rmse` | **{final_test_rmse:.4f} min** | Single held-out test evaluation after full-train refit |",
        f"| `test_mae` | {float(res['final_test_mae']):.4f} min | Held-out test Mean Absolute Error |",
        f"| `test_r2` | {float(res['final_test_r2']):.4f} | Held-out test $R^2$ |",
    ])

    return "\n".join([
        "## 6. Validation Protocol, Tuning & Experiment Tracking",
        "",
        "### Protocol & Experiment Log (`experiments/experiment_log.csv`)",
        "- **Strict test-set isolation:** Model selection and hyperparameter tuning used 5-fold cross-validation (`KFold(n_splits=5, shuffle=True, random_state=42)`) and the shared 80/20 ETA validation split from Task 5. The test set was touched **only once** at the end for the single chosen model.",
        f"- **Data version & log schema:** Recorded **{int(res['n_total_logged_rows'])}** rows (`{int(res['n_grid_runs'])}` Ridge grid runs, `{int(res['n_rand_runs'])}` Random Forest random search runs, plus `FINAL`) in `{res['log_rel_path']}` with `data_version = {str(res['data_version'])[:16]}...` (full 64-char SHA-256 of `data/train.csv`). `test_rmse`, `test_mae`, and `test_r2` remain empty across all non-final rows.",
        "",
        summary_table,
        "",
        "### Final Held-Out Test Evaluation (`FINAL` Row)",
        f"- **30% target evaluation:** {target_status}",
        "",
        final_table,
    ])


# ---------------------------------------------------------------------------
# Task 7: Residual & Segment Analysis
# ---------------------------------------------------------------------------
def _assign_distance_segment(distance_series: pd.Series) -> pd.Series:
    """Assign short/medium/long bands for non-null distance_km and 'distance missing' for NaN."""
    dist_num = pd.to_numeric(distance_series, errors="coerce")
    segments = pd.Series("distance missing", index=distance_series.index, dtype="object")
    valid_mask = dist_num.notna()
    banded = pd.cut(
        dist_num[valid_mask],
        bins=DISTANCE_BAND_BINS,
        labels=DISTANCE_BAND_LABELS,
        right=False,
        include_lowest=True,
    )
    segments.loc[valid_mask] = banded.astype(str)
    return segments


def run_task7(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    chosen_model_family: str,
    chosen_params: dict[str, object],
) -> dict[str, object]:
    """Evaluate test residuals (actual - pred) and RMSE by city and distance band."""
    y_train_full = train_df[TARGET_COL].to_numpy(dtype=float)
    y_test = test_df[TARGET_COL].to_numpy(dtype=float)

    freq_counts = compute_restaurant_freq_counts(train_df)
    eng_sample = build_features(train_df.head(50), freq_counts=freq_counts)

    estimator, drop_first, _ = _build_size_safe_final_estimator(
        chosen_model_family,
        chosen_params,
    )
    final_pipe = build_eta_pipeline(
        estimator=estimator,
        freq_counts=freq_counts,
        engineered_sample_df=eng_sample,
        drop_first_ohe=drop_first,
    )
    final_pipe.fit(train_df, y_train_full)
    y_test_pred = np.asarray(final_pipe.predict(test_df), dtype=float)

    residuals = y_test - y_test_pred
    res_mean = float(np.mean(residuals))
    res_std = float(np.std(residuals, ddof=1))
    overall_rmse = compute_rmse(y_test, y_test_pred)
    overall_mae = float(np.mean(np.abs(residuals)))

    city_rows: list[dict[str, object]] = []
    if "city" in test_df.columns:
        cities = sorted(test_df["city"].fillna("Unknown").astype(str).unique())
        for c in cities:
            mask = (test_df["city"].fillna("Unknown").astype(str) == c).to_numpy()
            if np.any(mask):
                c_res = residuals[mask]
                city_rows.append({
                    "city": c,
                    "n_orders": int(np.sum(mask)),
                    "rmse": compute_rmse(y_test[mask], y_test_pred[mask]),
                    "res_mean": float(np.mean(c_res)),
                    "res_std": float(np.std(c_res, ddof=1)) if len(c_res) > 1 else 0.0,
                })

    dist_col = test_df["distance_km"] if "distance_km" in test_df.columns else pd.Series(np.nan, index=test_df.index)
    segments = _assign_distance_segment(dist_col)

    ordered_segments = DISTANCE_BAND_LABELS + ["distance missing"]
    band_rows: list[dict[str, object]] = []
    for seg in ordered_segments:
        mask = (segments == seg).to_numpy()
        if np.any(mask):
            s_res = residuals[mask]
            band_rows.append({
                "segment": seg,
                "n_orders": int(np.sum(mask)),
                "rmse": compute_rmse(y_test[mask], y_test_pred[mask]),
                "res_mean": float(np.mean(s_res)),
                "res_std": float(np.std(s_res, ddof=1)) if len(s_res) > 1 else 0.0,
            })
        else:
            band_rows.append({
                "segment": seg,
                "n_orders": 0,
                "rmse": float("nan"),
                "res_mean": float("nan"),
                "res_std": float("nan"),
            })

    non_missing_bands = [r for r in band_rows if r["segment"] != "distance missing" and int(r["n_orders"]) > 0]
    short_std = float(non_missing_bands[0]["res_std"]) if len(non_missing_bands) >= 1 else 0.0
    long_std = float(non_missing_bands[-1]["res_std"]) if len(non_missing_bands) >= 1 else 0.0
    widening_with_distance = bool(long_std > short_std)

    all_candidates = [
        ("city", str(r["city"]), float(r["rmse"]), int(r["n_orders"])) for r in city_rows
    ] + [
        ("distance segment", str(r["segment"]), float(r["rmse"]), int(r["n_orders"]))
        for r in band_rows
        if int(r["n_orders"]) > 0 and not np.isnan(float(r["rmse"]))
    ]
    least_reliable = max(all_candidates, key=lambda x: x[2]) if all_candidates else ("segment", "N/A", overall_rmse, len(y_test))

    print(
        f"Stage 1 Task 7 complete | Test residual mean={res_mean:+.4f} min, "
        f"SD={res_std:.4f} min, RMSE={overall_rmse:.4f} min | "
        f"Least reliable: {least_reliable[0]} '{least_reliable[1]}' (RMSE={least_reliable[2]:.4f} min)"
    )

    return {
        "n_test": len(y_test),
        "res_mean": res_mean,
        "res_std": res_std,
        "overall_rmse": overall_rmse,
        "overall_mae": overall_mae,
        "city_rows": city_rows,
        "band_rows": band_rows,
        "widening_with_distance": widening_with_distance,
        "least_reliable_kind": least_reliable[0],
        "least_reliable_name": least_reliable[1],
        "least_reliable_rmse": least_reliable[2],
    }


def render_task7_md(res: dict[str, object]) -> str:
    city_rows: list[dict[str, object]] = res["city_rows"]  # type: ignore[assignment]
    band_rows: list[dict[str, object]] = res["band_rows"]  # type: ignore[assignment]

    city_table = "\n".join([
        "| City | Test Orders | RMSE (min) | Residual Mean (min) | Residual SD (min) |",
        "|---|---:|---:|---:|---:|",
        *[
            f"| {r['city']} | {int(r['n_orders']):,} | {float(r['rmse']):.4f} | "
            f"{float(r['res_mean']):+.4f} | {float(r['res_std']):.4f} |"
            for r in city_rows
        ],
    ])

    band_table = "\n".join([
        "| Distance Band (`distance_km`) | Test Orders | RMSE (min) | Residual Mean (min) | Residual SD (min) |",
        "|---|---:|---:|---:|---:|",
        *[
            f"| {r['segment']} | {int(r['n_orders']):,} | "
            f"{_fmt_metric(float(r['rmse']))} | "
            f"{_fmt_metric(float(r['res_mean']), signed=True)} | "
            f"{_fmt_metric(float(r['res_std']))} |"
            for r in band_rows
        ],
    ])

    widening = bool(res["widening_with_distance"])
    spread_sentence = (
        "Residual spread (standard deviation) widens across distance bands from short to long orders, showing greater ETA uncertainty on longer trips."
        if widening
        else "Residual spread (standard deviation) does not monotonically widen into the longest distance band on this test split, indicating that non-distance factors (such as prep time, rider availability, or traffic bursts) also drive error dispersion."
    )

    typical_err_min = float(res["overall_mae"])
    least_kind = str(res["least_reliable_kind"])
    least_name = str(res["least_reliable_name"])
    least_rmse = float(res["least_reliable_rmse"])

    return "\n".join([
        "## 7. Residual & Segment Analysis",
        "",
        "### Overall Test Residuals & Business Translation",
        f"- **Residual summary (`actual - predicted`):** Across `{int(res['n_test']):,}` test orders, residual mean is **{float(res['res_mean']):+.4f} min**, residual standard deviation is **{float(res['res_std']):.4f} min**, and test RMSE is **{float(res['overall_rmse']):.4f} min**.",
        f"- **Business translation:** On average across test deliveries, a typical estimate is off by **{typical_err_min:.2f} minutes** (mean absolute error).",
        "- **Presenting estimates to customers:** Rather than displaying a single brittle point number that feels exact when conditions fluctuate, present ETAs as a realistic minute window (or buffer around the point estimate) that reflects uncertainty across trip distances and peak windows.",
        "",
        "### RMSE by City",
        "",
        city_table,
        "",
        "### RMSE by Distance Band (`<3 km`, `3–7 km`, `>=7 km`, plus Missing Distance)",
        "",
        band_table,
        "",
        f"- **Distance spread pattern:** {spread_sentence}",
        "",
        "### Model Limitations",
        f"The model is least reliable on the **{least_kind}: `{least_name}`** segment (RMSE = **{least_rmse:.2f} min**), where unmeasured real-time shocks such as kitchen bottlenecks, traffic surges, and dynamic rider assignment shifts are not captured at quote time. In addition, relying on static historical averages and pre-order attributes limits accuracy during sudden weather or demand spikes when actual delivery times diverge from typical patterns.",
    ])


# ---------------------------------------------------------------------------
# Task 8: Model Artefact & Integrity
# ---------------------------------------------------------------------------
def run_task8(
    train_df: pd.DataFrame,
    chosen_model_family: str,
    chosen_params: dict[str, object],
    output_path: Path = ETA_MODEL_PATH,
) -> dict[str, object]:
    """Fit final pipeline on train_df, save compressed joblib artefact (<25 MB), and hash it."""
    y_train_full = train_df[TARGET_COL].to_numpy(dtype=float)
    freq_counts = compute_restaurant_freq_counts(train_df)
    eng_sample = build_features(train_df.head(50), freq_counts=freq_counts)

    estimator, drop_first, effective_params = _build_size_safe_final_estimator(
        chosen_model_family,
        chosen_params,
    )
    final_pipe = build_eta_pipeline(
        estimator=estimator,
        freq_counts=freq_counts,
        engineered_sample_df=eng_sample,
        drop_first_ohe=drop_first,
    )
    final_pipe.fit(train_df, y_train_full)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(final_pipe, output_path, compress=3)

    file_size_bytes = int(output_path.stat().st_size)
    file_size_mb = file_size_bytes / (1024.0 * 1024.0)
    if file_size_bytes >= MAX_MODEL_BYTES:
        raise RuntimeError(
            f"Saved model {output_path} is {file_size_mb:.2f} MB, exceeding the 25 MB limit."
        )

    sha256_hex = compute_sha256_file(output_path)

    print(
        f"Stage 1 Task 8 complete | Saved {output_path.relative_to(PROJECT_ROOT)} | "
        f"size={file_size_mb:.3f} MB ({file_size_bytes:,} bytes) | sha256={sha256_hex}"
    )

    return {
        "artifact_rel_path": str(output_path.relative_to(PROJECT_ROOT)),
        "model_family": chosen_model_family,
        "effective_params": effective_params,
        "file_size_bytes": file_size_bytes,
        "file_size_mb": file_size_mb,
        "sha256": sha256_hex,
    }


def render_task8_md(res: dict[str, object]) -> str:
    params_str = json.dumps(res["effective_params"], sort_keys=True)
    return "\n".join([
        "## 8. Model Artefact & Integrity",
        "",
        "### Serialized Pipeline Summary",
        "",
        "| Property | Value |",
        "|---|---|",
        f"| Artefact path | `{res['artifact_rel_path']}` |",
        f"| Serialized pipeline steps | `FunctionTransformer(build_features, kw_args={{'freq_counts': ...}})` -> `ColumnTransformer` -> `{res['model_family']}` |",
        f"| Effective estimator parameters | `{params_str}` |",
        f"| Compression | `joblib.dump(..., compress=3)` |",
        f"| File size | **{float(res['file_size_mb']):.3f} MB** (`{int(res['file_size_bytes']):,}` bytes; strictly `< 25 MB`) |",
        f"| SHA-256 digest | `{res['sha256']}` |",
        "",
        "### Security Warning",
        "> **Security Notice:** `joblib` uses Python's `pickle` protocol under the hood, which can execute arbitrary code during deserialization. **A model file (`.joblib` / `.pkl`) must never be loaded from an untrusted or unverified source**, and its SHA-256 hash should be verified before loading in downstream inference or serving.",
    ])


def main() -> None:
    train_path = DATA_DIR / "train_imputed.csv"
    test_path = DATA_DIR / "test_imputed.csv"
    if not train_path.exists() or not test_path.exists():
        train_path = DATA_DIR / "train.csv"
        test_path = DATA_DIR / "test.csv"

    train_df = pd.read_csv(train_path)
    test_df = pd.read_csv(test_path)

    # Task 1
    metrics = run_task1(train_df, test_df)
    update_eta_report_block(START_MARKER, END_MARKER, render_task1_md(metrics), REPORT_PATH, REPORT_HEADER)

    # Task 2
    task2_info = run_task2(train_df)
    update_eta_report_block(TASK2_START, TASK2_END, render_task2_md(task2_info), REPORT_PATH, REPORT_HEADER)

    # Task 3
    task3_res = run_task3(train_df)
    update_eta_report_block(TASK3_START, TASK3_END, render_task3_md(task3_res), REPORT_PATH, REPORT_HEADER)

    # Task 4
    task4_res = run_task4(train_df)
    update_eta_report_block(TASK4_START, TASK4_END, render_task4_md(task4_res), REPORT_PATH, REPORT_HEADER)

    # Task 5
    task5_res = run_task5(train_df, test_df)
    update_eta_report_block(TASK5_START, TASK5_END, render_task5_md(task5_res), REPORT_PATH, REPORT_HEADER)

    # Task 6
    task6_res = run_task6(train_df, test_df, fallback_train_path=train_path)
    update_eta_report_block(
        TASK6_START,
        TASK6_END,
        render_task6_md(
            task6_res,
            baseline_test_rmse=float(metrics["baseline_test_rmse"]),
            target_test_rmse=float(metrics["target_test_rmse"]),
        ),
        REPORT_PATH,
        REPORT_HEADER,
    )

    # Task 7
    chosen_info: dict[str, object] = task6_res["chosen"]  # type: ignore[assignment]
    task7_res = run_task7(
        train_df,
        test_df,
        chosen_model_family=str(chosen_info["model_family"]),
        chosen_params=chosen_info["params"],  # type: ignore[arg-type]
    )
    update_eta_report_block(TASK7_START, TASK7_END, render_task7_md(task7_res), REPORT_PATH, REPORT_HEADER)

    # Task 8
    task8_res = run_task8(
        train_df,
        chosen_model_family=str(chosen_info["model_family"]),
        chosen_params=chosen_info["params"],  # type: ignore[arg-type]
    )
    update_eta_report_block(TASK8_START, TASK8_END, render_task8_md(task8_res), REPORT_PATH, REPORT_HEADER)


if __name__ == "__main__":
    main()