import hashlib
import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    make_scorer,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_predict, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier, export_text
from xgboost import XGBClassifier

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

# Must come AFTER sys.path.insert so 'src/features.py' is found
from features import build_features, compute_restaurant_freq_counts, make_feature_transformer  # noqa: E402

try:
    from imblearn.over_sampling import SMOTE
    from imblearn.pipeline import Pipeline as ImbPipeline
except ImportError:
    from sklearn.base import BaseEstimator, ClassifierMixin, clone
    from sklearn.neighbors import NearestNeighbors

    class SMOTE(BaseEstimator):
        """Lightweight scikit-learn-compatible SMOTE sampler for training folds only."""

        def __init__(self, k_neighbors: int = 5, random_state: int = 42):
            self.k_neighbors = k_neighbors
            self.random_state = random_state

        def fit_resample(self, X, y):
            X_arr = X.toarray() if hasattr(X, "toarray") else np.asarray(X, dtype=float)
            y_arr = np.asarray(y)
            classes, counts = np.unique(y_arr, return_counts=True)
            min_class = classes[np.argmin(counts)]
            n_maj = int(np.max(counts))
            n_min = int(np.min(counts))
            n_to_gen = n_maj - n_min
            if n_to_gen <= 0 or n_min < 2:
                return X_arr, y_arr

            X_min = X_arr[y_arr == min_class]
            k = min(self.k_neighbors, n_min - 1)
            nn = NearestNeighbors(n_neighbors=k + 1).fit(X_min)
            neighbors = nn.kneighbors(X_min, return_distance=False)[:, 1:]

            rng = np.random.default_rng(self.random_state)
            base_idx = rng.integers(0, n_min, size=n_to_gen)
            nn_choice = rng.integers(0, k, size=n_to_gen)
            alpha = rng.random((n_to_gen, 1))
            neighbor_idx = neighbors[base_idx, nn_choice]
            synthetic_X = X_min[base_idx] + alpha * (X_min[neighbor_idx] - X_min[base_idx])
            synthetic_y = np.full(n_to_gen, min_class, dtype=y_arr.dtype)

            return np.vstack([X_arr, synthetic_X]), np.concatenate([y_arr, synthetic_y])

    class ImbPipeline(BaseEstimator, ClassifierMixin):
        """Pipeline supporting fit_resample steps strictly during fit()."""

        def __init__(self, steps):
            self.steps = steps

        def fit(self, X, y=None):
            Xt, yt = X, y
            self.fitted_steps_ = []
            for name, step in self.steps[:-1]:
                est = clone(step)
                if hasattr(est, "fit_resample"):
                    Xt, yt = est.fit_resample(Xt, yt)
                else:
                    Xt = est.fit_transform(Xt, yt)
                self.fitted_steps_.append((name, est))
            final_name, final_step = self.steps[-1]
            final_est = clone(final_step)
            final_est.fit(Xt, yt)
            self.fitted_steps_.append((final_name, final_est))
            self.classes_ = getattr(final_est, "classes_", np.array([0, 1]))
            return self

        def _transform_to_final(self, X):
            Xt = X
            for _, est in self.fitted_steps_[:-1]:
                if not hasattr(est, "fit_resample"):
                    Xt = est.transform(Xt)
            return Xt

        def predict(self, X):
            return self.fitted_steps_[-1][1].predict(self._transform_to_final(X))

        def predict_proba(self, X):
            return self.fitted_steps_[-1][1].predict_proba(self._transform_to_final(X))


DATA_DIR = PROJECT_ROOT / "data"
REPORTS_DIR = PROJECT_ROOT / "reports"
MODELS_DIR = PROJECT_ROOT / "models"
REPORT_PATH = REPORTS_DIR / "partB_cancel_risk.md"
CANCEL_THRESHOLD_PATH = MODELS_DIR / "cancel_threshold.json"
CANCEL_MODEL_PATH = MODELS_DIR / "cancel_pipeline.joblib"
MAX_CANCEL_MODEL_BYTES = 25 * 1024 * 1024  # 25 MB limit

TARGET_COL = "cancelled"
COST_FN_INR = 120.0  # Unflagged cancellation (wasted rider dispatch)
COST_FP_INR = 15.0   # Flagged completed order (proactive confirmation call)

TASK9_START = "<!-- CANCEL_TASK9_START -->"
TASK9_END = "<!-- CANCEL_TASK9_END -->"
TASK10_START = "<!-- CANCEL_TASK10_START -->"
TASK10_END = "<!-- CANCEL_TASK10_END -->"
TASK11_START = "<!-- CANCEL_TASK11_START -->"
TASK11_END = "<!-- CANCEL_TASK11_END -->"
TASK12_START = "<!-- CANCEL_TASK12_START -->"
TASK12_END = "<!-- CANCEL_TASK12_END -->"
TASK13_START = "<!-- CANCEL_TASK13_START -->"
TASK13_END = "<!-- CANCEL_TASK13_END -->"
TASK14_START = "<!-- CANCEL_TASK14_START -->"
TASK14_END = "<!-- CANCEL_TASK14_END -->"
TASK15_START = "<!-- CANCEL_TASK15_START -->"
TASK15_END = "<!-- CANCEL_TASK15_END -->"
TASK16_START = "<!-- CANCEL_TASK16_START -->"
TASK16_END = "<!-- CANCEL_TASK16_END -->"

REPORT_HEADER = (
    "# Part B — Stage 2: Cancellation-Risk Classification Model\n\n"
    "Generated programmatically from the Stage 2 cancellation-risk pipeline.\n\n"
)


def _is_categorical_series(series: pd.Series) -> bool:
    return (
        pd.api.types.is_object_dtype(series)
        or isinstance(series.dtype, pd.CategoricalDtype)
        or pd.api.types.is_string_dtype(series)
    )


def update_cancel_report_block(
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


def _encode_binary_target(series: pd.Series) -> np.ndarray:
    """Normalize boolean/numeric/string cancelled labels into strict {0, 1} integers."""
    if pd.api.types.is_bool_dtype(series):
        return series.astype(int).to_numpy()
    if pd.api.types.is_numeric_dtype(series):
        return (series.to_numpy(dtype=float) > 0).astype(int)
    normalized = series.astype(str).str.strip().str.lower()
    return normalized.isin({"1", "true", "yes", "y"}).astype(int).to_numpy()


def run_task9(train_df: pd.DataFrame, test_df: pd.DataFrame) -> dict[str, float | int]:
    """Compute class counts, dummy 'never cancelled' accuracy, and no-skill PR-AUC."""
    y_train = _encode_binary_target(train_df[TARGET_COL])
    y_test = _encode_binary_target(test_df[TARGET_COL])

    n_train = int(len(y_train))
    n_train_pos = int(np.sum(y_train == 1))
    n_train_neg = int(np.sum(y_train == 0))
    train_pos_rate = float(n_train_pos / n_train)

    n_test = int(len(y_test))
    n_test_pos = int(np.sum(y_test == 1))
    n_test_neg = int(np.sum(y_test == 0))
    test_pos_rate = float(n_test_pos / n_test)

    dummy_train_acc = float(n_train_neg / n_train)
    dummy_test_acc = float(n_test_neg / n_test)
    noskill_pr_auc_train = train_pos_rate
    noskill_pr_auc_test = test_pos_rate

    print(
        f"Stage 2 Task 9 complete | "
        f"Train pos={n_train_pos}/{n_train} ({train_pos_rate:.2%}), "
        f"Test pos={n_test_pos}/{n_test} ({test_pos_rate:.2%}) | "
        f"Dummy 'never cancelled' test acc={dummy_test_acc:.4f} ({dummy_test_acc:.2%}) | "
        f"No-skill PR-AUC (test positive rate)={noskill_pr_auc_test:.4f}"
    )

    return {
        "n_train": n_train,
        "n_train_pos": n_train_pos,
        "n_train_neg": n_train_neg,
        "train_pos_rate": train_pos_rate,
        "n_test": n_test,
        "n_test_pos": n_test_pos,
        "n_test_neg": n_test_neg,
        "test_pos_rate": test_pos_rate,
        "dummy_train_acc": dummy_train_acc,
        "dummy_test_acc": dummy_test_acc,
        "noskill_pr_auc_train": noskill_pr_auc_train,
        "noskill_pr_auc_test": noskill_pr_auc_test,
    }


def render_task9_md(metrics: dict[str, float | int]) -> str:
    return "\n".join([
        "## 1. Framing & Imbalance Diagnostics",
        "",
        "### Business Problem, Positive Class & Asymmetric Costs",
        "- **Positive class (`1`):** Order is cancelled (`cancelled == 1` / `True`); negative class (`0`) is a completed order (`cancelled == 0` / `False`).",
        "- **Prediction timing & leak-free scope:** Predictions are scored at order placement using the Stage 1 leak-free feature set (excluding post-outcome fields such as `delivery_time_min`, `refund_issued`, and realized `prep_time_min`).",
        f"- **Asymmetric business costs:** Missing an actual cancellation (**False Negative**) costs **INR {COST_FN_INR:.0f}** (wasted rider dispatch), whereas flagging an order that would have completed (**False Positive**) costs **INR {COST_FP_INR:.0f}** (proactive confirmation call)—an **8:1** cost ratio.",
        "",
        "### Class Distribution & No-Skill Baselines",
        "",
        "| Split | Total Orders | Positive (`cancelled = 1`) | Negative (`cancelled = 0`) | Positive Rate | Dummy `Never Cancelled` Accuracy | No-Skill PR-AUC |",
        "|---|---:|---:|---:|---:|---:|---:|",
        f"| Train (`train_imputed.csv`) | {int(metrics['n_train']):,} | {int(metrics['n_train_pos']):,} | {int(metrics['n_train_neg']):,} | {float(metrics['train_pos_rate']):.2%} | {float(metrics['dummy_train_acc']):.2%} (`{float(metrics['dummy_train_acc']):.4f}`) | {float(metrics['noskill_pr_auc_train']):.4f} |",
        f"| Test (`test_imputed.csv`) | {int(metrics['n_test']):,} | {int(metrics['n_test_pos']):,} | {int(metrics['n_test_neg']):,} | {float(metrics['test_pos_rate']):.2%} | {float(metrics['dummy_test_acc']):.2%} (`{float(metrics['dummy_test_acc']):.4f}`) | {float(metrics['noskill_pr_auc_test']):.4f} |",
        "",
        "### Metric Choice Justification",
        "Because cancellations account for only roughly one in fifteen orders, accuracy and ROC-AUC can look deceptively strong when a model simply predicts the abundant negative class or achieves a low false-positive rate across thousands of completed deliveries while missing actual cancellations. Precision-recall AUC (PR-AUC) is preferred because it ignores true negatives and focuses directly on the trade-off between catching rare cancellations (recall) and keeping proactive confirmation calls targeted (precision).",
    ])


def _build_leaky_audit_pipeline(
    freq_counts: dict[str, int],
    post_feat_sample_df: pd.DataFrame,
    leak_cols: list[str],
) -> Pipeline:
    """Build a one-off LogisticRegression pipeline preserving present leaky columns post-features."""
    excluded_cols = {"order_id", "customer_id", "restaurant_id", "order_ts", "cancelled", "prep_time_min"}

    feature_cols = [c for c in post_feat_sample_df.columns if c not in excluded_cols]
    for col in leak_cols:
        if col in post_feat_sample_df.columns and col not in feature_cols:
            feature_cols.append(col)

    cat_cols = [c for c in feature_cols if _is_categorical_series(post_feat_sample_df[c])]
    num_cols = [c for c in feature_cols if c not in cat_cols]

    preprocessor = ColumnTransformer(
        transformers=[
            (
                "num",
                Pipeline([
                    ("imputer", SimpleImputer(strategy="median")),
                    ("scaler", StandardScaler()),
                ]),
                num_cols,
            ),
            (
                "cat",
                Pipeline([
                    ("imputer", SimpleImputer(strategy="most_frequent")),
                    ("ohe", OneHotEncoder(drop="first", handle_unknown="ignore")),
                ]),
                cat_cols,
            ),
        ],
        remainder="drop",
    )

    feat_tr = make_feature_transformer(freq_counts)

    def _transform_with_leaks(X: pd.DataFrame) -> pd.DataFrame:
        built = feat_tr.transform(X)
        if not isinstance(built, pd.DataFrame):
            built = pd.DataFrame(built, index=X.index)
        for col in leak_cols:
            if col in X.columns and col not in built.columns:
                built[col] = X[col].to_numpy()
        return built

    return Pipeline([
        ("features_with_leaks", FunctionTransformer(_transform_with_leaks, validate=False)),
        ("preprocess", preprocessor),
        ("model", LogisticRegression(max_iter=2000, random_state=42)),
    ])


def run_task10(train_df: pd.DataFrame, test_df: pd.DataFrame) -> dict[str, object]:
    """Train a one-off plain LogisticRegression with refund_issued & delivery_time_min and report test ROC-AUC."""
    y_train = _encode_binary_target(train_df[TARGET_COL])
    y_test = _encode_binary_target(test_df[TARGET_COL])

    freq_counts = compute_restaurant_freq_counts(train_df)

    train_audit = train_df.copy()
    test_audit = test_df.copy()
    leak_cols = [c for c in ("refund_issued", "delivery_time_min") if c in train_audit.columns]
    for col in leak_cols:
        if pd.api.types.is_bool_dtype(train_audit[col]):
            train_audit[col] = train_audit[col].astype(int)
            test_audit[col] = test_audit[col].astype(int)

    post_feat_sample = build_features(train_audit.head(100), freq_counts=freq_counts)
    if not isinstance(post_feat_sample, pd.DataFrame):
        post_feat_sample = pd.DataFrame(post_feat_sample, index=train_audit.head(100).index)
    for col in leak_cols:
        if col not in post_feat_sample.columns:
            post_feat_sample[col] = train_audit[col].head(100).to_numpy()

    leaky_pipe = _build_leaky_audit_pipeline(freq_counts, post_feat_sample, leak_cols)
    leaky_pipe.fit(train_audit, y_train)

    y_test_prob_leaky = leaky_pipe.predict_proba(test_audit)[:, 1]
    leaky_test_roc_auc = float(roc_auc_score(y_test, y_test_prob_leaky))

    prep: ColumnTransformer = leaky_pipe.named_steps["preprocess"]
    clf: LogisticRegression = leaky_pipe.named_steps["model"]
    feat_names = list(prep.get_feature_names_out())
    coefs = np.asarray(clf.coef_[0], dtype=float)

    leaky_coefs: dict[str, float] = {}
    for fname, cval in zip(feat_names, coefs):
        if fname.split("__", 1)[-1] in {"refund_issued", "delivery_time_min"}:
            leaky_coefs[fname] = float(cval)

    print(
        f"Stage 2 Task 10 complete | Leaky LogisticRegression test ROC-AUC={leaky_test_roc_auc:.4f} | "
        f"leaky coefs={leaky_coefs}"
    )

    return {
        "leaky_test_roc_auc": leaky_test_roc_auc,
        "leaky_coefs": leaky_coefs,
        "n_train": int(len(train_df)),
        "n_test": int(len(test_df)),
    }


def render_task10_md(res: dict[str, object]) -> str:
    leaky_auc = float(res["leaky_test_roc_auc"])
    leaky_coefs: dict[str, float] = res["leaky_coefs"]  # type: ignore[assignment]
    coef_summary = ", ".join(f"`{k}` = `{v:+.4f}`" for k, v in leaky_coefs.items()) or "N/A"

    return "\n".join([
        "## 2. Leakage Audit with Evidence",
        "",
        "### Empirical Leakage Experiment (Reporting Only)",
        f"- **Leaky plain `LogisticRegression` (`drop=\"first\"`):** Trained once on `train_imputed.csv` with post-outcome columns `refund_issued` and `delivery_time_min` included alongside the order-time features, achieving an artificially inflated **test ROC-AUC = {leaky_auc:.4f}** (standardized log-odds coefficients: {coef_summary}).",
        "- **Why both columns are unavailable at order time:**",
        "  - `refund_issued`: A refund is only processed *after* an order has already failed or been cancelled—it is a direct downstream consequence of `cancelled == 1` and is completely unknown when the order is placed.",
        "  - `delivery_time_min`: Total end-to-end delivery duration is only observed *after* the order completes (or is missing/truncated when cancelled), so it does not exist at order placement when the operations team decides whether to make a confirmation call.",
        "- **Resolution:** Both `refund_issued` and `delivery_time_min` are permanently removed from the feature set for all subsequent Stage 2 tasks.",
        "",
        "### Updated Order-Time Leakage Register (`orders.csv` Columns)",
        "",
        "| Column in `orders.csv` | Status | Order-Time Availability & Decision Reason |",
        "|---|---|---|",
        "| `order_id` | Excluded | Identifier only; no predictive signal across orders. |",
        "| `customer_id` | Excluded | Entity ID excluded to prevent ID memorization and support clean serving. |",
        "| `order_ts` | Transformed & excluded raw | Known at order placement; converted into `hour`, `is_peak_hour`, `hour_sin`, and `hour_cos`. |",
        "| `city` | Kept | Known at order placement; categorical feature (`drop=\"first\"` for logistic regression, full OHE for trees). |",
        "| `items` | Kept | Basket item count known at order checkout. |",
        "| `order_value_inr` | Kept | Order value known at checkout. |",
        "| `distance_km` | Kept | Delivery distance known at order placement. |",
        "| `prep_time_min` | Excluded | Actual realized kitchen prep time is not reliably known at order placement; restaurant-level `avg_prep_min` from `restaurants.csv` is used instead (same decision as Stage 1). |",
        "| `rider_load` | Kept | Active rider workload is known at order placement/dispatch time and reflects immediate delivery congestion (same decision as Stage 1). |",
        "| `weather` | Kept | Weather condition at order placement (and interacted with `distance_km`). |",
        "| `payment_mode` | Kept | Selected by the customer at order placement (e.g., COD vs. prepaid). |",
        "| `promo_used` | Kept | Known at order placement. |",
        "| `delivery_time_min` | **Excluded (Leaky / Post-outcome)** | **Newly excluded in Stage 2:** End-to-end delivery time is only realized after order completion (and correlates with cancellation state), never available at order time. |",
        "| `refund_issued` | **Excluded (Leaky / Post-outcome)** | **Newly excluded in Stage 2:** Post-cancellation/post-fulfillment financial outcome; directly leaks the `cancelled` target. |",
        "| `cancelled` | Excluded (Target) | Supervised binary classification target (`1` = cancelled, `0` = completed); must never appear in `X`. |",
    ])


def _build_leakfree_preprocessor(
    engineered_sample_df: pd.DataFrame,
    drop_first_ohe: bool,
) -> ColumnTransformer:
    """Build leak-free Stage 2 ColumnTransformer (drop='first' for linear, full OHE for trees)."""
    excluded_cols = {
        "order_id",
        "customer_id",
        "restaurant_id",
        "order_ts",
        "cancelled",
        "prep_time_min",
        "delivery_time_min",
        "refund_issued",
    }
    feature_cols = [c for c in engineered_sample_df.columns if c not in excluded_cols]

    cat_cols = [c for c in feature_cols if _is_categorical_series(engineered_sample_df[c])]
    num_cols = [c for c in feature_cols if c not in cat_cols]

    return ColumnTransformer(
        transformers=[
            (
                "num",
                Pipeline([
                    ("imputer", SimpleImputer(strategy="median")),
                    ("scaler", StandardScaler()),
                ]),
                num_cols,
            ),
            (
                "cat",
                Pipeline([
                    ("imputer", SimpleImputer(strategy="most_frequent")),
                    (
                        "ohe",
                        OneHotEncoder(
                            drop="first" if drop_first_ohe else None,
                            handle_unknown="ignore",
                        ),
                    ),
                ]),
                cat_cols,
            ),
        ],
        remainder="drop",
    )


def _build_leakfree_logreg_pipeline(
    freq_counts: dict[str, int],
    engineered_sample_df: pd.DataFrame,
    class_weight: str | dict[int, float] | None = None,
) -> Pipeline:
    """Build leak-free LogisticRegression pipeline with drop='first' one-hot encoding."""
    return Pipeline([
        ("features", make_feature_transformer(freq_counts)),
        ("preprocess", _build_leakfree_preprocessor(engineered_sample_df, drop_first_ohe=True)),
        (
            "model",
            LogisticRegression(
                class_weight=class_weight,
                max_iter=2000,
                random_state=42,
            ),
        ),
    ])


def _compute_metrics_and_hand_verify(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    threshold: float = 0.5,
) -> dict[str, object]:
    """Compute confusion matrix, library P/R/F1 at threshold, and exact hand-formula verification."""
    y_pred = (y_prob >= threshold).astype(int)
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    tn, fp, fn, tp = (int(cm[0, 0]), int(cm[0, 1]), int(cm[1, 0]), int(cm[1, 1]))

    lib_prec = float(precision_score(y_true, y_pred, zero_division=0))
    lib_rec = float(recall_score(y_true, y_pred, zero_division=0))
    lib_f1 = float(f1_score(y_true, y_pred, zero_division=0))

    hand_prec = float(tp / (tp + fp)) if (tp + fp) > 0 else 0.0
    hand_rec = float(tp / (tp + fn)) if (tp + fn) > 0 else 0.0
    hand_f1 = float((2.0 * hand_prec * hand_rec) / (hand_prec + hand_rec)) if (hand_prec + hand_rec) > 0 else 0.0

    assert np.isclose(hand_prec, lib_prec, atol=1e-12), f"Precision mismatch: {hand_prec} vs {lib_prec}"
    assert np.isclose(hand_rec, lib_rec, atol=1e-12), f"Recall mismatch: {hand_rec} vs {lib_rec}"
    assert np.isclose(hand_f1, lib_f1, atol=1e-12), f"F1 mismatch: {hand_f1} vs {lib_f1}"

    return {
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "tp": tp,
        "precision": lib_prec,
        "recall": lib_rec,
        "f1": lib_f1,
        "hand_precision": hand_prec,
        "hand_recall": hand_rec,
        "hand_f1": hand_f1,
        "verified_exact": True,
        "y_pred": y_pred,
    }


def run_task11(train_df: pd.DataFrame, test_df: pd.DataFrame) -> dict[str, object]:
    """Fit default and class-weighted LogisticRegression models and evaluate on test_df."""
    y_train = _encode_binary_target(train_df[TARGET_COL])
    y_test = _encode_binary_target(test_df[TARGET_COL])

    freq_counts = compute_restaurant_freq_counts(train_df)
    eng_sample = build_features(train_df.head(100), freq_counts=freq_counts)

    n_total = len(y_train)
    n_neg = int(np.sum(y_train == 0))
    n_pos = int(np.sum(y_train == 1))
    inv_freq_weights = {
        0: float(n_total / (2.0 * n_neg)),
        1: float(n_total / (2.0 * n_pos)),
    }

    default_pipe = _build_leakfree_logreg_pipeline(freq_counts, eng_sample, class_weight=None)
    default_pipe.fit(train_df, y_train)
    default_prob = default_pipe.predict_proba(test_df)[:, 1]
    default_stats = _compute_metrics_and_hand_verify(y_test, default_prob, threshold=0.5)

    weighted_pipe = _build_leakfree_logreg_pipeline(
        freq_counts, eng_sample, class_weight="balanced"
    )
    weighted_pipe.fit(train_df, y_train)
    weighted_prob = weighted_pipe.predict_proba(test_df)[:, 1]
    weighted_stats = _compute_metrics_and_hand_verify(y_test, weighted_prob, threshold=0.5)

    sample_rows: list[dict[str, object]] = []
    for i in range(min(5, len(y_test))):
        order_id_val = (
            test_df["order_id"].iloc[i] if "order_id" in test_df.columns else f"row_{i}"
        )
        p_def = float(default_prob[i])
        c_def = int(default_stats["y_pred"][i])  # type: ignore[index]
        p_wgt = float(weighted_prob[i])
        c_wgt = int(weighted_stats["y_pred"][i])  # type: ignore[index]
        sample_rows.append({
            "idx": i,
            "order_id": order_id_val,
            "actual": int(y_test[i]),
            "prob_default": p_def,
            "pred_default": c_def,
            "gap_default": abs(p_def - float(c_def)),
            "prob_weighted": p_wgt,
            "pred_weighted": c_wgt,
            "gap_weighted": abs(p_wgt - float(c_wgt)),
        })

    print(
        f"Stage 2 Task 11 complete | "
        f"Default (0.5): P={default_stats['precision']:.4f}, R={default_stats['recall']:.4f}, "
        f"F1={default_stats['f1']:.4f}, CM=[[TN={default_stats['tn']}, FP={default_stats['fp']}], "
        f"[FN={default_stats['fn']}, TP={default_stats['tp']}]] | "
        f"Balanced (0.5): P={weighted_stats['precision']:.4f}, R={weighted_stats['recall']:.4f}, "
        f"F1={weighted_stats['f1']:.4f}, CM=[[TN={weighted_stats['tn']}, FP={weighted_stats['fp']}], "
        f"[FN={weighted_stats['fn']}, TP={weighted_stats['tp']}]]"
    )

    return {
        "inv_freq_weights": inv_freq_weights,
        "default": default_stats,
        "weighted": weighted_stats,
        "sample_rows": sample_rows,
    }


def render_task11_md(res: dict[str, object]) -> str:
    inv_weights: dict[int, float] = res["inv_freq_weights"]  # type: ignore[assignment]
    d: dict[str, object] = res["default"]  # type: ignore[assignment]
    w: dict[str, object] = res["weighted"]  # type: ignore[assignment]
    samples: list[dict[str, object]] = res["sample_rows"]  # type: ignore[assignment]

    metrics_table = "\n".join([
        "| Model Variant (`threshold = 0.5`) | Confusion Matrix `[[TN, FP], [FN, TP]]` | Precision | Recall | F1 Score | Hand-Verified vs. CM |",
        "|---|---|---:|---:|---:|---|",
        f"| Default (`class_weight=None`) | `[[{d['tn']}, {d['fp']}], [{d['fn']}, {d['tp']}]]` | {float(d['precision']):.4f} | {float(d['recall']):.4f} | {float(d['f1']):.4f} | Verified (`P={float(d['hand_precision']):.4f}`, `R={float(d['hand_recall']):.4f}`, `F1={float(d['hand_f1']):.4f}`) |",
        f"| Inverse Class Weights (`class_weight='balanced'`) | `[[{w['tn']}, {w['fp']}], [{w['fn']}, {w['tp']}]]` | {float(w['precision']):.4f} | {float(w['recall']):.4f} | {float(w['f1']):.4f} | Verified (`P={float(w['hand_precision']):.4f}`, `R={float(w['hand_recall']):.4f}`, `F1={float(w['hand_f1']):.4f}`) |",
    ])

    sample_table = "\n".join([
        "| Test Row | `order_id` | Actual `cancelled` | Default `P(y=1)` | Default `ŷ` (`>=0.5`) | `|P - ŷ|` (Default) | Weighted `P(y=1)` | Weighted `ŷ` (`>=0.5`) | `|P - ŷ|` (Weighted) |",
        "|---:|---|---:|---:|---:|---:|---:|---:|---:|",
        *[
            f"| {int(r['idx'])} | `{r['order_id']}` | {int(r['actual'])} | "
            f"{float(r['prob_default']):.4f} | {int(r['pred_default'])} | {float(r['gap_default']):.4f} | "
            f"{float(r['prob_weighted']):.4f} | {int(r['pred_weighted'])} | {float(r['gap_weighted']):.4f} |"
            for r in samples
        ],
    ])

    return "\n".join([
        "## 3. Logistic Regression (Default vs. Inverse Class Weights)",
        "",
        "### Model Comparison at Default `0.5` Threshold",
        f"- **Inverse class frequency weights ($w_c = N / (K \\cdot n_c)$):** `class 0` (completed) weight = **{inv_weights[0]:.4f}**, `class 1` (cancelled) weight = **{inv_weights[1]:.4f}** (`class_weight='balanced'`).",
        "- **Hand verification from confusion matrix cells:** Computed directly as $\\text{Precision} = \\frac{TP}{TP + FP}$, $\\text{Recall} = \\frac{TP}{TP + FN}$, and $F_1 = \\frac{2 \\cdot \\text{Precision} \\cdot \\text{Recall}}{\\text{Precision} + \\text{Recall}}$, with `assert np.isclose(...)` confirming exact equality to `sklearn.metrics` outputs.",
        "",
        metrics_table,
        "",
        "### Five Test Orders: Class Predictions (`ŷ`) vs. Predicted Probabilities (`P(y=1)`)",
        "- A predicted probability `P(y=1)` is a continuous risk score in `[0, 1]`, whereas the discrete class prediction `ŷ` thresholds that score at `0.5` (`1` if `P(y=1) >= 0.5`, else `0`), creating a rounding/thresholding gap `|P(y=1) - ŷ|`.",
        "",
        sample_table,
    ])


def run_task12(train_df: pd.DataFrame) -> dict[str, object]:
    """Compare 5 imbalance-handling approaches using identical StratifiedKFold(5, shuffle=True, random_state=42)."""
    y_train = _encode_binary_target(train_df[TARGET_COL])
    freq_counts = compute_restaurant_freq_counts(train_df)
    eng_sample = build_features(train_df.head(100), freq_counts=freq_counts)

    n_neg = int(np.sum(y_train == 0))
    n_pos = int(np.sum(y_train == 1))
    scale_pos_weight = float(n_neg / n_pos)

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    scoring = {
        "precision": make_scorer(precision_score, zero_division=0),
        "recall": "recall",
        "f1": make_scorer(f1_score, zero_division=0),
        "pr_auc": "average_precision",
        "roc_auc": "roc_auc",
    }

    approaches: list[tuple[str, str, object]] = [
        (
            "a",
            "(a) LogisticRegression (default)",
            Pipeline([
                ("features", make_feature_transformer(freq_counts)),
                ("preprocess", _build_leakfree_preprocessor(eng_sample, drop_first_ohe=True)),
                ("model", LogisticRegression(max_iter=2000, random_state=42)),
            ]),
        ),
        (
            "b",
            "(b) LogisticRegression (class_weight='balanced')",
            Pipeline([
                ("features", make_feature_transformer(freq_counts)),
                ("preprocess", _build_leakfree_preprocessor(eng_sample, drop_first_ohe=True)),
                ("model", LogisticRegression(class_weight="balanced", max_iter=2000, random_state=42)),
            ]),
        ),
        (
            "c",
            "(c) LogisticRegression + SMOTE (in-fold ImbPipeline)",
            ImbPipeline([
                ("features", make_feature_transformer(freq_counts)),
                ("preprocess", _build_leakfree_preprocessor(eng_sample, drop_first_ohe=True)),
                ("smote", SMOTE(random_state=42)),
                ("model", LogisticRegression(max_iter=2000, random_state=42)),
            ]),
        ),
        (
            "d",
            "(d) RandomForestClassifier (class_weight='balanced')",
            Pipeline([
                ("features", make_feature_transformer(freq_counts)),
                ("preprocess", _build_leakfree_preprocessor(eng_sample, drop_first_ohe=False)),
                (
                    "model",
                    RandomForestClassifier(
                        n_estimators=300,
                        class_weight="balanced",
                        n_jobs=-1,
                        random_state=42,
                    ),
                ),
            ]),
        ),
        (
            "e",
            f"(e) XGBClassifier (scale_pos_weight={scale_pos_weight:.2f})",
            Pipeline([
                ("features", make_feature_transformer(freq_counts)),
                ("preprocess", _build_leakfree_preprocessor(eng_sample, drop_first_ohe=False)),
                (
                    "model",
                    XGBClassifier(
                        n_estimators=200,
                        learning_rate=0.05,
                        max_depth=5,
                        subsample=0.8,
                        colsample_bytree=0.8,
                        scale_pos_weight=scale_pos_weight,
                        eval_metric="logloss",
                        n_jobs=-1,
                        random_state=42,
                    ),
                ),
            ]),
        ),
    ]

    results_rows: list[dict[str, object]] = []
    for key, label, pipe in approaches:
        cv_out = cross_validate(
            pipe,
            train_df,
            y_train,
            cv=cv,
            scoring=scoring,
            n_jobs=1,
            error_score="raise",
        )
        pr_scores = np.asarray(cv_out["test_pr_auc"], dtype=float)
        results_rows.append({
            "key": key,
            "label": label,
            "precision_mean": float(np.mean(cv_out["test_precision"])),
            "recall_mean": float(np.mean(cv_out["test_recall"])),
            "f1_mean": float(np.mean(cv_out["test_f1"])),
            "pr_auc_mean": float(np.mean(pr_scores)),
            "pr_auc_std": float(np.std(pr_scores, ddof=1)),
            "roc_auc_mean": float(np.mean(cv_out["test_roc_auc"])),
        })

    ranked = sorted(results_rows, key=lambda r: float(r["pr_auc_mean"]), reverse=True)
    best = ranked[0]
    runner_up = ranked[1]

    pr_gap = float(best["pr_auc_mean"]) - float(runner_up["pr_auc_mean"])
    best_fold_std = float(best["pr_auc_std"])
    is_near_tie = bool(pr_gap < best_fold_std)

    print(
        f"Stage 2 Task 12 complete | Best by 5-fold PR-AUC: {best['label']} "
        f"(PR-AUC={float(best['pr_auc_mean']):.4f} +/- {best_fold_std:.4f}) | "
        f"Runner-up: {runner_up['label']} (PR-AUC={float(runner_up['pr_auc_mean']):.4f}) | "
        f"near_tie (<1 SD)={is_near_tie}"
    )

    return {
        "rows": results_rows,
        "best": best,
        "runner_up": runner_up,
        "pr_gap": pr_gap,
        "is_near_tie": is_near_tie,
        "scale_pos_weight": scale_pos_weight,
    }


def render_task12_md(res: dict[str, object]) -> str:
    rows: list[dict[str, object]] = res["rows"]  # type: ignore[assignment]
    best: dict[str, object] = res["best"]  # type: ignore[assignment]
    runner_up: dict[str, object] = res["runner_up"]  # type: ignore[assignment]
    pr_gap = float(res["pr_gap"])
    best_std = float(best["pr_auc_std"])
    is_near_tie = bool(res["is_near_tie"])

    table = "\n".join([
        "| Approach | Mean CV Precision | Mean CV Recall | Mean CV F1 | Mean CV PR-AUC | PR-AUC Fold SD | Mean CV ROC-AUC |",
        "|---|---:|---:|---:|---:|---:|---:|",
        *[
            f"| {'**' + str(r['label']) + '**' if r['key'] == best['key'] else str(r['label'])} | "
            f"{float(r['precision_mean']):.4f} | {float(r['recall_mean']):.4f} | "
            f"{float(r['f1_mean']):.4f} | **{float(r['pr_auc_mean']):.4f}** | "
            f"{float(r['pr_auc_std']):.4f} | {float(r['roc_auc_mean']):.4f} |"
            for r in rows
        ],
    ])

    near_tie_note = (
        f"**Near-tie observed (< 1 fold SD):** The top two approaches—**{best['label']}** "
        f"(mean PR-AUC = **{float(best['pr_auc_mean']):.4f}**, fold SD = **{best_std:.4f}**) and "
        f"**{runner_up['label']}** (mean PR-AUC = **{float(runner_up['pr_auc_mean']):.4f}**, "
        f"fold SD = **{float(runner_up['pr_auc_std']):.4f}**) — differ by only **{pr_gap:.4f}**, which is less than "
        f"one fold standard deviation (`{best_std:.4f}`). Following the stated selection criterion, "
        f"**{best['label']}** is selected as the top approach by highest mean cross-validated PR-AUC."
        if is_near_tie
        else f"The top approach is **{best['label']}** (mean PR-AUC = **{float(best['pr_auc_mean']):.4f}** $\\pm$ **{best_std:.4f}**), exceeding runner-up **{runner_up['label']}** (**{float(runner_up['pr_auc_mean']):.4f}**) by **{pr_gap:.4f}**."
    )

    return "\n".join([
        "## 4. Resampling & Imbalance Handling Inside Stratified 5-Fold CV",
        "",
        "### Validation Setup & Leak-Free Oversampling Protocol",
        f"- **Cross-validation splits:** Shared `StratifiedKFold(n_splits=5, shuffle=True, random_state=42)` across all five approaches on `train_imputed.csv` (`test_imputed.csv` untouched).",
        "- **In-fold resampling:** For approach `(c)`, `SMOTE` is wrapped inside `imblearn.pipeline.Pipeline` after preprocessing so synthetic minority examples are generated **strictly within each training fold**, never touching validation folds or the held-out test set.",
        f"- **Tree class-imbalance scaling:** Approach `(d)` uses `RandomForestClassifier(class_weight='balanced')` with full one-hot encoding, and approach `(e)` sets `scale_pos_weight = (y == 0).sum() / (y == 1).sum() = {float(res['scale_pos_weight']):.4f}`.",
        "",
        "### Stratified 5-Fold Cross-Validation Comparison",
        "",
        table,
        "",
        "### Model Selection by Mean Cross-Validated PR-AUC",
        near_tie_note,
    ])


def run_task13(train_df: pd.DataFrame, test_df: pd.DataFrame) -> dict[str, object]:
    """Fit unpruned and pruned Gini decision trees, verify root Gini by hand, and export rules."""
    y_train = _encode_binary_target(train_df[TARGET_COL])
    y_test = _encode_binary_target(test_df[TARGET_COL])

    freq_counts = compute_restaurant_freq_counts(train_df)
    eng_sample = build_features(train_df.head(100), freq_counts=freq_counts)

    n_train = float(len(y_train))
    p0 = float(np.sum(y_train == 0)) / n_train
    p1 = float(np.sum(y_train == 1)) / n_train
    hand_root_gini = float(1.0 - (p0 ** 2 + p1 ** 2))

    unpruned_pipe = Pipeline([
        ("features", make_feature_transformer(freq_counts)),
        ("preprocess", _build_leakfree_preprocessor(eng_sample, drop_first_ohe=False)),
        (
            "model",
            DecisionTreeClassifier(
                criterion="gini",
                max_depth=None,
                random_state=42,
            ),
        ),
    ])
    unpruned_pipe.fit(train_df, y_train)

    unpruned_tree: DecisionTreeClassifier = unpruned_pipe.named_steps["model"]
    lib_root_gini = float(unpruned_tree.tree_.impurity[0])
    assert abs(hand_root_gini - lib_root_gini) <= 1e-9, (
        f"Root Gini mismatch: hand={hand_root_gini:.12f} vs lib={lib_root_gini:.12f}"
    )

    unpruned_train_prob = unpruned_pipe.predict_proba(train_df)[:, 1]
    unpruned_test_prob = unpruned_pipe.predict_proba(test_df)[:, 1]
    unpruned_train_pr_auc = float(average_precision_score(y_train, unpruned_train_prob))
    unpruned_test_pr_auc = float(average_precision_score(y_test, unpruned_test_prob))
    unpruned_gap = float(unpruned_train_pr_auc - unpruned_test_pr_auc)

    pruned_pipe = Pipeline([
        ("features", make_feature_transformer(freq_counts)),
        ("preprocess", _build_leakfree_preprocessor(eng_sample, drop_first_ohe=False)),
        (
            "model",
            DecisionTreeClassifier(
                criterion="gini",
                max_depth=4,
                min_samples_leaf=20,
                random_state=42,
            ),
        ),
    ])
    pruned_pipe.fit(train_df, y_train)

    pruned_tree: DecisionTreeClassifier = pruned_pipe.named_steps["model"]
    pruned_prep: ColumnTransformer = pruned_pipe.named_steps["preprocess"]
    feature_names = list(pruned_prep.get_feature_names_out())

    pruned_train_prob = pruned_pipe.predict_proba(train_df)[:, 1]
    pruned_test_prob = pruned_pipe.predict_proba(test_df)[:, 1]
    pruned_train_pr_auc = float(average_precision_score(y_train, pruned_train_prob))
    pruned_test_pr_auc = float(average_precision_score(y_test, pruned_test_prob))
    pruned_gap = float(pruned_train_pr_auc - pruned_test_pr_auc)
    gap_change = float(pruned_gap - unpruned_gap)

    tree_rules_text = export_text(
        pruned_tree,
        feature_names=feature_names,
        max_depth=4,
    )

    print(
        f"Stage 2 Task 13 complete | Root Gini (hand={hand_root_gini:.6f}, lib={lib_root_gini:.6f}, diff<=1e-9) | "
        f"Unpruned PR-AUC (train={unpruned_train_pr_auc:.4f}, test={unpruned_test_pr_auc:.4f}, gap={unpruned_gap:+.4f}) | "
        f"Pruned PR-AUC (train={pruned_train_pr_auc:.4f}, test={pruned_test_pr_auc:.4f}, gap={pruned_gap:+.4f}, "
        f"gap_change={gap_change:+.4f})"
    )

    return {
        "p0": p0,
        "p1": p1,
        "hand_root_gini": hand_root_gini,
        "lib_root_gini": lib_root_gini,
        "unpruned_depth": int(unpruned_tree.get_depth()),
        "unpruned_leaves": int(unpruned_tree.get_n_leaves()),
        "unpruned_train_pr_auc": unpruned_train_pr_auc,
        "unpruned_test_pr_auc": unpruned_test_pr_auc,
        "unpruned_gap": unpruned_gap,
        "pruned_max_depth": 4,
        "pruned_min_samples_leaf": 20,
        "pruned_depth": int(pruned_tree.get_depth()),
        "pruned_leaves": int(pruned_tree.get_n_leaves()),
        "pruned_train_pr_auc": pruned_train_pr_auc,
        "pruned_test_pr_auc": pruned_test_pr_auc,
        "pruned_gap": pruned_gap,
        "gap_change": gap_change,
        "tree_rules_text": tree_rules_text,
    }


def render_task13_md(res: dict[str, object]) -> str:
    hand_gini = float(res["hand_root_gini"])
    lib_gini = float(res["lib_root_gini"])
    p0 = float(res["p0"])
    p1 = float(res["p1"])
    gap_change = float(res["gap_change"])
    unpruned_gap = float(res["unpruned_gap"])
    pruned_gap = float(res["pruned_gap"])

    summary_table = "\n".join([
        "| Decision Tree Variant | Growth / Pruning Control | Tree Depth (Leaves) | Train PR-AUC | Test PR-AUC | Train–Test Gap (`Train - Test`) |",
        "|---|---|---:|---:|---:|---:|",
        f"| Unpruned (`criterion='gini'`) | `max_depth=None` | {int(res['unpruned_depth'])} ({int(res['unpruned_leaves'])}) | {float(res['unpruned_train_pr_auc']):.4f} | {float(res['unpruned_test_pr_auc']):.4f} | {unpruned_gap:+.4f} |",
        f"| Pruned (`criterion='gini'`) | `max_depth={int(res['pruned_max_depth'])}`, `min_samples_leaf={int(res['pruned_min_samples_leaf'])}` | {int(res['pruned_depth'])} ({int(res['pruned_leaves'])}) | {float(res['pruned_train_pr_auc']):.4f} | {float(res['pruned_test_pr_auc']):.4f} | {pruned_gap:+.4f} |",
    ])

    gap_direction = (
        f"narrowed by **{abs(gap_change):.4f}** (`{gap_change:+.4f}`, from `{unpruned_gap:+.4f}` to `{pruned_gap:+.4f}`), reducing overfitting on the training set."
        if gap_change < 0
        else f"shifted by **`{gap_change:+.4f}`** (from `{unpruned_gap:+.4f}` to `{pruned_gap:+.4f}`)."
    )

    rules_block = str(res["tree_rules_text"]).rstrip()

    return "\n".join([
        "## 5. Interpretable Decision Tree & Pruning",
        "",
        "### Root Node Gini Impurity Verification",
        f"- **Formula:** $G = 1 - \\sum_{{k \\in \\{{0, 1\\}}}} p_k^2 = 1 - ({p0:.6f}^2 + {p1:.6f}^2)$.",
        f"- **Hand-calculated root Gini:** **{hand_gini:.6f}** vs. library root Gini (`tree_.impurity[0]`): **{lib_gini:.6f}** (difference = `{abs(hand_gini - lib_gini):.2e}`, verified within `1e-9`).",
        "",
        "### Unpruned vs. Pruned Decision Tree PR-AUC",
        "",
        summary_table,
        "",
        f"- **Train–test gap change:** Pruning (`max_depth=4`, `min_samples_leaf=20`) caused the train–test PR-AUC gap to {gap_direction}",
        "",
        "### Pruned Decision Tree Rules (Depth $\\le$ 4)",
        "",
        "```text",
        rules_block,
        "```",
    ])


def _compute_cost_and_metrics(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    threshold: float,
) -> dict[str, object]:
    """Compute cost per 1,000 orders, recall, precision, F1, and confusion matrix at threshold."""
    y_pred = (y_prob >= threshold).astype(int)
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    tn, fp, fn, tp = (int(cm[0, 0]), int(cm[0, 1]), int(cm[1, 0]), int(cm[1, 1]))

    n_orders = max(int(len(y_true)), 1)
    total_cost_inr = (COST_FN_INR * fn) + (COST_FP_INR * fp)
    cost_per_1000_inr = float((total_cost_inr / n_orders) * 1000.0)

    precision = float(precision_score(y_true, y_pred, zero_division=0))
    recall = float(recall_score(y_true, y_pred, zero_division=0))
    f1 = float(f1_score(y_true, y_pred, zero_division=0))

    return {
        "threshold": float(threshold),
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "tp": tp,
        "total_cost_inr": float(total_cost_inr),
        "cost_per_1000_inr": cost_per_1000_inr,
        "precision": precision,
        "recall": recall,
        "f1": f1,
    }


def _build_chosen_cancel_pipeline(
    best_key: str,
    freq_counts: dict[str, int],
    engineered_sample_df: pd.DataFrame,
    scale_pos_weight: float,
):
    """Instantiate the best-performing pipeline selected in Task 12."""
    if best_key == "b":
        return Pipeline([
            ("features", make_feature_transformer(freq_counts)),
            ("preprocess", _build_leakfree_preprocessor(engineered_sample_df, drop_first_ohe=True)),
            ("model", LogisticRegression(class_weight="balanced", max_iter=2000, random_state=42)),
        ])
    if best_key == "c":
        return ImbPipeline([
            ("features", make_feature_transformer(freq_counts)),
            ("preprocess", _build_leakfree_preprocessor(engineered_sample_df, drop_first_ohe=True)),
            ("smote", SMOTE(random_state=42)),
            ("model", LogisticRegression(max_iter=2000, random_state=42)),
        ])
    if best_key == "d":
        return Pipeline([
            ("features", make_feature_transformer(freq_counts)),
            ("preprocess", _build_leakfree_preprocessor(engineered_sample_df, drop_first_ohe=False)),
            (
                "model",
                RandomForestClassifier(
                    n_estimators=300,
                    class_weight="balanced",
                    n_jobs=-1,
                    random_state=42,
                ),
            ),
        ])
    if best_key == "e":
        return Pipeline([
            ("features", make_feature_transformer(freq_counts)),
            ("preprocess", _build_leakfree_preprocessor(engineered_sample_df, drop_first_ohe=False)),
            (
                "model",
                XGBClassifier(
                    n_estimators=200,
                    learning_rate=0.05,
                    max_depth=5,
                    subsample=0.8,
                    colsample_bytree=0.8,
                    scale_pos_weight=scale_pos_weight,
                    eval_metric="logloss",
                    n_jobs=-1,
                    random_state=42,
                ),
            ),
        ])
    return Pipeline([
        ("features", make_feature_transformer(freq_counts)),
        ("preprocess", _build_leakfree_preprocessor(engineered_sample_df, drop_first_ohe=True)),
        ("model", LogisticRegression(max_iter=2000, random_state=42)),
    ])


def run_task14(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    task12_res: dict[str, object],
    threshold_path: Path = CANCEL_THRESHOLD_PATH,
) -> dict[str, object]:
    """Sweep OOF thresholds [0.05..0.95] by cost per 1,000 orders, save JSON, and evaluate test set."""
    y_train = _encode_binary_target(train_df[TARGET_COL])
    y_test = _encode_binary_target(test_df[TARGET_COL])

    freq_counts = compute_restaurant_freq_counts(train_df)
    eng_sample = build_features(train_df.head(100), freq_counts=freq_counts)

    best_info: dict[str, object] = task12_res["best"]  # type: ignore[assignment]
    best_key = str(best_info["key"])
    best_label = str(best_info["label"])
    scale_pos_weight = float(task12_res.get("scale_pos_weight", 1.0))

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    oof_pipe = _build_chosen_cancel_pipeline(best_key, freq_counts, eng_sample, scale_pos_weight)
    oof_probs = cross_val_predict(
        oof_pipe,
        train_df,
        y_train,
        cv=cv,
        method="predict_proba",
        n_jobs=1,
    )[:, 1]

    thresholds = [round(float(t), 2) for t in np.arange(0.05, 0.951, 0.01)]
    sweep_rows: list[dict[str, object]] = []
    for thr in thresholds:
        stats = _compute_cost_and_metrics(y_train, oof_probs, threshold=thr)
        sweep_rows.append({
            "threshold": thr,
            "cost_per_1000_inr": float(stats["cost_per_1000_inr"]),
            "precision": float(stats["precision"]),
            "recall": float(stats["recall"]),
            "fp": int(stats["fp"]),
            "fn": int(stats["fn"]),
        })

    best_sweep = min(sweep_rows, key=lambda r: float(r["cost_per_1000_inr"]))
    tuned_threshold = float(best_sweep["threshold"])
    oof_best_cost = float(best_sweep["cost_per_1000_inr"])
    oof_default_stats = _compute_cost_and_metrics(y_train, oof_probs, threshold=0.5)

    threshold_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "chosen_approach": best_label,
        "threshold": tuned_threshold,
        "cost_fn_inr": COST_FN_INR,
        "cost_fp_inr": COST_FP_INR,
        "cost_unit": "INR per 1,000 orders",
        "oof_expected_cost_per_1000_inr": round(oof_best_cost, 4),
        "oof_default_0_5_cost_per_1000_inr": round(float(oof_default_stats["cost_per_1000_inr"]), 4),
    }
    threshold_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    final_pipe = _build_chosen_cancel_pipeline(best_key, freq_counts, eng_sample, scale_pos_weight)
    final_pipe.fit(train_df, y_train)
    test_probs = final_pipe.predict_proba(test_df)[:, 1]

    test_tuned = _compute_cost_and_metrics(y_test, test_probs, threshold=tuned_threshold)
    test_default = _compute_cost_and_metrics(y_test, test_probs, threshold=0.5)

    print(
        f"Stage 2 Task 14 complete | Chosen model={best_label} | "
        f"Tuned threshold={tuned_threshold:.2f} (OOF cost={oof_best_cost:.2f} INR/1k) | "
        f"Test @ {tuned_threshold:.2f}: cost={float(test_tuned['cost_per_1000_inr']):.2f} INR/1k, "
        f"R={float(test_tuned['recall']):.4f}, P={float(test_tuned['precision']):.4f}, "
        f"CM=[[TN={test_tuned['tn']}, FP={test_tuned['fp']}], [FN={test_tuned['fn']}, TP={test_tuned['tp']}]] | "
        f"Test @ 0.50: cost={float(test_default['cost_per_1000_inr']):.2f} INR/1k, "
        f"R={float(test_default['recall']):.4f}, P={float(test_default['precision']):.4f}, "
        f"CM=[[TN={test_default['tn']}, FP={test_default['fp']}], [FN={test_default['fn']}, TP={test_default['tp']}]]"
    )

    return {
        "chosen_label": best_label,
        "tuned_threshold": tuned_threshold,
        "oof_best_cost_per_1000_inr": oof_best_cost,
        "oof_default_cost_per_1000_inr": float(oof_default_stats["cost_per_1000_inr"]),
        "n_sweep_thresholds": len(thresholds),
        "threshold_rel_path": str(threshold_path.relative_to(PROJECT_ROOT)),
        "test_tuned": test_tuned,
        "test_default": test_default,
        "sweep_rows": sweep_rows,
    }


def render_task14_md(res: dict[str, object]) -> str:
    tuned_thr = float(res["tuned_threshold"])
    oof_best_cost = float(res["oof_best_cost_per_1000_inr"])
    oof_def_cost = float(res["oof_default_cost_per_1000_inr"])
    tt: dict[str, object] = res["test_tuned"]  # type: ignore[assignment]
    td: dict[str, object] = res["test_default"]  # type: ignore[assignment]

    comparison_table = "\n".join([
        "| Decision Threshold | Expected Cost (INR / 1,000 orders) | Recall | Precision | Confusion Matrix `[[TN, FP], [FN, TP]]` |",
        "|---|---:|---:|---:|---|",
        f"| **Tuned (`{tuned_thr:.2f}`)** | **{float(tt['cost_per_1000_inr']):.2f}** | **{float(tt['recall']):.4f}** | **{float(tt['precision']):.4f}** | `[[{tt['tn']}, {tt['fp']}], [{tt['fn']}, {tt['tp']}]]` |",
        f"| Default (`0.50`) | {float(td['cost_per_1000_inr']):.2f} | {float(td['recall']):.4f} | {float(td['precision']):.4f} | `[[{td['tn']}, {td['fp']}], [{td['fn']}, {td['tp']}]]` |",
    ])

    return "\n".join([
        "## 6. Threshold Tuning by Business Cost",
        "",
        "### Out-of-Fold Cost Sweep & Saved Threshold",
        f"- **Model & OOF probabilities:** Generated 5-fold stratified out-of-fold predicted probabilities on `train_imputed.csv` for **{res['chosen_label']}** (`test_imputed.csv` untouched during tuning).",
        f"- **Cost sweep (`0.05` to `0.95`, step `0.01`, {int(res['n_sweep_thresholds'])} thresholds):** Evaluated `Cost per 1,000 orders = ((120 * FN + 15 * FP) / N) * 1000`, selecting threshold **`{tuned_thr:.2f}`** with minimum OOF cost of **{oof_best_cost:.2f} INR / 1,000 orders** (vs. **{oof_def_cost:.2f} INR / 1,000 orders** at `0.50`).",
        f"- **Artefact saved:** Threshold **`{tuned_thr:.2f}`** written to `{res['threshold_rel_path']}`.",
        "",
        "### Held-Out Test Set Evaluation: Tuned Threshold vs. `0.50`",
        "",
        comparison_table,
    ])


def _compute_tree_shap_and_base(
    xgb_model: XGBClassifier,
    X_proc: np.ndarray,
    feature_names: list[str],
) -> tuple[np.ndarray, float]:
    """Return (shap_values_2d, expected_raw_margin_base_value) for XGBClassifier."""
    X_dense = X_proc.toarray() if hasattr(X_proc, "toarray") else np.asarray(X_proc, dtype=float)

    try:
        import shap  # type: ignore

        explainer = shap.TreeExplainer(xgb_model)
        raw_shap = explainer.shap_values(X_dense)
        if isinstance(raw_shap, list):
            shap_arr = np.asarray(raw_shap[1] if len(raw_shap) > 1 else raw_shap[0], dtype=float)
        else:
            shap_arr = np.asarray(raw_shap, dtype=float)
            if shap_arr.ndim == 3:
                shap_arr = shap_arr[:, :, -1]

        ev = explainer.expected_value
        if isinstance(ev, (list, tuple, np.ndarray)):
            ev_arr = np.asarray(ev, dtype=float).ravel()
            base_val = float(ev_arr[1] if ev_arr.size > 1 else ev_arr[0])
        else:
            base_val = float(ev)

        if shap_arr.shape == (X_dense.shape[0], len(feature_names)):
            return shap_arr, base_val
    except Exception:
        pass

    import xgboost as xgb  # type: ignore

    booster = xgb_model.get_booster()
    dmat = xgb.DMatrix(X_dense, feature_names=feature_names)
    contribs = booster.predict(dmat, pred_contribs=True)
    contribs_arr = np.asarray(contribs, dtype=float)
    shap_arr = contribs_arr[:, :-1]
    base_val = float(contribs_arr[0, -1])
    return shap_arr, base_val


def _ops_manager_sentence(
    order_label: str,
    prob_val: float,
    margin_val: float,
    top3_items: list[dict[str, object]],
) -> str:
    """Write one clear plain-language sentence for an operations manager."""
    drivers = ", ".join(
        f"{item['feature']} ({'pushes risk up' if float(item['shap_val']) >= 0 else 'pulls risk down'} by {abs(float(item['shap_val'])):.3f})"
        for item in top3_items
    )
    if prob_val >= 0.50:
        action = "worth a proactive confirmation call before rider dispatch"
    elif prob_val >= 0.15:
        action = "moderate risk—monitor dispatch closely without rushing unnecessary calls"
    else:
        action = "low cancellation risk—safe to dispatch normally without a confirmation call"
    return (
        f"{order_label} has a {prob_val:.1%} predicted cancellation chance (raw log-odds margin {margin_val:+.3f}), "
        f"mainly driven by {drivers}, making it {action}."
    )


def run_task15(train_df: pd.DataFrame, test_df: pd.DataFrame) -> dict[str, object]:
    """Compute SHAP explanations for XGBoost on test_df and verify margin additivity."""
    y_train = _encode_binary_target(train_df[TARGET_COL])
    y_test = _encode_binary_target(test_df[TARGET_COL])

    freq_counts = compute_restaurant_freq_counts(train_df)
    eng_sample = build_features(train_df.head(100), freq_counts=freq_counts)

    n_neg = int(np.sum(y_train == 0))
    n_pos = int(np.sum(y_train == 1))
    scale_pos_weight = float(n_neg / max(n_pos, 1))

    feat_step = make_feature_transformer(freq_counts)
    prep = _build_leakfree_preprocessor(eng_sample, drop_first_ohe=False)

    X_train_proc = prep.fit_transform(feat_step.transform(train_df))
    X_test_proc = prep.transform(feat_step.transform(test_df))
    feature_names = list(prep.get_feature_names_out())

    xgb_model = XGBClassifier(
        n_estimators=200,
        learning_rate=0.05,
        max_depth=5,
        subsample=0.8,
        colsample_bytree=0.8,
        scale_pos_weight=scale_pos_weight,
        eval_metric="logloss",
        n_jobs=-1,
        random_state=42,
    )
    xgb_model.fit(X_train_proc, y_train)

    test_probs = np.asarray(xgb_model.predict_proba(X_test_proc)[:, 1], dtype=float)
    test_margins = np.asarray(xgb_model.predict(X_test_proc, output_margin=True), dtype=float)

    shap_vals, base_value = _compute_tree_shap_and_base(xgb_model, X_test_proc, feature_names)

    mean_abs_shap = np.mean(np.abs(shap_vals), axis=0)
    top5_idx = np.argsort(mean_abs_shap)[::-1][:5]
    top5_global = [
        {
            "rank": rank_i,
            "feature": feature_names[int(idx)],
            "mean_abs_shap": float(mean_abs_shap[int(idx)]),
        }
        for rank_i, idx in enumerate(top5_idx, start=1)
    ]

    high_idx = int(np.argmax(test_probs))
    low_idx = int(np.argmin(test_probs))
    median_prob = float(np.median(test_probs))
    median_idx = int(np.argmin(np.abs(test_probs - median_prob)))

    selected_orders = [
        ("Highest predicted risk order", high_idx),
        ("Median predicted risk order", median_idx),
        ("Lowest predicted risk order", low_idx),
    ]

    order_explanations: list[dict[str, object]] = []
    for role_label, row_i in selected_orders:
        row_shap = shap_vals[row_i]
        raw_margin = float(test_margins[row_i])
        prob_val = float(test_probs[row_i])
        reconstructed_margin = float(base_value + np.sum(row_shap))
        diff = abs(reconstructed_margin - raw_margin)

        assert diff <= 1e-4, (
            f"SHAP additivity failed on {role_label} (row {row_i}): "
            f"base + sum(SHAP)={reconstructed_margin:.6f} vs margin={raw_margin:.6f} (diff={diff:.2e})"
        )

        top3_order_idx = np.argsort(np.abs(row_shap))[::-1][:3]
        top3_contribs = [
            {
                "rank": r_i,
                "feature": feature_names[int(f_idx)],
                "shap_val": float(row_shap[int(f_idx)]),
                "sign": "+" if float(row_shap[int(f_idx)]) >= 0 else "-",
            }
            for r_i, f_idx in enumerate(top3_order_idx, start=1)
        ]

        order_id_val = (
            str(test_df["order_id"].iloc[row_i]) if "order_id" in test_df.columns else f"test_row_{row_i}"
        )
        sentence = _ops_manager_sentence(role_label, prob_val, raw_margin, top3_contribs)

        order_explanations.append({
            "role": role_label,
            "row_idx": row_i,
            "order_id": order_id_val,
            "actual_cancelled": int(y_test[row_i]),
            "prob": prob_val,
            "raw_margin": raw_margin,
            "base_value": base_value,
            "shap_sum": float(np.sum(row_shap)),
            "reconstructed_margin": reconstructed_margin,
            "abs_diff": diff,
            "top3": top3_contribs,
            "ops_sentence": sentence,
        })

    print(
        f"Stage 2 Task 15 complete | base_value={base_value:+.4f} | "
        f"Top global SHAP feature: {top5_global[0]['feature']} ({top5_global[0]['mean_abs_shap']:.4f}) | "
        f"Verified 3 orders (max margin diff={max(float(o['abs_diff']) for o in order_explanations):.2e} <= 1e-4)"
    )

    return {
        "scale_pos_weight": scale_pos_weight,
        "base_value": base_value,
        "top5_global": top5_global,
        "order_explanations": order_explanations,
    }


def render_task15_md(res: dict[str, object]) -> str:
    base_val = float(res["base_value"])
    top5: list[dict[str, object]] = res["top5_global"]  # type: ignore[assignment]
    orders: list[dict[str, object]] = res["order_explanations"]  # type: ignore[assignment]

    global_table = "\n".join([
        "| Rank | Feature | Mean `|SHAP|` (Log-Odds Margin) |",
        "|---:|---|---:|",
        *[
            f"| {int(row['rank'])} | `{row['feature']}` | {float(row['mean_abs_shap']):.4f} |"
            for row in top5
        ],
    ])

    order_blocks: list[str] = []
    for o in orders:
        top3: list[dict[str, object]] = o["top3"]  # type: ignore[assignment]
        drivers_md = "; ".join(
            f"`{t['feature']}` (`{float(t['shap_val']):+.4f}`)"
            for t in top3
        )
        order_blocks.extend([
            f"#### {o['role']} (`order_id`: `{o['order_id']}`, test row `{int(o['row_idx'])}`, actual `cancelled={int(o['actual_cancelled'])}`)",
            f"- **Predicted probability & raw margin:** `P(y=1) = {float(o['prob']):.4f}`, raw margin `predict(..., output_margin=True) = {float(o['raw_margin']):+.4f}`.",
            f"- **Base value & additivity check:** Base value = `{base_val:+.4f}`, sum of all SHAP values = `{float(o['shap_sum']):+.4f}`, `base + sum(SHAP) = {float(o['reconstructed_margin']):+.4f}` (error = `{float(o['abs_diff']):.2e}` $\\le$ `1e-4`).",
            f"- **Top 3 feature contributions:** {drivers_md}.",
            f"- **Operations summary:** {o['ops_sentence']}",
            "",
        ])

    return "\n".join([
        "## 7. Model Explanation with SHAP (`XGBClassifier`)",
        "",
        "### Global Feature Importance (Top 5 by Mean `|SHAP|`)",
        f"- **Explainer & margin scale:** Computed tree SHAP values on the leak-free test set in raw log-odds margin space (`output_margin=True`), with model base value = **`{base_val:+.4f}`** (`scale_pos_weight = {float(res['scale_pos_weight']):.4f}`).",
        "",
        global_table,
        "",
        "### Individual Order Explanations (Highest, Median, and Lowest Risk)",
        "",
        *order_blocks,
    ]).rstrip()


def _compute_sha256_file(file_path: Path) -> str:
    """Compute lowercase 64-character SHA-256 hex digest of a file."""
    hasher = hashlib.sha256()
    with file_path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def run_task16(
    train_df: pd.DataFrame,
    task12_res: dict[str, object],
    task14_res: dict[str, object],
    output_path: Path = CANCEL_MODEL_PATH,
) -> dict[str, object]:
    """Fit final leak-free cancellation pipeline on train_df, save (<25 MB), and hash it."""
    y_train = _encode_binary_target(train_df[TARGET_COL])
    freq_counts = compute_restaurant_freq_counts(train_df)
    eng_sample = build_features(train_df.head(100), freq_counts=freq_counts)

    best_info: dict[str, object] = task12_res["best"]  # type: ignore[assignment]
    best_key = str(best_info["key"])
    best_label = str(best_info["label"])
    scale_pos_weight = float(task12_res.get("scale_pos_weight", 1.0))
    tuned_threshold = float(task14_res.get("tuned_threshold", 0.5))

    final_pipe = _build_chosen_cancel_pipeline(
        best_key=best_key,
        freq_counts=freq_counts,
        engineered_sample_df=eng_sample,
        scale_pos_weight=scale_pos_weight,
    )
    final_pipe.fit(train_df, y_train)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(final_pipe, output_path, compress=3)

    file_size_bytes = int(output_path.stat().st_size)
    file_size_mb = file_size_bytes / (1024.0 * 1024.0)
    if file_size_bytes >= MAX_CANCEL_MODEL_BYTES:
        raise RuntimeError(
            f"Saved model {output_path} is {file_size_mb:.2f} MB, exceeding the 25 MB limit."
        )

    sha256_hex = _compute_sha256_file(output_path)

    print(
        f"Stage 2 Task 16 complete | Saved {output_path.relative_to(PROJECT_ROOT)} | "
        f"size={file_size_mb:.3f} MB ({file_size_bytes:,} bytes) | sha256={sha256_hex}"
    )

    return {
        "artifact_rel_path": str(output_path.relative_to(PROJECT_ROOT)),
        "chosen_label": best_label,
        "tuned_threshold": tuned_threshold,
        "file_size_bytes": file_size_bytes,
        "file_size_mb": file_size_mb,
        "sha256": sha256_hex,
    }


def render_task16_md(res: dict[str, object]) -> str:
    return "\n".join([
        "## 8. Final Cancellation Pipeline Artefact & Integrity",
        "",
        "### Serialized Pipeline Summary",
        "",
        "| Property | Value |",
        "|---|---|",
        f"| Artefact path | `{res['artifact_rel_path']}` |",
        f"| Chosen estimator & operating threshold | `{res['chosen_label']}` (`threshold = {float(res['tuned_threshold']):.2f}` in `models/cancel_threshold.json`) |",
        "| Serialized pipeline steps | `FunctionTransformer(build_features, kw_args={'freq_counts': ...})` -> `ColumnTransformer` -> `estimator` |",
        "| Compression | `joblib.dump(..., compress=3)` |",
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

    task9_metrics = run_task9(train_df, test_df)
    update_cancel_report_block(TASK9_START, TASK9_END, render_task9_md(task9_metrics))

    task10_res = run_task10(train_df, test_df)
    update_cancel_report_block(TASK10_START, TASK10_END, render_task10_md(task10_res))

    task11_res = run_task11(train_df, test_df)
    update_cancel_report_block(TASK11_START, TASK11_END, render_task11_md(task11_res))

    task12_res = run_task12(train_df)
    update_cancel_report_block(TASK12_START, TASK12_END, render_task12_md(task12_res))

    task13_res = run_task13(train_df, test_df)
    update_cancel_report_block(TASK13_START, TASK13_END, render_task13_md(task13_res))

    task14_res = run_task14(train_df, test_df, task12_res)
    update_cancel_report_block(TASK14_START, TASK14_END, render_task14_md(task14_res))

    task15_res = run_task15(train_df, test_df)
    update_cancel_report_block(TASK15_START, TASK15_END, render_task15_md(task15_res))

    task16_res = run_task16(train_df, task12_res, task14_res)
    update_cancel_report_block(TASK16_START, TASK16_END, render_task16_md(task16_res))


if __name__ == "__main__":
    main()