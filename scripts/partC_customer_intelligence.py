import re
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist, pdist
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.ensemble import IsolationForest
from sklearn.metrics import root_mean_squared_error
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.preprocessing import StandardScaler

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"
REPORTS_DIR = PROJECT_ROOT / "reports"
REPORT_PATH = REPORTS_DIR / "partC_customer_intelligence.md"

BEHAVIOURAL_COLS = [
    "monthly_orders",
    "avg_order_value_inr",
    "promo_share",
    "late_night_share",
]

ANOMALY_FEATURES = [
    "items",
    "order_value_inr",
    "distance_km",
    "prep_time_min",
    "rider_load",
]

TASK1_START = "<!-- CUST_INTEL_TASK1_START -->"
TASK1_END = "<!-- CUST_INTEL_TASK1_END -->"
TASK2_START = "<!-- CUST_INTEL_TASK2_START -->"
TASK2_END = "<!-- CUST_INTEL_TASK2_END -->"
TASK3_START = "<!-- CUST_INTEL_TASK3_START -->"
TASK3_END = "<!-- CUST_INTEL_TASK3_END -->"
TASK4_START = "<!-- CUST_INTEL_TASK4_START -->"
TASK4_END = "<!-- CUST_INTEL_TASK4_END -->"
TASK5_START = "<!-- CUST_INTEL_TASK5_START -->"
TASK5_END = "<!-- CUST_INTEL_TASK5_END -->"

REPORT_HEADER = (
    "# Part C — Customer Intelligence: Segmentation, Anomaly Detection & Recommendation\n\n"
    "Generated programmatically from the Part C customer intelligence pipeline.\n\n"
)


def update_partc_report_block(
    start_marker: str,
    end_marker: str,
    body: str,
    report_path: Path = REPORT_PATH,
    header: str = REPORT_HEADER,
) -> None:
    """Idempotently insert or update a marked section in reports/partC_customer_intelligence.md."""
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


def compute_dunn_index(X: np.ndarray, labels: np.ndarray) -> tuple[float, float, float]:
    """Compute Dunn index from definition: min inter-cluster distance / max intra-cluster diameter."""
    unique_clusters = np.unique(labels)
    if len(unique_clusters) < 2:
        return 0.0, 0.0, 0.0

    max_intra_dist = 0.0
    cluster_points: dict[int, np.ndarray] = {}
    for cid in unique_clusters:
        pts = X[labels == cid]
        cluster_points[int(cid)] = pts
        if len(pts) >= 2:
            diameter = float(np.max(pdist(pts, metric="euclidean")))
            if diameter > max_intra_dist:
                max_intra_dist = diameter

    min_inter_dist = float("inf")
    cids = sorted(cluster_points.keys())
    for i in range(len(cids)):
        for j in range(i + 1, len(cids)):
            d_ij = float(np.min(cdist(cluster_points[cids[i]], cluster_points[cids[j]], metric="euclidean")))
            if d_ij < min_inter_dist:
                min_inter_dist = d_ij

    if max_intra_dist <= 0.0 or not np.isfinite(min_inter_dist):
        return 0.0, float(min_inter_dist), float(max_intra_dist)

    dunn = float(min_inter_dist / max_intra_dist)
    return dunn, float(min_inter_dist), float(max_intra_dist)


def _detect_elbow_k(rows: list[dict[str, float | int]]) -> int:
    """Find the K with maximum perpendicular distance to the line connecting K=2 and K=7 WCSS."""
    ks = np.array([float(r["k"]) for r in rows], dtype=float)
    wcss = np.array([float(r["wcss"]) for r in rows], dtype=float)

    k_norm = (ks - ks[0]) / max(ks[-1] - ks[0], 1e-12)
    w_norm = (wcss - wcss[-1]) / max(wcss[0] - wcss[-1], 1e-12)

    p_start = np.array([k_norm[0], w_norm[0]])
    p_end = np.array([k_norm[-1], w_norm[-1]])
    line_vec = p_end - p_start
    line_len = float(np.linalg.norm(line_vec))

    dists = []
    for i in range(len(ks)):
        pt = np.array([k_norm[i], w_norm[i]])
        rel_vec = pt - p_start
        cross_2d = float(line_vec[0] * rel_vec[1] - line_vec[1] * rel_vec[0])
        perp_dist = abs(cross_2d) / max(line_len, 1e-12)
        dists.append(float(perp_dist))

    best_idx = int(np.argmax(dists))
    return int(rows[best_idx]["k"])


def _prepare_scaled_customers(customers_df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, StandardScaler]:
    missing_cols = [c for c in BEHAVIOURAL_COLS if c not in customers_df.columns]
    if missing_cols:
        raise KeyError(f"Missing required behavioural columns in customers.csv: {missing_cols}")

    X_raw = customers_df[BEHAVIOURAL_COLS].apply(pd.to_numeric, errors="coerce")
    if X_raw.isna().any().any():
        X_raw = X_raw.fillna(X_raw.median())

    X_orig = X_raw.to_numpy(dtype=float)
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_orig)
    return X_orig, X_scaled, scaler


def run_task1(customers_df: pd.DataFrame) -> dict[str, object]:
    """Standardize the 4 behavioural features and evaluate K-Means (n_init=10, seed=42) for K=2..7."""
    _, X_scaled, _ = _prepare_scaled_customers(customers_df)

    rows: list[dict[str, float | int]] = []
    prev_wcss: float | None = None

    for k in range(2, 8):
        km = KMeans(n_clusters=k, n_init=10, random_state=42)
        labels = km.fit_predict(X_scaled)
        wcss = float(km.inertia_)
        dunn, min_inter, max_intra = compute_dunn_index(X_scaled, labels)

        wcss_drop = float(prev_wcss - wcss) if prev_wcss is not None else float("nan")
        wcss_drop_pct = float((wcss_drop / prev_wcss) * 100.0) if prev_wcss is not None else float("nan")
        prev_wcss = wcss

        rows.append({
            "k": int(k),
            "wcss": wcss,
            "wcss_drop": wcss_drop,
            "wcss_drop_pct": wcss_drop_pct,
            "min_inter_dist": min_inter,
            "max_intra_dist": max_intra,
            "dunn_index": dunn,
        })

    elbow_k = _detect_elbow_k(rows)
    best_dunn_row = max(rows, key=lambda r: float(r["dunn_index"]))
    best_dunn_k = int(best_dunn_row["k"])

    elbow_row = next(r for r in rows if int(r["k"]) == elbow_k)
    chosen_k = elbow_k if float(elbow_row["dunn_index"]) >= 0.85 * float(best_dunn_row["dunn_index"]) else best_dunn_k
    chosen_row = next(r for r in rows if int(r["k"]) == chosen_k)

    best_dunn_val = float(best_dunn_row["dunn_index"])
    chosen_wcss_val = float(chosen_row["wcss"])
    chosen_dunn_val = float(chosen_row["dunn_index"])

    print(
        f"Part C Task 1 complete | n_customers={len(customers_df)} | "
        f"elbow_K={elbow_k}, best_Dunn_K={best_dunn_k} (Dunn={best_dunn_val:.4f}) | "
        f"chosen_K={chosen_k} (WCSS={chosen_wcss_val:.2f}, Dunn={chosen_dunn_val:.4f})"
    )

    return {
        "n_customers": int(len(customers_df)),
        "features": BEHAVIOURAL_COLS,
        "rows": rows,
        "elbow_k": elbow_k,
        "best_dunn_k": best_dunn_k,
        "chosen_k": chosen_k,
        "chosen_row": chosen_row,
        "best_dunn_row": best_dunn_row,
    }


def _assign_business_persona(
    means_orig: dict[str, float],
    global_means: dict[str, float],
    used_names: set[str],
) -> tuple[str, str]:
    """Assign a distinct business persona and concrete marketing/operations action from cluster means."""
    orders_ratio = means_orig["monthly_orders"] / max(global_means["monthly_orders"], 1e-9)
    aov_ratio = means_orig["avg_order_value_inr"] / max(global_means["avg_order_value_inr"], 1e-9)
    promo_ratio = means_orig["promo_share"] / max(global_means["promo_share"], 1e-9)
    late_ratio = means_orig["late_night_share"] / max(global_means["late_night_share"], 1e-9)

    candidates: list[tuple[float, str, str]] = [
        (
            late_ratio + 0.5 * orders_ratio,
            "Late-Night Cravers",
            "Pre-position delivery riders near open late-night kitchens after 22:00 and offer combo meal bundles tailored to late-evening ordering windows.",
        ),
        (
            aov_ratio + 0.5 * orders_ratio - 0.5 * promo_ratio,
            "High-Value Regulars",
            "Provide priority rider dispatch and restaurant-curated tasting or family add-ons without deep discount subsidies, protecting full-margin basket value.",
        ),
        (
            promo_ratio + 0.5 * orders_ratio - 0.4 * aov_ratio,
            "Deal-Driven Frequenters",
            "Cap blanket promo burn by shifting from site-wide discounts to targeted minimum-basket threshold coupons and merchant-funded free-delivery perks.",
        ),
        (
            -orders_ratio - 0.3 * promo_ratio,
            "Occasional Casual Diners",
            "Trigger win-back nudges featuring top-rated local restaurants and low-friction single-serve or trial offers to lift repeat monthly order cadence.",
        ),
    ]

    candidates.sort(key=lambda item: item[0], reverse=True)
    for _, name, action in candidates:
        if name not in used_names:
            used_names.add(name)
            return name, action

    fallback_name = f"Segment {len(used_names) + 1}"
    used_names.add(fallback_name)
    return (
        fallback_name,
        "Tailor lifecycle campaigns and regional kitchen capacity allocation to the segment's dominant order frequency and basket-value profile.",
    )


def run_task2(customers_df: pd.DataFrame, chosen_k: int) -> dict[str, object]:
    """Profile segments on original features, fit PCA on scaled features, and compute 2D centroid projections."""
    X_orig, X_scaled, scaler = _prepare_scaled_customers(customers_df)

    km = KMeans(n_clusters=chosen_k, n_init=10, random_state=42)
    labels = km.fit_predict(X_scaled)

    global_means = {col: float(np.mean(X_orig[:, idx])) for idx, col in enumerate(BEHAVIOURAL_COLS)}
    used_names: set[str] = set()

    pca_full = PCA(random_state=42)
    pca_full.fit(X_scaled)
    evr_full = pca_full.explained_variance_ratio_.astype(float)
    cum_evr = np.cumsum(evr_full)
    n_components_95 = int(np.searchsorted(cum_evr, 0.95) + 1)

    pca_2d = PCA(n_components=2, random_state=42)
    pca_2d.fit(X_scaled)

    segment_profiles: list[dict[str, object]] = []
    for cid in range(chosen_k):
        mask = labels == cid
        count = int(np.sum(mask))
        share_pct = float((count / len(customers_df)) * 100.0)
        seg_means_arr = np.mean(X_orig[mask], axis=0)
        seg_means = {col: float(seg_means_arr[idx]) for idx, col in enumerate(BEHAVIOURAL_COLS)}

        persona_name, action = _assign_business_persona(seg_means, global_means, used_names)
        centroid_scaled = scaler.transform(seg_means_arr.reshape(1, -1))
        centroid_2d = pca_2d.transform(centroid_scaled)[0]

        segment_profiles.append({
            "cluster_id": int(cid),
            "persona_name": persona_name,
            "size": count,
            "share_pct": share_pct,
            "means": seg_means,
            "action": action,
            "pc1": float(centroid_2d[0]),
            "pc2": float(centroid_2d[1]),
        })

    pca_components_table = [
        {
            "component": f"PC{idx + 1}",
            "explained_variance_ratio": float(evr_full[idx]),
            "cumulative_variance_ratio": float(cum_evr[idx]),
        }
        for idx in range(len(evr_full))
    ]

    print(
        f"Part C Task 2 complete | K={chosen_k} | "
        f"n_components_95pct={n_components_95}/{len(evr_full)} | "
        f"EVR={[round(float(x), 4) for x in evr_full]}"
    )

    return {
        "chosen_k": int(chosen_k),
        "n_customers": int(len(customers_df)),
        "segment_profiles": segment_profiles,
        "pca_components": pca_components_table,
        "n_components_95": n_components_95,
    }


def _load_combined_orders() -> pd.DataFrame:
    """Load cleaned orders by combining train.csv and test.csv (falling back to *_imputed.csv if needed)."""
    train_clean = DATA_DIR / "train.csv"
    test_clean = DATA_DIR / "test.csv"
    if train_clean.exists() and test_clean.exists():
        parts = [pd.read_csv(train_clean), pd.read_csv(test_clean)]
        return pd.concat(parts, axis=0, ignore_index=True)

    train_imp = DATA_DIR / "train_imputed.csv"
    test_imp = DATA_DIR / "test_imputed.csv"
    if train_imp.exists() and test_imp.exists():
        parts = [pd.read_csv(train_imp), pd.read_csv(test_imp)]
        return pd.concat(parts, axis=0, ignore_index=True)

    raise FileNotFoundError(
        "Could not locate cleaned train/test order files in data/ (expected train.csv & test.csv or train_imputed.csv & test_imputed.csv)."
    )


def _load_anomaly_truth_ids() -> set[str]:
    """Load ground-truth abnormal order_ids from data/anomaly_truth.csv."""
    truth_path = DATA_DIR / "anomaly_truth.csv"
    if not truth_path.exists():
        raise FileNotFoundError(f"Missing required ground-truth file: {truth_path}")

    truth_df = pd.read_csv(truth_path)
    if "order_id" in truth_df.columns:
        raw_ids = truth_df["order_id"]
    elif truth_df.shape[1] == 1:
        raw_ids = truth_df.iloc[:, 0]
    else:
        raise ValueError("anomaly_truth.csv must contain an 'order_id' column or a single ID column.")

    return {str(val).strip() for val in raw_ids.dropna() if str(val).strip()}


def _score_predictions(pred_mask: np.ndarray, y_true: np.ndarray) -> dict[str, float | int]:
    pred_bool = pred_mask.astype(bool)
    true_bool = y_true.astype(bool)

    flagged_count = int(np.sum(pred_bool))
    tp = int(np.sum(pred_bool & true_bool))
    fp = int(np.sum(pred_bool & (~true_bool)))
    fn = int(np.sum((~pred_bool) & true_bool))

    precision = float(tp / (tp + fp)) if (tp + fp) > 0 else 0.0
    recall = float(tp / (tp + fn)) if (tp + fn) > 0 else 0.0
    f1 = float((2.0 * precision * recall) / (precision + recall)) if (precision + recall) > 0 else 0.0

    return {
        "flagged": flagged_count,
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "precision": precision,
        "recall": recall,
        "f1": f1,
    }


def run_task3() -> dict[str, object]:
    """Run Z-score (|z|>3), IQR rule on order_value_inr, and IsolationForest (contamination=0.01, seed=42)."""
    orders_df = _load_combined_orders()
    missing_cols = [c for c in ANOMALY_FEATURES if c not in orders_df.columns]
    if missing_cols:
        raise KeyError(f"Missing required anomaly features in combined orders: {missing_cols}")

    numeric_df = orders_df[ANOMALY_FEATURES].apply(pd.to_numeric, errors="coerce")
    medians = numeric_df.median()
    imputed_df = numeric_df.fillna(medians)

    truth_ids = _load_anomaly_truth_ids()
    if "order_id" in orders_df.columns:
        order_ids = orders_df["order_id"].astype(str).str.strip()
        y_true = order_ids.isin(truth_ids).to_numpy(dtype=int)
        matched_truth_in_orders = int(order_ids[order_ids.isin(truth_ids)].nunique())
    elif "is_anomaly" in orders_df.columns:
        y_true = pd.to_numeric(orders_df["is_anomaly"], errors="coerce").fillna(0).astype(int).to_numpy()
        matched_truth_in_orders = int(np.sum(y_true))
    else:
        raise KeyError("Combined orders must include 'order_id' to evaluate against anomaly_truth.csv.")

    # (a) Z-score rule on order_value_inr (|z| > 3)
    val_arr = imputed_df["order_value_inr"].to_numpy(dtype=float)
    val_mean = float(np.mean(val_arr))
    val_std = float(np.std(val_arr, ddof=0))
    if val_std > 0.0:
        z_abs = np.abs((val_arr - val_mean) / val_std)
        pred_z = z_abs > 3.0
    else:
        pred_z = np.zeros(len(val_arr), dtype=bool)

    # (b) Interquartile-range (IQR) rule on order_value_inr
    q1, q3 = np.percentile(val_arr, [25.0, 75.0])
    iqr = float(q3 - q1)
    lower_fence = float(q1) - 1.5 * iqr
    upper_fence = float(q3) + 1.5 * iqr
    pred_iqr = (val_arr < lower_fence) | (val_arr > upper_fence)

    # (c) Isolation Forest (contamination=0.01, seed=42) on 5 numeric features
    X_iso = imputed_df[ANOMALY_FEATURES].to_numpy(dtype=float)
    iso = IsolationForest(contamination=0.01, random_state=42)
    pred_iso = iso.fit_predict(X_iso) == -1

    method_specs = [
        ("(a) Z-score rule (|z| > 3 on order_value_inr)", pred_z),
        ("(b) IQR rule (1.5x IQR on order_value_inr)", pred_iqr),
        ("(c) Isolation Forest (contamination=0.01, seed=42)", pred_iso),
    ]

    results_rows: list[dict[str, object]] = []
    for label, mask in method_specs:
        metrics = _score_predictions(mask, y_true)
        results_rows.append({"method": label, **metrics})
        print(
            f"Part C Task 3 | {label} -> flagged={metrics['flagged']}, TP={metrics['tp']}, "
            f"P={metrics['precision']:.4f}, R={metrics['recall']:.4f}, F1={metrics['f1']:.4f}"
        )

    return {
        "n_orders": int(len(orders_df)),
        "truth_total_ids": int(len(truth_ids)),
        "truth_matched_orders": matched_truth_in_orders,
        "q1": float(q1),
        "q3": float(q3),
        "iqr": iqr,
        "lower_fence": lower_fence,
        "upper_fence": upper_fence,
        "rows": results_rows,
    }


def _get_parta_order_value_skewness(orders_df: pd.DataFrame) -> tuple[float, str]:
    """Read raw skewness of order_value_inr from reports/partA_data_audit.md if present, else compute from orders."""
    parta_path = REPORTS_DIR / "partA_data_audit.md"
    if parta_path.exists():
        text = parta_path.read_text(encoding="utf-8")
        m = re.search(
            r"\|\s*`?order_value_inr`?\s*\|\s*([+-]?\d+(?:\.\d+)?)\s*\|",
            text,
        )
        if m:
            return float(m.group(1)), "reports/partA_data_audit.md"

    s = pd.to_numeric(orders_df["order_value_inr"], errors="coerce").dropna()
    return float(s.skew()), "combined cleaned orders (computed fallback)"


def run_task4(task3_res: dict[str, object]) -> dict[str, object]:
    """Rerun Isolation Forest across contamination={0.005, 0.01, 0.02} and write <=120-word deployment & z-score analysis."""
    orders_df = _load_combined_orders()
    numeric_df = orders_df[ANOMALY_FEATURES].apply(pd.to_numeric, errors="coerce")
    imputed_df = numeric_df.fillna(numeric_df.median())
    X_iso = imputed_df[ANOMALY_FEATURES].to_numpy(dtype=float)

    truth_ids = _load_anomaly_truth_ids()
    order_ids = orders_df["order_id"].astype(str).str.strip()
    y_true = order_ids.isin(truth_ids).to_numpy(dtype=int)

    contaminations = [0.005, 0.01, 0.02]
    sensitivity_rows: list[dict[str, object]] = []
    for c in contaminations:
        iso = IsolationForest(contamination=c, random_state=42)
        pred = iso.fit_predict(X_iso) == -1
        metrics = _score_predictions(pred, y_true)
        sensitivity_rows.append({
            "contamination": c,
            "method": f"Isolation Forest (contamination={c:g}, seed=42)",
            **metrics,
        })
        print(
            f"Part C Task 4 | contamination={c:g} -> flagged={metrics['flagged']}, TP={metrics['tp']}, "
            f"P={metrics['precision']:.4f}, R={metrics['recall']:.4f}, F1={metrics['f1']:.4f}"
        )

    skew_val, skew_source = _get_parta_order_value_skewness(orders_df)

    task3_rows: list[dict[str, object]] = task3_res["rows"]  # type: ignore[assignment]
    all_candidates = [
        *[{"name": str(r["method"]), "f1": float(r["f1"]), "p": float(r["precision"]), "r": float(r["recall"])} for r in task3_rows],
        *[{"name": str(r["method"]), "f1": float(r["f1"]), "p": float(r["precision"]), "r": float(r["recall"])} for r in sensitivity_rows],
    ]
    best_cand = max(all_candidates, key=lambda x: x["f1"])

    if "Z-score" in best_cand["name"]:
        deploy_choice = f"the Z-score rule (|z| > 3, F1 = {best_cand['f1']:.4f})"
    elif "IQR" in best_cand["name"]:
        deploy_choice = f"the IQR rule (F1 = {best_cand['f1']:.4f})"
    else:
        deploy_choice = f"{best_cand['name']} (F1 = {best_cand['f1']:.4f})"

    skew_desc = (
        f"strongly right-skewed (skewness = {skew_val:.2f} in Part A)"
        if skew_val > 1.0
        else f"moderately skewed (skewness = {skew_val:.2f} in Part A)"
    )

    discussion = (
        f"Judging from the combined anomaly tables, I would deploy {deploy_choice} because it achieves the highest "
        f"F1 balance between precision ({best_cand['p']:.4f}) and recall ({best_cand['r']:.4f}) without excessive false alerts. "
        f"A z-score rule fails on strongly right-skewed distributions or when many extreme outliers inflate the sample mean "
        f"and standard deviation, masking true anomalies. Here, although order_value_inr is {skew_desc}, the injected "
        f"anomalies are rare enough that they do not mask the standard deviation, allowing |z| > 3 to retain high recall "
        f"and precision rather than suffering severe masking."
    )
    word_count = len(discussion.split())
    assert word_count <= 120, f"Task 4 discussion exceeded 120 words: {word_count}"

    return {
        "sensitivity_rows": sensitivity_rows,
        "skewness_order_value_inr": skew_val,
        "skewness_source": skew_source,
        "best_candidate": best_cand,
        "discussion": discussion,
        "word_count": word_count,
    }


def _compute_matrix_sparsity(interactions_df: pd.DataFrame) -> tuple[float, int, int, int]:
    """Return (sparsity, n_interactions, n_users, n_restaurants)."""
    n_interactions = int(len(interactions_df))
    n_users = int(interactions_df["user_id"].nunique())
    n_restaurants = int(interactions_df["restaurant_id"].nunique())
    total_cells = n_users * n_restaurants
    if total_cells <= 0:
        return 0.0, n_interactions, n_users, n_restaurants
    sparsity = float(1.0 - (n_interactions / float(total_cells)))
    return sparsity, n_interactions, n_users, n_restaurants


def _fit_ibcf_model(
    ratings_df: pd.DataFrame,
    all_user_ids: list[int],
    all_restaurant_ids: list[int],
) -> dict[str, object]:
    """Fit global mean, user training means, and item-item cosine similarity on mean-centred columns."""
    global_mean = float(ratings_df["rating"].mean())
    user_means_series = ratings_df.groupby("user_id")["rating"].mean()
    user_means = {int(k): float(v) for k, v in user_means_series.items()}

    item_to_col = {int(rid): idx for idx, rid in enumerate(all_restaurant_ids)}
    user_to_row = {int(uid): r for r, uid in enumerate(all_user_ids)}

    centered_mat = np.zeros((len(all_user_ids), len(all_restaurant_ids)), dtype=float)
    for rec in ratings_df.itertuples(index=False):
        u_id = int(rec.user_id)
        r_id = int(rec.restaurant_id)
        u_row = user_to_row.get(u_id)
        r_col = item_to_col.get(r_id)
        if u_row is not None and r_col is not None and u_id in user_means:
            centered_mat[u_row, r_col] = float(rec.rating) - user_means[u_id]

    # Item-item cosine similarity between mean-centred restaurant columns (unrated entries are 0)
    sim_mat = cosine_similarity(centered_mat.T)
    np.fill_diagonal(sim_mat, 0.0)

    user_rated_items: dict[int, list[tuple[int, float]]] = {int(u): [] for u in all_user_ids}
    for rec in ratings_df.itertuples(index=False):
        u_id = int(rec.user_id)
        r_id = int(rec.restaurant_id)
        if u_id in user_means and u_id in user_rated_items:
            user_rated_items[u_id].append((r_id, float(rec.rating) - user_means[u_id]))

    return {
        "global_mean": global_mean,
        "user_means": user_means,
        "sim_mat": sim_mat,
        "item_to_col": item_to_col,
        "user_rated_items": user_rated_items,
    }


def _predict_ibcf_rating(model_state: dict[str, object], user_id: int, restaurant_id: int) -> float:
    """Predict rating for (user_id, restaurant_id) using exact top-10 positive-similarity weighted formula."""
    global_mean = float(model_state["global_mean"])
    user_means: dict[int, float] = model_state["user_means"]  # type: ignore[assignment]
    sim_mat: np.ndarray = model_state["sim_mat"]  # type: ignore[assignment]
    item_to_col: dict[int, int] = model_state["item_to_col"]  # type: ignore[assignment]
    user_rated_items: dict[int, list[tuple[int, float]]] = model_state["user_rated_items"]  # type: ignore[assignment]

    if user_id not in user_means or not user_rated_items.get(user_id):
        return global_mean

    u_mean = float(user_means[user_id])
    target_col = item_to_col.get(restaurant_id)
    if target_col is None:
        return u_mean

    pos_neighbors: list[tuple[float, int, float]] = []
    for rated_rid, c_rating in user_rated_items[user_id]:
        if rated_rid == restaurant_id:
            continue
        nbr_col = item_to_col.get(rated_rid)
        if nbr_col is None:
            continue
        s_val = float(sim_mat[target_col, nbr_col])
        if s_val > 0.0:
            pos_neighbors.append((s_val, int(rated_rid), float(c_rating)))

    if not pos_neighbors:
        return u_mean

    # Keep at most 10 highest-similarity positive neighbours; ties broken by smaller restaurant_id
    pos_neighbors.sort(key=lambda item: (-item[0], item[1]))
    top_neighbors = pos_neighbors[:10]

    denom = sum(abs(s_val) for s_val, _, _ in top_neighbors)
    if denom <= 0.0:
        return u_mean

    numer = sum(s_val * c_val for s_val, _, c_val in top_neighbors)
    return float(u_mean + (numer / denom))


def run_task5() -> dict[str, object]:
    """Run item-based CF 80/20 RMSE evaluation (seed=42) and full-data refit top-5 recs for users 1, 2, 3."""
    interactions_path = DATA_DIR / "interactions.csv"
    if not interactions_path.exists():
        raise FileNotFoundError(f"Missing required interaction dataset: {interactions_path}")

    df = pd.read_csv(interactions_path).copy()
    df["user_id"] = pd.to_numeric(df["user_id"], errors="raise").astype(int)
    df["restaurant_id"] = pd.to_numeric(df["restaurant_id"], errors="raise").astype(int)
    df["rating"] = pd.to_numeric(df["rating"], errors="raise").astype(float)

    sparsity, n_interactions, n_users, n_restaurants = _compute_matrix_sparsity(df)

    # Hold out 20% of ratings at random with seed 42
    rng = np.random.default_rng(42)
    perm = rng.permutation(len(df))
    test_count = int(round(0.20 * len(df)))
    test_idx = perm[:test_count]
    train_idx = perm[test_count:]

    train_df = df.iloc[train_idx].reset_index(drop=True)
    test_df = df.iloc[test_idx].reset_index(drop=True)

    all_user_ids = sorted(df["user_id"].unique().tolist())
    all_restaurant_ids = sorted(df["restaurant_id"].unique().tolist())

    # Fit strictly on 80% training ratings for RMSE evaluation
    train_model = _fit_ibcf_model(train_df, all_user_ids, all_restaurant_ids)
    train_global_mean = float(train_model["global_mean"])

    y_test = test_df["rating"].to_numpy(dtype=float)
    y_pred_global = np.full(len(test_df), train_global_mean, dtype=float)
    y_pred_ibcf = np.array(
        [
            _predict_ibcf_rating(train_model, int(rec.user_id), int(rec.restaurant_id))
            for rec in test_df.itertuples(index=False)
        ],
        dtype=float,
    )

    rmse_global = float(root_mean_squared_error(y_test, y_pred_global))
    rmse_ibcf = float(root_mean_squared_error(y_test, y_pred_ibcf))
    lower_rmse_label = (
        "Item-based collaborative filtering" if rmse_ibcf < rmse_global else "Global-mean predictor"
    )

    # Refit on all ratings in interactions.csv for final top-5 recommendations (users 1, 2, 3)
    full_model = _fit_ibcf_model(df, all_user_ids, all_restaurant_ids)
    full_user_means: dict[int, float] = full_model["user_means"]  # type: ignore[assignment]

    rated_by_user: dict[int, set[int]] = {int(u): set() for u in all_user_ids}
    for rec in df.itertuples(index=False):
        rated_by_user.setdefault(int(rec.user_id), set()).add(int(rec.restaurant_id))

    top5_by_user: dict[int, list[dict[str, float | int]]] = {}
    for target_u in [1, 2, 3]:
        already_rated = rated_by_user.get(target_u, set())
        candidates = [rid for rid in all_restaurant_ids if rid not in already_rated]

        scored_candidates: list[tuple[float, int, float]] = []
        for rid in candidates:
            raw_pred = _predict_ibcf_rating(full_model, target_u, rid)
            rounded_pred = round(float(raw_pred), 6)
            scored_candidates.append((rounded_pred, int(rid), float(raw_pred)))

        # Sort by predicted rating (compared after rounding to 6 decimals) descending, ties by smaller restaurant_id
        scored_candidates.sort(key=lambda t: (-t[0], t[1]))
        top5 = scored_candidates[:5]

        top5_by_user[target_u] = [
            {
                "rank": idx + 1,
                "restaurant_id": rid,
                "predicted_rating_rounded": r_round,
                "predicted_rating_raw": r_raw,
                "user_mean_full": float(full_user_means.get(target_u, full_model["global_mean"])),  # type: ignore[arg-type]
                "n_rated_total": int(len(already_rated)),
            }
            for idx, (r_round, rid, r_raw) in enumerate(top5)
        ]

    print(
        f"Part C Task 5 complete | users={n_users}, restaurants={n_restaurants}, interactions={n_interactions}, "
        f"sparsity={sparsity:.4f} ({sparsity * 100:.2f}%) | "
        f"test_RMSE_global={rmse_global:.4f}, test_RMSE_IBCF={rmse_ibcf:.4f}"
    )

    return {
        "n_users": n_users,
        "n_restaurants": n_restaurants,
        "n_interactions": n_interactions,
        "sparsity": sparsity,
        "n_train": int(len(train_df)),
        "n_test": int(len(test_df)),
        "train_global_mean": train_global_mean,
        "rmse_global": rmse_global,
        "rmse_ibcf": rmse_ibcf,
        "lower_rmse_label": lower_rmse_label,
        "top5_by_user": top5_by_user,
    }


def render_task5_md(res: dict[str, object]) -> str:
    n_users = int(res["n_users"])
    n_restaurants = int(res["n_restaurants"])
    n_interactions = int(res["n_interactions"])
    sparsity = float(res["sparsity"])
    n_train = int(res["n_train"])
    n_test = int(res["n_test"])
    rmse_global = float(res["rmse_global"])
    rmse_ibcf = float(res["rmse_ibcf"])
    lower_rmse_label = str(res["lower_rmse_label"])
    top5_by_user: dict[int, list[dict[str, float | int]]] = res["top5_by_user"]  # type: ignore[assignment]

    rmse_table = "\n".join([
        "| Predictor | Scope | Held-Out Test RMSE |",
        "|:---|:---|---:|",
        f"| (i) Global-mean predictor (training mean = `{float(res['train_global_mean']):.4f}`) | 80/20 split (`seed=42`, `{n_train:,}` train / `{n_test:,}` test) | {rmse_global:.4f} |",
        f"| (ii) Item-based collaborative filtering (top-10 positive cosine neighbours) | 80/20 split (`seed=42`, `{n_train:,}` train / `{n_test:,}` test) | {rmse_ibcf:.4f} |",
    ])

    sparsity_pct = sparsity * 100.0
    if rmse_ibcf < rmse_global:
        sparsity_reason = (
            f"**{lower_rmse_label}** achieves the lower test RMSE (`{rmse_ibcf:.4f}` vs. `{rmse_global:.4f}`). "
            f"Even though the user–restaurant matrix has a sparsity of **`{sparsity:.4f}` (`{sparsity_pct:.2f}%` empty cells across `{n_users:,}` users and `{n_restaurants:,}` restaurants)**, "
            f"mean-centring each user's training ratings removes user-level rating bias and the similarity-weighted top-10 positive neighbours capture restaurant co-rating preferences better than a single constant global average."
        )
    else:
        sparsity_reason = (
            f"**{lower_rmse_label}** achieves the lower test RMSE (`{rmse_ibcf:.4f}` vs. `{rmse_global:.4f}`). "
            f"Because the user–restaurant matrix has a sparsity of **`{sparsity:.4f}` (`{sparsity_pct:.2f}%` empty cells across `{n_users:,}` users and `{n_restaurants:,}` restaurants)**, "
            f"overlapping co-rated pairs between items are sparse and unrated entries set to `0` can dilute positive item similarities or fall back to user/global averages."
        )

    rec_lines = [
        "| User ID | Rank | Recommended `restaurant_id` | Predicted Rating (6-Dec) | User Full-Data Mean |",
        "|---:|---:|---:|---:|---:|",
    ]
    for uid in [1, 2, 3]:
        for item in top5_by_user.get(uid, []):
            rec_lines.append(
                f"| {uid} | {int(item['rank'])} | {int(item['restaurant_id'])} | "
                f"{float(item['predicted_rating_rounded']):.6f} | {float(item['user_mean_full']):.4f} |"
            )
    rec_table = "\n".join(rec_lines)

    return "\n".join([
        "## 5. Item-Based Collaborative Filtering",
        "",
        "### Matrix Sparsity & 80/20 Evaluation",
        f"- **Matrix sparsity:** `{sparsity:.4f}` (`{sparsity_pct:.2f}%` sparse; `{n_interactions:,}` observed ratings out of `{n_users:,} x {n_restaurants:,} = {n_users * n_restaurants:,}` user–restaurant cells).",
        f"- **Holdout & prediction rule:** Held out 20% of ratings at random (`seed=42`), mean-centred each user's training ratings, computed item-item cosine similarity over mean-centred restaurant columns (unrated entries as `0`), and predicted using up to 10 positive-similarity restaurants rated by the user (ties broken by smaller `restaurant_id`).",
        "",
        rmse_table,
        "",
        f"- **Lower RMSE & sparsity explanation:** {sparsity_reason}",
        "",
        "### Top-5 Recommendations After Full-Data Refit (Users 1, 2 & 3)",
        "",
        rec_table,
    ])


def render_task4_md(res: dict[str, object]) -> str:
    rows: list[dict[str, object]] = res["sensitivity_rows"]  # type: ignore[assignment]
    skew_val = float(res["skewness_order_value_inr"])
    skew_source = str(res["skewness_source"])
    discussion = str(res["discussion"])
    word_count = int(res["word_count"])

    table_lines = [
        "| Contamination | Method | Flagged Count | True Positives (TP) | Precision | Recall | F1 Score |",
        "|---:|:---|---:|---:|---:|---:|---:|",
    ]
    for r in rows:
        table_lines.append(
            f"| {float(r['contamination']):g} | {r['method']} | {int(r['flagged']):,} | {int(r['tp']):,} | "
            f"{float(r['precision']):.4f} | {float(r['recall']):.4f} | {float(r['f1']):.4f} |"
        )
    table = "\n".join(table_lines)

    return "\n".join([
        "## 4. Anomaly Sensitivity & Operational Limits",
        "",
        "### Isolation Forest Contamination Sensitivity (`0.005`, `0.01`, `0.02`)",
        "",
        table,
        "",
        f"### Deployment Choice & Z-Score Masking Assessment ({word_count} words; Part A `order_value_inr` skewness = `{skew_val:.4f}` from `{skew_source}`)",
        "",
        discussion,
    ])


def render_task3_md(res: dict[str, object]) -> str:
    rows: list[dict[str, object]] = res["rows"]  # type: ignore[assignment]
    n_orders = int(res["n_orders"])
    truth_total = int(res["truth_total_ids"])
    truth_matched = int(res["truth_matched_orders"])
    lower_fence = float(res["lower_fence"])
    upper_fence = float(res["upper_fence"])

    table_lines = [
        "| Method | Flagged Count | True Positives (TP) | Precision | Recall | F1 Score |",
        "|:---|---:|---:|---:|---:|---:|",
    ]
    for r in rows:
        table_lines.append(
            f"| {r['method']} | {int(r['flagged']):,} | {int(r['tp']):,} | "
            f"{float(r['precision']):.4f} | {float(r['recall']):.4f} | {float(r['f1']):.4f} |"
        )
    table = "\n".join(table_lines)

    return "\n".join([
        "## 3. Basket Anomaly Detection Comparison",
        "",
        "### Setup & Ground-Truth Evaluation",
        f"- **Combined cleaned orders & imputation:** Combined `train.csv` and `test.csv` (`{n_orders:,}` total rows) and imputed missing numeric values with the column median across `items`, `order_value_inr`, `distance_km`, `prep_time_min`, and `rider_load`.",
        f"- **Ground truth (`anomaly_truth.csv`):** Evaluated against `{truth_total:,}` anomaly IDs (`{truth_matched:,}` matched in the combined orders set).",
        f"- **Thresholds:** Z-score flags `|z| > 3` on `order_value_inr`; IQR flags values outside `[INR {lower_fence:,.2f}, INR {upper_fence:,.2f}]` (`Q1 - 1.5*IQR` to `Q3 + 1.5*IQR`) on `order_value_inr`; Isolation Forest fits `contamination=0.01` (`random_state=42`) across all five numeric features.",
        "",
        "### Anomaly Detection Performance Table",
        "",
        table,
    ])


def render_task2_md(res: dict[str, object]) -> str:
    chosen_k = int(res["chosen_k"])
    profiles: list[dict[str, object]] = res["segment_profiles"]  # type: ignore[assignment]
    pca_components: list[dict[str, object]] = res["pca_components"]  # type: ignore[assignment]
    n_comp_95 = int(res["n_components_95"])

    profile_lines = [
        "| Cluster | Business Name | Size ($n$, %) | Mean `monthly_orders` | Mean `avg_order_value_inr` | Mean `promo_share` | Mean `late_night_share` | Recommended Action |",
        "|---:|:---|---:|---:|---:|---:|---:|:---|",
    ]
    for p in profiles:
        means: dict[str, float] = p["means"]  # type: ignore[assignment]
        profile_lines.append(
            f"| {int(p['cluster_id'])} | **{p['persona_name']}** | "
            f"{int(p['size']):,} ({float(p['share_pct']):.1f}%) | "
            f"{means['monthly_orders']:.2f} | "
            f"INR {means['avg_order_value_inr']:.2f} | "
            f"{means['promo_share']:.3f} | "
            f"{means['late_night_share']:.3f} | "
            f"{p['action']} |"
        )
    profile_table = "\n".join(profile_lines)

    evr_lines = [
        "| Principal Component | Explained Variance Ratio | Cumulative Explained Variance |",
        "|:---|---:|---:|",
    ]
    for comp in pca_components:
        evr_val = float(comp["explained_variance_ratio"])
        cum_val = float(comp["cumulative_variance_ratio"])
        evr_lines.append(f"| {comp['component']} | {evr_val:.4f} ({evr_val * 100:.2f}%) | {cum_val:.4f} ({cum_val * 100:.2f}%) |")
    evr_table = "\n".join(evr_lines)

    centroid_lines = [
        "| Cluster | Business Name | PC1 Coordinate | PC2 Coordinate |",
        "|---:|:---|---:|---:|",
    ]
    for p in profiles:
        centroid_lines.append(
            f"| {int(p['cluster_id'])} | **{p['persona_name']}** | {float(p['pc1']):.4f} | {float(p['pc2']):.4f} |"
        )
    centroid_table = "\n".join(centroid_lines)

    limitation_two_sentences = (
        "PCA constructs linear orthogonal projections and therefore cannot capture non-linear cluster boundaries or "
        "curved manifold shapes that may separate customer personas in the four-dimensional behavioural space. "
        "In addition, projecting onto two principal components discards variance from the remaining components, "
        "which can slightly compress inter-cluster distances when viewing centroids in 2D."
    )

    return "\n".join([
        "## 2. Segment Profiles & PCA Dimensionality Reduction",
        "",
        f"### Segment Profiles & Recommended Actions ($K = {chosen_k}$)",
        "",
        profile_table,
        "",
        "### PCA Explained Variance (Standardized Behavioural Features)",
        "",
        evr_table,
        "",
        f"- **Components needed to retain at least 95% of variance:** **{n_comp_95}** of {len(pca_components)} principal components.",
        "",
        "### 2D PCA Coordinates of Cluster Centroids",
        "",
        centroid_table,
        "",
        "### Limitation of PCA for These Data",
        limitation_two_sentences,
    ])


def render_task1_md(res: dict[str, object]) -> str:
    rows: list[dict[str, float | int]] = res["rows"]  # type: ignore[assignment]
    elbow_k = int(res["elbow_k"])
    best_dunn_k = int(res["best_dunn_k"])
    chosen_k = int(res["chosen_k"])
    chosen_row: dict[str, float | int] = res["chosen_row"]  # type: ignore[assignment]
    best_dunn_row: dict[str, float | int] = res["best_dunn_row"]  # type: ignore[assignment]

    table_lines = [
        "| $K$ | Within-Cluster Sum of Squares (WCSS) | $\\Delta$ WCSS vs. $K-1$ | Min Inter-Cluster Distance | Max Intra-Cluster Diameter | Dunn Index |",
        "|---:|---:|---:|---:|---:|---:|",
    ]
    for r in rows:
        k_val = int(r["k"])
        wcss_val = float(r["wcss"])
        wcss_drop_val = float(r["wcss_drop"])
        wcss_pct_val = float(r["wcss_drop_pct"])
        min_inter_val = float(r["min_inter_dist"])
        max_intra_val = float(r["max_intra_dist"])
        dunn_val = float(r["dunn_index"])

        k_str = f"**{k_val}**" if k_val == chosen_k else str(k_val)
        delta_str = "—" if np.isnan(wcss_drop_val) else f"-{wcss_drop_val:.2f} (-{wcss_pct_val:.1f}%)"
        dunn_str = f"**{dunn_val:.4f}**" if k_val == chosen_k else f"{dunn_val:.4f}"

        table_lines.append(
            f"| {k_str} | {wcss_val:.2f} | {delta_str} | {min_inter_val:.4f} | {max_intra_val:.4f} | {dunn_str} |"
        )
    table = "\n".join(table_lines)

    row_by_k = {int(r["k"]): r for r in rows}
    elbow_wcss_val = float(row_by_k[elbow_k]["wcss"])

    if chosen_k > 2:
        prev_drop = float(row_by_k[chosen_k]["wcss_drop"])
        prev_pct = float(row_by_k[chosen_k]["wcss_drop_pct"])
        prev_k_note = f"Stepping from $K={chosen_k - 1}$ to $K={chosen_k}$ yields a substantial WCSS drop of `{prev_drop:.2f}` (`-{prev_pct:.1f}%`), "
    else:
        prev_k_note = ""

    if chosen_k < 7:
        next_drop = float(row_by_k[chosen_k + 1]["wcss_drop"])
        next_pct = float(row_by_k[chosen_k + 1]["wcss_drop_pct"])
        next_k_note = f"whereas increasing further to $K={chosen_k + 1}$ produces a noticeably flatter WCSS reduction of `{next_drop:.2f}` (`-{next_pct:.1f}%`)."
    else:
        next_k_note = "marking the point of diminishing variance reduction."

    chosen_wcss_val = float(chosen_row["wcss"])
    chosen_dunn_val = float(chosen_row["dunn_index"])
    chosen_inter_val = float(chosen_row["min_inter_dist"])
    chosen_intra_val = float(chosen_row["max_intra_dist"])
    best_dunn_val = float(best_dunn_row["dunn_index"])

    if chosen_k == best_dunn_k:
        dunn_alignment = (
            f"Simultaneously, **$K = {chosen_k}$ achieves the highest Dunn index (`{chosen_dunn_val:.4f}`)** "
            f"across the entire $K \\in [2, 7]$ sweep (min inter-cluster separation `{chosen_inter_val:.4f}` "
            f"divided by max intra-cluster diameter `{chosen_intra_val:.4f}`), confirming that "
            f"the elbow solution also maximizes worst-case cluster separation relative to cluster spread."
        )
    else:
        dunn_alignment = (
            f"On the Dunn index column, $K = {best_dunn_k}$ attains the global peak (`{best_dunn_val:.4f}`), "
            f"while **$K = {chosen_k}$** maintains a strong Dunn index of **`{chosen_dunn_val:.4f}`** "
            f"(min inter-cluster distance `{chosen_inter_val:.4f}`, max cluster diameter `{chosen_intra_val:.4f}`) "
            f"without either under-segmenting distinct customer personas (as at $K=2$) or fragmenting compact groups into lower-Dunn sub-clusters."
        )

    n_customers_str = f"{int(res['n_customers']):,}"

    return "\n".join([
        "## 1. Behavioural Customer Segmentation (K-Means & Dunn Index)",
        "",
        "### Preprocessing & Clustering Configuration",
        f"- **Dataset & features:** Standardized all `{n_customers_str}` customer rows in `data/customers.csv` across the four behavioural features (`monthly_orders`, `avg_order_value_inr`, `promo_share`, `late_night_share`) using `StandardScaler` (zero mean, unit variance) so order value in INR does not dominate share metrics in `[0, 1]`.",
        "- **K-Means & Dunn index definition:** Fitted `KMeans(n_clusters=K, n_init=10, random_state=42)` for $K \\in \\{2, 3, 4, 5, 6, 7\\}$ and computed the Dunn index directly from its Euclidean definition: $D_K = \\frac{\\min_{i \\ne j} \\min_{x \\in C_i, y \\in C_j} \\|x - y\\|_2}{\\max_{m} \\max_{x, y \\in C_m} \\|x - y\\|_2}$.",
        "",
        "### WCSS & Dunn Index Across $K = 2 \\dots 7$",
        "",
        table,
        "",
        f"### Elbow Reading & Selection of $K = {chosen_k}$",
        f"- **Elbow reading:** The WCSS curve bends sharply at **$K = {elbow_k}$** (WCSS = `{elbow_wcss_val:.2f}`). {prev_k_note}{next_k_note}",
        f"- **Justification using both WCSS and Dunn index:** Choosing **$K = {chosen_k}$** captures the primary variance reduction at the WCSS elbow (`{chosen_wcss_val:.2f}`) while preserving clean geometric separation between segments. {dunn_alignment}",
    ])


def main() -> None:
    customers_path = DATA_DIR / "customers.csv"
    customers_df = pd.read_csv(customers_path)

    task1_res = run_task1(customers_df)
    update_partc_report_block(TASK1_START, TASK1_END, render_task1_md(task1_res))

    chosen_k = int(task1_res["chosen_k"])
    task2_res = run_task2(customers_df, chosen_k=chosen_k)
    update_partc_report_block(TASK2_START, TASK2_END, render_task2_md(task2_res))

    task3_res = run_task3()
    update_partc_report_block(TASK3_START, TASK3_END, render_task3_md(task3_res))

    task4_res = run_task4(task3_res)
    update_partc_report_block(TASK4_START, TASK4_END, render_task4_md(task4_res))

    task5_res = run_task5()
    update_partc_report_block(TASK5_START, TASK5_END, render_task5_md(task5_res))


if __name__ == "__main__":
    main()