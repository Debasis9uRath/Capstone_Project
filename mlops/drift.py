from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import ks_2samp

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
for _p in (PROJECT_ROOT, SRC_DIR, PROJECT_ROOT / "app", PROJECT_ROOT / "scripts"):
    if _p.exists() and str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

TRAIN_CSV_PATH = PROJECT_ROOT / "data" / "train.csv"
TEST_CSV_PATH = PROJECT_ROOT / "data" / "test.csv"
REPORT_PATH = PROJECT_ROOT / "reports" / "partE_serving_and_responsible_ai.md"

NUMERIC_INPUTS: list[str] = [
    "items",
    "order_value_inr",
    "distance_km",
    "prep_time_min",
    "rider_load",
    "promo_used",
]

# Columns excluded by Part B leakage register from model features, still monitored as data inputs
NON_MODEL_FEATURES: set[str] = {"prep_time_min", "rider_load"}

WEATHER_CATEGORIES: list[str] = ["clear", "rain", "heavy_rain", "missing"]

RETRAINING_RULE_TWO_SENTENCES: str = (
    "We trigger scheduled model retraining and shadow validation whenever any production model feature exhibits "
    "significant drift (PSI > 0.2) for two consecutive evaluation windows or whenever multiple features enter the "
    "monitor band (0.1 <= PSI <= 0.2) alongside a measurable drop in live proxy metrics or label quality. "
    "Drift on non-model leakage-excluded inputs (such as prep_time_min or rider_load) triggers an upstream data-pipeline "
    "and operational root-cause investigation first, escalating to model retraining only if downstream model features or "
    "error rates also degrade."
)


def classify_psi(psi_value: float) -> str:
    if psi_value < 0.1:
        return "no drift"
    if psi_value <= 0.2:
        return "monitor"
    return "significant drift"


def _clean_numeric_series(series: pd.Series) -> np.ndarray:
    if series.dtype == object:
        cleaned = (
            series.astype(str)
            .str.replace("INR", "", regex=False)
            .str.replace(",", "", regex=False)
            .str.strip()
        )
        num = pd.to_numeric(cleaned, errors="coerce")
    else:
        num = pd.to_numeric(series, errors="coerce")
    arr = num.dropna().to_numpy(dtype=float)
    return arr[np.isfinite(arr)]


def compute_numeric_drift(
    ref_series: pd.Series,
    cur_series: pd.Series,
    *,
    feature_name: str,
    n_quantiles: int = 10,
    eps: float = 1e-4,
) -> dict[str, Any]:
    ref_arr = _clean_numeric_series(ref_series)
    cur_arr = _clean_numeric_series(cur_series)

    ks_res = ks_2samp(ref_arr, cur_arr, alternative="two-sided", method="auto")
    ks_stat = float(ks_res.statistic)
    ks_pval = float(ks_res.pvalue)

    # 10 bins whose edges are the reference quantiles; drop duplicate edges
    quantiles = np.linspace(0.0, 1.0, n_quantiles + 1)
    raw_edges = np.quantile(ref_arr, quantiles)
    unique_edges = np.unique(raw_edges)

    # Number of actual bins formed by unique edges
    actual_bins = max(1, len(unique_edges) - 1)

    if actual_bins <= 1:
        psi = 0.0
        actual_bins = 1
    else:
        # Extend outer boundaries to -inf / +inf so out-of-range test values fall into outer bins
        bin_edges = unique_edges.copy()
        bin_edges[0] = -np.inf
        bin_edges[-1] = np.inf

        ref_counts, _ = np.histogram(ref_arr, bins=bin_edges)
        cur_counts, _ = np.histogram(cur_arr, bins=bin_edges)

        expected_share = ref_counts / max(1, len(ref_arr))
        actual_share = cur_counts / max(1, len(cur_arr))

        # 1e-4 added to empty bins
        expected_adj = np.where(expected_share == 0.0, eps, expected_share)
        actual_adj = np.where(actual_share == 0.0, eps, actual_share)

        psi = float(np.sum((actual_adj - expected_adj) * np.log(actual_adj / expected_adj)))

    role_note = "not a model feature" if feature_name in NON_MODEL_FEATURES else "model feature"
    return {
        "feature": feature_name,
        "role": role_note,
        "bins_used": actual_bins,
        "ks_stat": round(ks_stat, 4),
        "ks_pvalue": round(ks_pval, 6),
        "psi": round(psi, 4),
        "status": classify_psi(psi),
    }


def _normalize_weather(series: pd.Series) -> pd.Series:
    s = series.copy()
    is_missing = s.isna() | s.astype(str).str.strip().isin({"", "nan", "None", "NA", "null"})
    out = s.astype(str).str.strip().str.lower()
    out = out.where(~is_missing, "missing")
    return out


def compute_weather_psi(
    ref_weather: pd.Series,
    cur_weather: pd.Series,
    *,
    eps: float = 1e-4,
) -> dict[str, Any]:
    ref_norm = _normalize_weather(ref_weather)
    cur_norm = _normalize_weather(cur_weather)

    ref_total = max(1, len(ref_norm))
    cur_total = max(1, len(cur_norm))

    expected_shares = np.array([(ref_norm == cat).sum() / ref_total for cat in WEATHER_CATEGORIES], dtype=float)
    actual_shares = np.array([(cur_norm == cat).sum() / cur_total for cat in WEATHER_CATEGORIES], dtype=float)

    expected_adj = np.where(expected_shares == 0.0, eps, expected_shares)
    actual_adj = np.where(actual_shares == 0.0, eps, actual_shares)

    psi = float(np.sum((actual_adj - expected_adj) * np.log(actual_adj / expected_adj)))

    return {
        "feature": "weather",
        "role": "model feature (categorical)",
        "bins_used": len(WEATHER_CATEGORIES),
        "ks_stat": None,
        "ks_pvalue": None,
        "psi": round(psi, 4),
        "status": classify_psi(psi),
        "ref_counts": {cat: int((ref_norm == cat).sum()) for cat in WEATHER_CATEGORIES},
        "cur_counts": {cat: int((cur_norm == cat).sum()) for cat in WEATHER_CATEGORIES},
    }


def build_shifted_test_df(test_df: pd.DataFrame, seed: int = 42, target_heavy_rain_share: float = 0.25) -> pd.DataFrame:
    shifted = test_df.copy()

    # 1. Increase distance_km by 4
    shifted["distance_km"] = pd.to_numeric(shifted["distance_km"], errors="coerce") + 4.0

    # 2. Relabel random non-heavy_rain rows (including missing weather) to heavy_rain until heavy_rain == round(0.25 * N)
    norm_weather = _normalize_weather(shifted["weather"])
    is_heavy = norm_weather == "heavy_rain"
    current_heavy = int(is_heavy.sum())
    target_heavy = int(round(target_heavy_rain_share * len(shifted)))
    n_to_relabel = max(0, target_heavy - current_heavy)

    candidate_indices = shifted.index[~is_heavy].to_numpy()
    rng = np.random.default_rng(seed)
    chosen_indices = rng.choice(candidate_indices, size=n_to_relabel, replace=False)

    shifted.loc[chosen_indices, "weather"] = "heavy_rain"
    return shifted


def evaluate_drift(ref_df: pd.DataFrame, target_df: pd.DataFrame) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for col in NUMERIC_INPUTS:
        rows.append(compute_numeric_drift(ref_df[col], target_df[col], feature_name=col))
    rows.append(compute_weather_psi(ref_df["weather"], target_df["weather"]))
    return rows


def format_drift_table(rows: list[dict[str, Any]]) -> str:
    lines = [
        "| Input | Model Role | Bins Used | KS Stat | KS p-value | PSI | Drift Flag |",
        "| :--- | :--- | :---: | :---: | :---: | :---: | :--- |",
    ]
    for r in rows:
        ks_s = f"{r['ks_stat']:.4f}" if r["ks_stat"] is not None else "N/A (categorical)"
        ks_p = f"{r['ks_pvalue']:.4g}" if r["ks_pvalue"] is not None else "N/A"
        lines.append(
            f"| `{r['feature']}` | {r['role']} | {r['bins_used']} | {ks_s} | {ks_p} | {r['psi']:.4f} | **{r['status']}** |"
        )
    return "\n".join(lines)


def run_drift_analysis(
    train_path: Path = TRAIN_CSV_PATH,
    test_path: Path = TEST_CSV_PATH,
    write_report: bool = True,
    report_path: Path = REPORT_PATH,
) -> dict[str, Any]:
    train_df = pd.read_csv(train_path)
    test_df = pd.read_csv(test_path)
    shifted_test_df = build_shifted_test_df(test_df, seed=42, target_heavy_rain_share=0.25)

    results_a = evaluate_drift(train_df, test_df)
    results_b = evaluate_drift(train_df, shifted_test_df)

    table_a = format_drift_table(results_a)
    table_b = format_drift_table(results_b)

    ref_missing = int((_normalize_weather(train_df["weather"]) == "missing").sum())
    test_missing = int((_normalize_weather(test_df["weather"]) == "missing").sum())
    test_heavy_before = int((_normalize_weather(test_df["weather"]) == "heavy_rain").sum())
    test_heavy_after = int((_normalize_weather(shifted_test_df["weather"]) == "heavy_rain").sum())

    section_md = "\n".join(
        [
            "## Task 5 — Responsible AI & Production Operations: Drift Detection",
            "",
            f"- **Reference (`data/train.csv`):** `{len(train_df):,}` rows (`weather=missing`: `{ref_missing}` rows).",
            f"- **Test (`data/test.csv`):** `{len(test_df):,}` rows (`weather=missing`: `{test_missing}` rows; `weather=heavy_rain`: `{test_heavy_before}` rows).",
            f"- **Shifted Test (`seed=42`):** `distance_km + 4.0`, and `{test_heavy_after - test_heavy_before}` non-`heavy_rain` rows (including missing weather) relabelled to `heavy_rain` to reach `{test_heavy_after}/{len(shifted_test_df)}` rows (`{test_heavy_after / len(shifted_test_df):.2%}`).",
            "",
            "### (a) Reference (`data/train.csv`) vs. Test (`data/test.csv`)",
            "",
            table_a,
            "",
            "### (b) Reference (`data/train.csv`) vs. Shifted Test (`distance_km + 4`, `heavy_rain = 25%`)",
            "",
            table_b,
            "",
            "### Retraining Policy",
            "",
            RETRAINING_RULE_TWO_SENTENCES,
        ]
    )

    if write_report:
        try:
            from app.main import upsert_parte_report_section

            upsert_parte_report_section("PARTE_DRIFT", section_md, report_path=report_path)
        except Exception:
            report_path.parent.mkdir(parents=True, exist_ok=True)
            existing = report_path.read_text(encoding="utf-8") if report_path.exists() else ""
            start_m, end_m = "<!-- PARTE_DRIFT_START -->", "<!-- PARTE_DRIFT_END -->"
            block = f"{start_m}\n{section_md}\n{end_m}"
            if start_m in existing and end_m in existing:
                s = existing.index(start_m)
                e = existing.index(end_m) + len(end_m)
                updated = existing[:s] + block + existing[e:]
            else:
                sep = "\n\n" if existing and not existing.endswith("\n\n") else ""
                updated = f"{existing}{sep}{block}\n"
            report_path.write_text(updated, encoding="utf-8")

    return {
        "table_a_rows": results_a,
        "table_b_rows": results_b,
        "table_a_md": table_a,
        "table_b_md": table_b,
        "retraining_rule": RETRAINING_RULE_TWO_SENTENCES,
        "report_markdown": section_md,
    }


if __name__ == "__main__":
    out = run_drift_analysis(write_report=True)
    print(out["report_markdown"])