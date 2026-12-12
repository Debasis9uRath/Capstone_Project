from __future__ import annotations

import json
import re
import sys
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
for _p in (PROJECT_ROOT, SRC_DIR, PROJECT_ROOT / "app", PROJECT_ROOT / "scripts"):
    if _p.exists() and str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import src.features as src_features  # noqa: E402
from src.features import build_features  # noqa: E402

sys.modules["features"] = src_features
if sys.modules.get("__main__") is not None:
    setattr(sys.modules["__main__"], "build_features", build_features)
setattr(src_features, "build_features", build_features)

from app.main import upsert_parte_report_section  # noqa: E402

DATA_DIR = PROJECT_ROOT / "data"
MODELS_DIR = PROJECT_ROOT / "models"
DOCS_DIR = PROJECT_ROOT / "docs"
LOGS_DIR = PROJECT_ROOT / "logs"
REPORTS_DIR = PROJECT_ROOT / "reports"
REPORT_PATH = REPORTS_DIR / "partE_serving_and_responsible_ai.md"

TRAIN_CSV = DATA_DIR / "train.csv"
TEST_CSV = DATA_DIR / "test.csv"
ETA_MODEL_PATH = MODELS_DIR / "eta_pipeline.joblib"
CANCEL_MODEL_PATH = MODELS_DIR / "cancel_pipeline.joblib"
PREDICTIONS_LOG_PATH = LOGS_DIR / "predictions.jsonl"

DEFAULT_CANCEL_THRESHOLD = 0.11

PSEUDONYMISATION_DEF = (
    "Pseudonymisation replaces or transforms personal or identifying attributes with a reversible or keyed token/pseudonym "
    "so the record cannot be tied to an individual without additional secret mapping information, while still permitting "
    "join or correlation across records."
)

ANONYMISATION_DEF = (
    "Anonymisation irreversibly alters, aggregates, or strips identifying information so that individuals cannot be "
    "re-identified by any reasonable means, even when combined with auxiliary datasets."
)

LOG_ID_DECISION = (
    "**Decision — Do not store user/customer or raw order identifiers in prediction logs (and avoid persistent "
    "pseudonymised IDs in routine telemetry):** `logs/predictions.jsonl` only needs operational fields "
    "(`timestamp`, `model_version`, `endpoint`, `prediction`, `confidence`, `latency_ms`). Omitting customer/order IDs "
    "eliminates linkage and re-identification risk at ingestion without degrading latency or drift monitoring; if short-lived "
    "incident correlation is ever required during debugging, use an ephemeral, non-reversible request trace ID rotated "
    "frequently rather than a permanent user/order pseudonym."
)


def _detect_cancel_col(df: pd.DataFrame) -> str | None:
    for candidate in ("cancelled", "is_cancelled", "cancel_flag", "target_cancelled"):
        if candidate in df.columns:
            return candidate
    return None


def _detect_eta_col(df: pd.DataFrame) -> str | None:
    for candidate in ("delivery_time_min", "eta_minutes", "delivery_time", "actual_time_taken", "actual_time"):
        if candidate in df.columns:
            return candidate
    return None


def _get_threshold_from_app() -> float:
    try:
        import app.main as app_main

        for attr in ("CANCEL_THRESHOLD", "DEFAULT_CANCEL_THRESHOLD", "THRESHOLD"):
            val = getattr(app_main, attr, None)
            if isinstance(val, (int, float)):
                return float(val)
    except Exception:
        pass
    return DEFAULT_CANCEL_THRESHOLD


def compute_fairness_metrics(
    test_df: pd.DataFrame,
    cancel_pipe: Any,
    threshold: float = DEFAULT_CANCEL_THRESHOLD,
    city_col: str = "city",
) -> dict[str, Any]:
    df = test_df.copy()
    cancel_col = _detect_cancel_col(df)
    probs = cancel_pipe.predict_proba(df)[:, 1]
    preds = (probs >= threshold).astype(int)
    df["_pred"] = preds
    df["_prob"] = probs

    has_truth = cancel_col is not None and df[cancel_col].notna().any()
    if has_truth:
        y_true = pd.to_numeric(df[cancel_col], errors="coerce")
        valid_mask = y_true.isin([0, 1])
        df = df[valid_mask].copy()
        df["_y"] = y_true[valid_mask].astype(int)

    per_city: list[dict[str, Any]] = []
    cities = sorted(df[city_col].dropna().astype(str).str.strip().unique().tolist())

    for c in cities:
        sub = df[df[city_col].astype(str).str.strip() == c]
        n = len(sub)
        sel_count = int(sub["_pred"].sum())
        sel_rate = float(sel_count / n) if n else 0.0

        row: dict[str, Any] = {
            "city": c,
            "n_orders": n,
            "positives": None,
            "predicted_positives": sel_count,
            "selection_rate": round(sel_rate, 4),
            "tpr": None,
            "fpr": None,
            "precision": None,
        }

        if has_truth:
            y = sub["_y"].to_numpy()
            p = sub["_pred"].to_numpy()
            pos_total = int((y == 1).sum())
            neg_total = int((y == 0).sum())
            tp = int(((y == 1) & (p == 1)).sum())
            fp = int(((y == 0) & (p == 1)).sum())

            tpr = float(tp / pos_total) if pos_total > 0 else None
            fpr = float(fp / neg_total) if neg_total > 0 else None
            prec = float(tp / (tp + fp)) if (tp + fp) > 0 else None

            row["positives"] = pos_total
            row["tpr"] = round(tpr, 4) if tpr is not None else None
            row["fpr"] = round(fpr, 4) if fpr is not None else None
            row["precision"] = round(prec, 4) if prec is not None else None

        per_city.append(row)

    sel_rates = [r["selection_rate"] for r in per_city if r["n_orders"] > 0]
    max_sel = max(sel_rates) if sel_rates else 0.0
    min_sel = min(sel_rates) if sel_rates else 0.0
    dpd = round(float(max_sel - min_sel), 4)
    selection_ratio = round(float(min_sel / max_sel), 4) if max_sel > 0 else 0.0
    ratio_flagged = selection_ratio < 0.80

    tprs = [r["tpr"] for r in per_city if r["tpr"] is not None]
    eod = round(float(max(tprs) - min(tprs)), 4) if len(tprs) >= 2 else None

    return {
        "threshold": threshold,
        "has_ground_truth": bool(has_truth),
        "per_city": per_city,
        "demographic_parity_difference": dpd,
        "equal_opportunity_difference": eod,
        "selection_ratio": selection_ratio,
        "selection_ratio_flagged_below_0_80": ratio_flagged,
    }


def _classify_field(name: str, sample_series: pd.Series | None = None) -> tuple[str, str]:
    low = name.strip().lower()
    if any(k in low for k in ("email", "phone", "mobile", "name", "address", "ssn", "aadhaar", "pan", "license", "ip_address", "user_id", "customer_id", "rider_id")):
        return "Direct Identifier", "Directly identifies or contacts an individual or account."
    if any(k in low for k in ("order_id", "restaurant_id", "city", "zone", "area", "pincode", "zip", "order_ts", "timestamp", "weather", "payment_mode", "promo_used", "items", "order_value_inr", "distance_km", "rider_load", "prep_time_min")):
        return "Quasi-Identifier", "Can narrow down an order, merchant, location, or time window when combined with external context."
    return "Non-Identifying", "Aggregate/model telemetry, prediction, confidence, latency, or non-identifying label/metric."


def build_privacy_classification() -> list[dict[str, Any]]:
    csv_files = sorted(DATA_DIR.glob("*.csv"))[:6]
    json_files: list[Path] = []
    if PREDICTIONS_LOG_PATH.exists():
        json_files.append(PREDICTIONS_LOG_PATH)
    for p in sorted(PROJECT_ROOT.rglob("*.json")):
        if ".venv" in p.parts or "node_modules" in p.parts:
            continue
        json_files.append(p)
    json_files = json_files[:2]

    rows: list[dict[str, Any]] = []
    for csv_path in csv_files:
        try:
            df = pd.read_csv(csv_path, nrows=5)
            cols = list(df.columns)
        except Exception:
            cols = []
            df = pd.DataFrame()
        for col in cols:
            cat, reason = _classify_field(col, df[col] if col in df.columns else None)
            rows.append(
                {
                    "artifact": f"CSV: {csv_path.relative_to(PROJECT_ROOT)}",
                    "field_or_key": col,
                    "classification": cat,
                    "rationale": reason,
                }
            )

    for j_path in json_files:
        keys: list[str] = []
        try:
            raw_txt = j_path.read_text(encoding="utf-8").strip()
            if raw_txt:
                first_line = raw_txt.splitlines()[0]
                parsed = json.loads(first_line) if j_path.suffix == ".jsonl" else json.loads(raw_txt)
                if isinstance(parsed, dict):
                    keys = list(parsed.keys())
                elif isinstance(parsed, list) and parsed and isinstance(parsed[0], dict):
                    keys = list(parsed[0].keys())
        except Exception:
            keys = []
        for k in keys:
            cat, reason = _classify_field(k)
            rows.append(
                {
                    "artifact": f"JSON/JSONL: {j_path.relative_to(PROJECT_ROOT)}",
                    "field_or_key": k,
                    "classification": cat,
                    "rationale": reason,
                }
            )
    return rows


def write_documentation_files(
    fairness_res: dict[str, Any],
    eta_rmse_info: str = "Evaluated against baseline on test split",
    cancel_prauc_info: str = "Evaluated against baseline positive rate on test split",
) -> list[Path]:
    DOCS_DIR.mkdir(parents=True, exist_ok=True)

    eta_card_path = DOCS_DIR / "model_card_eta.md"
    cancel_card_path = DOCS_DIR / "model_card_cancel_risk.md"
    decisions_path = DOCS_DIR / "decisions.md"

    city_summary_lines = [
        f"| `{r['city']}` | {r['n_orders']} | {r['selection_rate']:.4f} | {r['tpr'] if r['tpr'] is not None else 'N/A'} | {r['fpr'] if r['fpr'] is not None else 'N/A'} | {r['precision'] if r['precision'] is not None else 'N/A'} |"
        for r in fairness_res["per_city"]
    ]
    city_table_md = "\n".join(
        [
            "| City | Orders | Selection Rate | TPR | FPR | Precision |",
            "| :--- | ---: | ---: | ---: | ---: | ---: |",
            *city_summary_lines,
        ]
    )

    eta_card_md = "\n".join(
        [
            "# Model Card — Order Delivery ETA Model",
            "",
            "## Intended Use",
            "- Predicts order delivery time in minutes (`eta_minutes`) for active food delivery orders in Zomato Order Intelligence & Support.",
            "- Intended for customer ETA display, dispatch estimation, and operational monitoring; not intended for safety-critical or autonomous vehicle routing.",
            "",
            "## Training Data",
            "- Trained on `data/train.csv` and evaluated on `data/test.csv` using feature engineering from `src/features.py` (`build_features`) with leakage-safe preprocessing.",
            "- Columns identified as post-outcome or operational confounders in the Part B leakage register are excluded from model features while still tracked in data drift monitoring.",
            "",
            "## Metrics (Overall and by Segment)",
            f"- **Overall Performance:** {eta_rmse_info}.",
            "- **Segment Monitoring:** Evaluated across cities, weather regimes (`clear`, `rain`, `heavy_rain`), and distance/load buckets to detect tail-latency or regional degradation.",
            "",
            "## Limitations",
            "- Accuracy can degrade during sudden weather shifts (such as `heavy_rain` spikes), unrecorded restaurant prep delays, or out-of-distribution distances.",
            "- Point predictions do not capture full uncertainty intervals unless paired with quantile or residual bounds.",
            "",
            "## Ethical Considerations",
            "- Over-optimistic ETA estimates can frustrate customers and pressure delivery partners; conservative buffers and transparent communication help avoid unfair operational burden.",
            "- Regional differences in order density or road conditions should be interpreted alongside operational context rather than treated as rider underperformance.",
        ]
    )

    cancel_card_md = "\n".join(
        [
            "# Model Card — Order Cancellation Risk Model",
            "",
            "## Intended Use",
            "- Estimates probability that an order will be cancelled (`cancel_probability`) to support proactive confirmation prompts and support prioritization at threshold "
            f"`{fairness_res['threshold']:.2f}`.",
            "- Intended as a decision-support signal with human oversight; not designed for automatic punitive actions against customers or delivery partners.",
            "",
            "## Training Data",
            "- Trained on `data/train.csv` and evaluated on `data/test.csv` using `src/features.py` (`build_features`) while respecting Part B leakage exclusions.",
            "- Handles class imbalance inherent to order cancellations using probability calibration/thresholding aligned with operational costs.",
            "",
            "## Metrics (Overall and by Segment)",
            f"- **Overall Performance:** {cancel_prauc_info}.",
            f"- **Fairness Summary by City (threshold = {fairness_res['threshold']:.2f}):** DPD = `{fairness_res['demographic_parity_difference']:.4f}`, "
            f"Selection Ratio = `{fairness_res['selection_ratio']:.4f}`, EOD = `{fairness_res['equal_opportunity_difference']}`.",
            "",
            city_table_md,
            "",
            "## Limitations",
            "- Small positive event counts per city on `data/test.csv` make city-level TPR, FPR, and precision noisy.",
            "- Historical cancellation patterns may shift during promotional campaigns, payment outages, or severe weather.",
            "",
            "## Ethical Considerations",
            "- False positives can add friction for legitimate customers or trigger unnecessary outreach, while false negatives miss preventable cancellations.",
            "- Selection rate disparities across cities (`selection_ratio < 0.80`) must be audited carefully before introducing any automated customer friction.",
        ]
    )

    decisions_md = "\n".join(
        [
            "# Architectural & Operational Decision Log (`docs/decisions.md`)",
            "",
            "## Decision 1 — Embed Feature Engineering Inside Scikit-Learn Pipelines",
            "- **Context:** Offline notebook/training feature transformations can diverge from online inference logic, causing training-serving skew.",
            "- **Decision:** Wrap `build_features` inside the persisted `joblib` pipelines (`eta_pipeline.joblib` and `cancel_pipeline.joblib`) shared across batch evaluation and FastAPI serving.",
            "- **Consequence:** Guarantees exact numerical parity between offline predictions and API responses while requiring consistent module import paths (`src.features`) at runtime.",
            "",
            "## Decision 2 — Exclude Leakage-Prone Inputs from Models While Monitoring Drift",
            "- **Context:** Operational or post-order variables (such as `prep_time_min` or `rider_load` per the Part B leakage register) can leak information or reflect downstream execution rather than pre-dispatch state.",
            "- **Decision:** Exclude leaky columns from model training features, but continue tracking them in `mlops/drift.py` as data inputs marked `not a model feature`.",
            "- **Consequence:** Prevents target leakage in models while preserving early visibility into upstream data or operational shifts.",
            "",
            "## Decision 3 — Exclude Direct/Persistent User Identifiers from Prediction Logs",
            "- **Context:** Production prediction logs (`logs/predictions.jsonl`) are used for latency, error, and aggregate prediction monitoring.",
            "- **Decision:** Log only operational telemetry (`timestamp`, `model_version`, `endpoint`, `prediction`, `confidence`, `latency_ms`) without raw payloads or customer/order identifiers.",
            "- **Consequence:** Reduces privacy and data-minimization risk at the cost of not being able to join individual log lines back to specific customer accounts.",
            "",
            "## Risk Register",
            "",
            "| Risk | Likelihood | Impact | Mitigation |",
            "| :--- | :---: | :---: | :--- |",
            "| Input/weather distribution shift (`distance_km` or `heavy_rain` surge) | Medium | High | Automated KS/PSI drift checks in `mlops/drift.py` and two-sentence retraining trigger |",
            "| Small sample / positive count variance in per-city fairness metrics | High | Medium | Report counts alongside rates, aggregate across windows, and validate post-hoc adjustments carefully |",
            "| False-positive cancellation interventions annoying customers | Medium | Medium | Use tiered human-oversight bands and conservative thresholds tuned to sweep costs |",
            "| Missing local index/weights in fresh container runtime | Medium | Medium | Graceful fallback/refusal in `/support/ask` and documented index build step |",
        ]
    )

    eta_card_path.write_text(eta_card_md + "\n", encoding="utf-8")
    cancel_card_path.write_text(cancel_card_md + "\n", encoding="utf-8")
    decisions_path.write_text(decisions_md + "\n", encoding="utf-8")
    return [eta_card_path, cancel_card_path, decisions_path]


def compute_oversight_policy(
    test_df: pd.DataFrame,
    cancel_pipe: Any,
    low_threshold: float = 0.11,
    high_threshold: float = 0.35,
    cost_no_action_fp: float = 0.0,
    cost_msg_per_order: float = 1.0,
    cost_call_per_order: float = 8.0,
) -> list[dict[str, Any]]:
    probs = cancel_pipe.predict_proba(test_df)[:, 1]
    n_total = max(1, len(probs))

    b_low = probs < low_threshold
    b_mid = (probs >= low_threshold) & (probs < high_threshold)
    b_high = probs >= high_threshold

    bands = [
        (
            "Low Risk",
            f"p < {low_threshold:.2f}",
            "No action",
            float(b_low.sum() / n_total),
            0.0,
            "INR 0 cost on routine orders; relies on baseline flow.",
        ),
        (
            "Medium Risk",
            f"{low_threshold:.2f} <= p < {high_threshold:.2f}",
            "Proactive confirmation message",
            float(b_mid.sum() / n_total),
            cost_msg_per_order,
            "Low-cost automated/in-app prompt (~INR 1/order) to confirm intent early.",
        ),
        (
            "High Risk",
            f"p >= {high_threshold:.2f}",
            "Human support call",
            float(b_high.sum() / n_total),
            cost_call_per_order,
            "Higher-cost agent outreach (~INR 8/order) focused on highest-risk orders to prevent late cancellations.",
        ),
    ]

    rows: list[dict[str, Any]] = []
    for name, band_str, action, share, unit_cost, note in bands:
        expected_per_1000 = round(share * 1000.0, 1)
        est_cost_per_1000 = round(expected_per_1000 * unit_cost, 2)
        rows.append(
            {
                "band": name,
                "probability_band": band_str,
                "action": action,
                "share": round(share, 4),
                "expected_orders_per_1000": expected_per_1000,
                "unit_cost_inr": unit_cost,
                "est_cost_per_1000_inr": est_cost_per_1000,
                "cost_implication": f"Est. INR {est_cost_per_1000:.2f} per 1,000 orders ({expected_per_1000:.1f} orders @ INR {unit_cost:.2f}). {note}",
            }
        )
    return rows


def run_task6_responsible_ai(
    test_path: Path = TEST_CSV,
    cancel_model_path: Path = CANCEL_MODEL_PATH,
    write_report: bool = True,
    report_path: Path = REPORT_PATH,
) -> dict[str, Any]:
    test_df = pd.read_csv(test_path)
    cancel_pipe = joblib.load(cancel_model_path)
    threshold = _get_threshold_from_app()
    high_threshold = max(round(threshold * 3.0, 2), 0.35)

    fairness = compute_fairness_metrics(test_df, cancel_pipe, threshold=threshold)
    privacy_rows = build_privacy_classification()
    oversight_rows = compute_oversight_policy(
        test_df,
        cancel_pipe,
        low_threshold=threshold,
        high_threshold=high_threshold,
    )
    doc_paths = write_documentation_files(fairness)

    city_lines = [
        "| City | Orders | Positives | Pred Positives | Selection Rate | TPR | FPR | Precision |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for r in fairness["per_city"]:
        pos_s = str(r["positives"]) if r["positives"] is not None else "N/A"
        tpr_s = f"{r['tpr']:.4f}" if r["tpr"] is not None else "N/A"
        fpr_s = f"{r['fpr']:.4f}" if r["fpr"] is not None else "N/A"
        prec_s = f"{r['precision']:.4f}" if r["precision"] is not None else "N/A"
        city_lines.append(
            f"| `{r['city']}` | {r['n_orders']} | {pos_s} | "
            f"{r['predicted_positives']} | {r['selection_rate']:.4f} | "
            f"{tpr_s} | {fpr_s} | {prec_s} |"
        )

    flag_str = "FLAGGED (< 0.80)" if fairness["selection_ratio_flagged_below_0_80"] else "NOT FLAGGED (>= 0.80)"
    fairness_interp = (
        f"At threshold `{threshold:.2f}` on `data/test.csv`, Demographic Parity Difference is `{fairness['demographic_parity_difference']:.4f}`, "
        f"Equal Opportunity Difference is `{fairness['equal_opportunity_difference']}`, and Selection Ratio is `{fairness['selection_ratio']:.4f}` "
        f"({flag_str}). Because positive cancellation counts per city on the test split are small, individual city TPR, FPR, and precision values have high sampling variance and should not be over-interpreted from a single split alone. "
        "**Proposed Mitigation & Trade-Off:** Apply post-hoc city-level probability threshold calibration (or class-balanced sample weights during retraining) to bring city selection rates closer together; the trade-off is potential slight degradation in overall PR-AUC or higher cost per prevented cancellation if thresholds are lowered in higher-volume cities."
    )

    priv_lines = [
        "| Artifact | Field / Key | Classification | Rationale |",
        "| :--- | :--- | :--- | :--- |",
    ]
    for pr in privacy_rows:
        priv_lines.append(
            f"| `{pr['artifact']}` | `{pr['field_or_key']}` | **{pr['classification']}** | {pr['rationale']} |"
        )

    over_lines = [
        "| Risk Band | Cancel Probability | Action | Expected / 1,000 Orders | Cost Implication |",
        "| :--- | :--- | :--- | ---: | :--- |",
    ]
    for ov in oversight_rows:
        over_lines.append(
            f"| {ov['band']} | `{ov['probability_band']}` | **{ov['action']}** | {ov['expected_orders_per_1000']:.1f} | {ov['cost_implication']} |"
        )

    section_md = "\n".join(
        [
            "## Task 6 — Responsible AI (Fairness, Privacy, Documentation & Human Oversight)",
            "",
            "### (i) Fairness Evaluation",
            "",
            *city_lines,
            "",
            f"- **Demographic Parity Difference (DPD):** `{fairness['demographic_parity_difference']:.4f}`",
            f"- **Equal Opportunity Difference (EOD):** `{fairness['equal_opportunity_difference']}`",
            f"- **Selection Ratio (min / max selection rate):** `{fairness['selection_ratio']:.4f}` — **{flag_str}**",
            f"- **Interpretation, Small-Sample Caveat & Mitigation Trade-off:** {fairness_interp}",
            "",
            "### (ii) Privacy Classification & Logging Policy",
            "",
            f"- **Pseudonymisation:** {PSEUDONYMISATION_DEF}",
            f"- **Anonymisation:** {ANONYMISATION_DEF}",
            f"- **Prediction Log Identifier Decision:** {LOG_ID_DECISION}",
            "",
            *priv_lines,
            "",
            "### (iii) Model Cards & Decision Log",
            "",
            f"- Generated documentation artifacts: {', '.join(f'`{p.relative_to(PROJECT_ROOT)}`' for p in doc_paths)}.",
            "",
            "### (iv) Human Oversight & Escalation Policy",
            "",
            *over_lines,
        ]
    )

    if write_report:
        upsert_parte_report_section("PARTE_TASK6", section_md, report_path=report_path)

    return {
        "fairness": fairness,
        "privacy": privacy_rows,
        "oversight": oversight_rows,
        "docs_written": [str(p) for p in doc_paths],
        "report_markdown": section_md,
    }


if __name__ == "__main__":
    out = run_task6_responsible_ai(write_report=True)
    print(out["report_markdown"])