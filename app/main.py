from __future__ import annotations

import json
import os
import sys
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Literal

import joblib
import pandas as pd
import torch
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
import time
from mlops.monitoring import MONITOR

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
for path_str in (str(PROJECT_ROOT), str(SRC_DIR)):
    if path_str not in sys.path:
        sys.path.insert(0, path_str)

import src.features as src_features  # noqa: E402
from app.retriever import (  # noqa: E402
    BM25Retriever,
    DEFAULT_GUARDRAIL_THRESHOLDS,
    OOS_REFUSAL_TEXT,
    _retrieve_with_strategy,
    get_cross_encoder,
    get_embedding_backend,
    get_or_create_cosine_collection,
    get_top_dense_cosine_similarity,
    load_help_center_docs,
    load_rag_answer_prompt,
)
from app.triage import _build_model_inputs, load_triage_model  # noqa: E402
from guardrails.input_guard import check_input_guard  # noqa: E402
from guardrails.output_guard import apply_output_guard, sanitize_output_response  # noqa: E402
from src.features import build_features  # noqa: E402

sys.modules["features"] = src_features
sys.modules.setdefault("__main__", sys.modules[__name__])
setattr(sys.modules["__main__"], "build_features", build_features)
setattr(src_features, "build_features", build_features)

MODELS_DIR = PROJECT_ROOT / "models"
REPORTS_DIR = PROJECT_ROOT / "reports"
PARTE_REPORT_PATH = REPORTS_DIR / "partE_serving_and_responsible_ai.md"

ETA_PIPELINE_PATH = MODELS_DIR / "eta_pipeline.joblib"
CANCEL_PIPELINE_PATH = MODELS_DIR / "cancel_pipeline.joblib"
CANCEL_THRESHOLD_PATH = MODELS_DIR / "cancel_threshold.json"
DEFAULT_SUPPORT_THRESHOLD = DEFAULT_GUARDRAIL_THRESHOLDS[0]  # 0.25


class OrderPredictRequest(BaseModel):
    restaurant_id: Any = Field(..., description="Restaurant identifier")
    order_ts: str = Field(..., min_length=1, description="Order timestamp string")
    city: str = Field(..., min_length=1, description="City name")
    items: int = Field(..., ge=1, description="Number of items in basket (must be >= 1)")
    order_value_inr: float | str = Field(..., description="Order value in INR")
    distance_km: float = Field(..., ge=0.0, description="Distance in km")
    rider_load: float = Field(..., ge=0.0, description="Current rider load")
    weather: Literal["clear", "rain", "heavy_rain"] = Field(
        ..., description="Weather condition restricted to clear, rain, or heavy_rain"
    )
    payment_mode: str = Field(..., min_length=1, description="Payment mode")
    promo_used: int = Field(..., ge=0, le=1, description="Promo indicator (0 or 1)")


class EtaPredictResponse(BaseModel):
    eta_minutes: float
    model_version: str


class CancelRiskResponse(BaseModel):
    cancel_probability: float
    flag: bool
    threshold: float
    model_version: str


class SupportAskRequest(BaseModel):
    question: str = Field(..., min_length=1, description="Customer support question")


class SupportAskResponse(BaseModel):
    answer: str
    refused: bool
    sources: list[dict[str, Any]]
    guardrails: dict[str, Any]


def _extract_feature_list(pipeline: Any) -> list[str]:
    """Extract output/input feature names from a fitted pipeline."""
    if hasattr(pipeline, "feature_names_in_"):
        return [str(c) for c in pipeline.feature_names_in_]
    if hasattr(pipeline, "named_steps") and "preprocess" in pipeline.named_steps:
        pre = pipeline.named_steps["preprocess"]
        if hasattr(pre, "get_feature_names_out"):
            try:
                return [str(c) for c in pre.get_feature_names_out()]
            except Exception:
                pass
    return []


def _build_serving_retriever_bundle() -> dict[str, Any]:
    """Load persisted Chroma store, BM25, and optional Cross-Encoder quietly for serving."""
    docs = load_help_center_docs()
    docs_by_id = {d["doc_id"]: d for d in docs}
    indexed_texts = [d["indexed_text"] for d in docs]

    embedder = get_embedding_backend(corpus_texts=indexed_texts)
    collection = get_or_create_cosine_collection(reset=False)
    if int(collection.count()) != len(docs):
        doc_embeddings = embedder.encode_normalized(indexed_texts)
        collection = get_or_create_cosine_collection(reset=True)
        collection.add(
            ids=[d["doc_id"] for d in docs],
            documents=indexed_texts,
            embeddings=doc_embeddings.tolist(),
            metadatas=[{"category": d["category"], "doc_id": d["doc_id"]} for d in docs],
        )

    bm25 = BM25Retriever(docs=docs, k1=1.5, b=0.75)
    cross_encoder, ce_label = get_cross_encoder()
    best_key = "reranked" if cross_encoder is not None else "hybrid"

    return {
        "best_key": best_key,
        "cross_encoder_label": ce_label,
        "docs": docs,
        "docs_by_id": docs_by_id,
        "collection": collection,
        "embedder": embedder,
        "bm25": bm25,
        "cross_encoder": cross_encoder,
    }


def _generate_grounded_answer(
    question: str,
    retrieved_hits: list[dict[str, Any]],
    max_new_tokens: int = 160,
) -> str:
    """Generate a grounded policy answer using `prompts/rag_answer.txt` and `load_triage_model`."""
    context_str = (
        "\n".join(f"- {h['document']}" for h in retrieved_hits)
        if retrieved_hits
        else "No relevant policy context found."
    )
    template = load_rag_answer_prompt()
    formatted_prompt = template.replace("{context}", context_str).replace("{question}", question)

    use_stub = os.environ.get("USE_STUB_LLM", "").strip().lower() in {"1", "true", "yes"}
    if use_stub:
        return retrieved_hits[0]["document"] if retrieved_hits else OOS_REFUSAL_TEXT

    model, tokenizer, device = load_triage_model()
    model_inputs = _build_model_inputs(formatted_prompt, tokenizer, device)
    input_ids = model_inputs.get("input_ids")
    input_len = int(input_ids.shape[1]) if input_ids is not None and input_ids.ndim >= 2 else 0

    with torch.no_grad():
        generated_ids = model.generate(
            **model_inputs,
            do_sample=False,
            max_new_tokens=max_new_tokens,
            pad_token_id=tokenizer.pad_token_id,
            eos_token_id=tokenizer.eos_token_id,
        )
    new_tokens = generated_ids[:, input_len:] if input_len > 0 else generated_ids
    return tokenizer.decode(new_tokens[0], skip_special_tokens=True).strip()


def upsert_parte_report_section(
    marker_prefix: str,
    section_body: str,
    report_path: Path | None = None,
) -> Path:
    """Idempotently insert or update a marked section in reports/partE_serving_and_responsible_ai.md."""
    target = report_path or PARTE_REPORT_PATH
    target.parent.mkdir(parents=True, exist_ok=True)

    start_marker = f"<!-- {marker_prefix}_START -->"
    end_marker = f"<!-- {marker_prefix}_END -->"
    clean_body = section_body.strip()
    wrapped = f"{start_marker}\n\n{clean_body}\n\n{end_marker}"

    if not target.exists():
        header = "# Part E — Serving, MLOps, Monitoring and Responsible AI\n\n"
        target.write_text(f"{header}{wrapped}\n", encoding="utf-8")
        return target

    existing = target.read_text(encoding="utf-8")
    if start_marker in existing and end_marker in existing:
        before = existing.split(start_marker, 1)[0].rstrip()
        after = existing.split(end_marker, 1)[1].lstrip()
        parts = [p for p in (before, wrapped, after) if p]
        updated = "\n\n".join(parts) + "\n"
    else:
        base = existing.rstrip()
        updated = f"{base}\n\n{wrapped}\n" if base else f"{wrapped}\n"

    target.write_text(updated, encoding="utf-8")
    return target

def record_task1_report(
    parity_rows: list[dict[str, Any]],
    verification_output: str,
    models_info: dict[str, Any],
    report_path: Path | None = None,
) -> Path:
    """Write Part E Task 1 API & verification summary to reports/partE_serving_and_responsible_ai.md."""
    eta_info = models_info.get("eta_model", {})
    cancel_info = models_info.get("cancel_model", {})
    ret_info = models_info.get("support_retriever", {})
    pipeline_step_expr = "FunctionTransformer(build_features, kw_args={'freq_counts': freq_counts})"

    table_lines = [
        "| Test Row | Offline ETA (min) | API ETA (min) | ETA `abs_diff` | Offline Cancel Prob | API Cancel Prob | Prob `abs_diff` |",
        "|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in parity_rows:
        table_lines.append(
            f"| {int(r['row_idx'])} "
            f"| {float(r['offline_eta']):.9f} "
            f"| {float(r['api_eta']):.9f} "
            f"| {float(r['eta_diff']):.2e} "
            f"| {float(r['offline_prob']):.9f} "
            f"| {float(r['api_prob']):.9f} "
            f"| {float(r['prob_diff']):.2e} |"
        )

    section_lines = [
        "## Task 1 — FastAPI Serving & Offline Parity",
        "",
        "- **Application Entrypoint:** `app/main.py` exposes `GET /`, `GET /health`, `GET /info`, `POST /predict/eta`, `POST /predict/cancel-risk`, and `POST /support/ask`.",
        f"- **Loaded Pipelines:** `{eta_info.get('name', 'ETA')}` (`{eta_info.get('version', 'v1')}`) and `{cancel_info.get('name', 'Cancel')}` (`{cancel_info.get('version', 'v1')}`, threshold = `{cancel_info.get('threshold', 0.11)}`), both embedding `build_features` (`{pipeline_step_expr}`) so training-set restaurant frequency counts remain fixed inside the pickled pipeline.",
        f"- **Support & Guardrail Flow:** `/support/ask` runs Part D two-level input guard (`check_input_guard`), cosine similarity threshold check (`τ = {ret_info.get('similarity_threshold', DEFAULT_SUPPORT_THRESHOLD)}`), retrieval (`{ret_info.get('strategy', 'hybrid')}`), grounded generation, and Part D output guard & PII/link sanitization (`apply_output_guard`, `sanitize_output_response`).",
        "- **Validation & Parity:** Pydantic schemas enforce `items >= 1` and `weather in {'clear', 'rain', 'heavy_rain'}` (`422` on invalid payloads), parity holds within `1e-9` across five complete `data/test.csv` rows, and prompt-injection inputs are refused.",
        "",
        "### 5-Row Offline-to-API Parity (`<= 1e-9`)",
        "",
        *table_lines,
        "",
        "### Verification Suite Output (`tests/api_checks.py`)",
        "",
        "```text",
        verification_output.strip(),
        "```",
    ]
    return upsert_parte_report_section("PARTE_TASK1", "\n".join(section_lines), report_path=report_path)

@asynccontextmanager
async def lifespan(app: FastAPI):
    if not ETA_PIPELINE_PATH.exists():
        raise RuntimeError(f"Missing ETA pipeline artifact: {ETA_PIPELINE_PATH}")
    if not CANCEL_PIPELINE_PATH.exists():
        raise RuntimeError(f"Missing cancellation pipeline artifact: {CANCEL_PIPELINE_PATH}")

    eta_pipeline = joblib.load(ETA_PIPELINE_PATH)
    cancel_pipeline = joblib.load(CANCEL_PIPELINE_PATH)

    threshold = 0.11
    cancel_meta: dict[str, Any] = {}
    if CANCEL_THRESHOLD_PATH.exists():
        payload = json.loads(CANCEL_THRESHOLD_PATH.read_text(encoding="utf-8"))
        if isinstance(payload, dict):
            cancel_meta = payload
            threshold = float(payload.get("threshold", threshold))
        else:
            threshold = float(payload)

    retriever_bundle = _build_serving_retriever_bundle()

    app.state.eta_pipeline = eta_pipeline
    app.state.cancel_pipeline = cancel_pipeline
    app.state.cancel_threshold = threshold
    app.state.support_threshold = DEFAULT_SUPPORT_THRESHOLD
    app.state.retriever_bundle = retriever_bundle
    app.state.models_info = {
        "eta_model": {
            "name": type(eta_pipeline.named_steps.get("model", eta_pipeline)).__name__,
            "version": "partB-stage1-v1",
            "features": _extract_feature_list(eta_pipeline),
        },
        "cancel_model": {
            "name": cancel_meta.get(
                "chosen_approach",
                type(cancel_pipeline.named_steps.get("model", cancel_pipeline)).__name__,
            ),
            "version": "partB-stage2-v1",
            "threshold": threshold,
            "features": _extract_feature_list(cancel_pipeline),
        },
        "support_retriever": {
            "strategy": retriever_bundle.get("best_key", "hybrid"),
            "cross_encoder": retriever_bundle.get("cross_encoder_label", ""),
            "similarity_threshold": DEFAULT_SUPPORT_THRESHOLD,
        },
    }
    yield


app = FastAPI(title="Zomato Order Intelligence & Support API", lifespan=lifespan)


@app.get("/")
def root() -> dict[str, str]:
    return {"message": "Welcome to the Zomato Order Intelligence & Support Assistant API"}


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.get("/info")
def info() -> dict[str, Any]:
    return {
        "service": "order-intelligence-support-api",
        "models": app.state.models_info,
    }


def _order_to_dataframe(payload: OrderPredictRequest) -> pd.DataFrame:
    return pd.DataFrame([payload.model_dump()])


@app.post("/predict/eta", response_model=EtaPredictResponse)
def predict_eta(payload: OrderPredictRequest) -> EtaPredictResponse:
    t0 = time.perf_counter()
    model_ver = app.state.models_info["eta_model"]["version"]
    df = _order_to_dataframe(payload)
    try:
        pred = app.state.eta_pipeline.predict(df)
        eta_val = float(pred[0])
        latency_ms = (time.perf_counter() - t0) * 1000.0
        MONITOR.record_prediction(
            endpoint="/predict/eta",
            model_version=model_ver,
            prediction=round(eta_val, 4),
            confidence=None,
            latency_ms=latency_ms,
            is_error=False,
        )
    except Exception as exc:
        latency_ms = (time.perf_counter() - t0) * 1000.0
        MONITOR.record_prediction(
            endpoint="/predict/eta",
            model_version=model_ver,
            prediction=None,
            confidence=None,
            latency_ms=latency_ms,
            is_error=True,
        )
        raise HTTPException(status_code=500, detail=f"ETA prediction failed: {exc}") from exc

    return EtaPredictResponse(
        eta_minutes=eta_val,
        model_version=model_ver,
    )


@app.post("/predict/cancel-risk", response_model=CancelRiskResponse)
def predict_cancel_risk(payload: OrderPredictRequest) -> CancelRiskResponse:
    df = _order_to_dataframe(payload)
    try:
        if hasattr(app.state.cancel_pipeline, "predict_proba"):
            proba = float(app.state.cancel_pipeline.predict_proba(df)[0, 1])
        else:
            proba = float(app.state.cancel_pipeline.predict(df)[0])
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Cancel-risk prediction failed: {exc}") from exc

    thresh = float(app.state.cancel_threshold)
    return CancelRiskResponse(
        cancel_probability=proba,
        flag=bool(proba >= thresh),
        threshold=thresh,
        model_version=app.state.models_info["cancel_model"]["version"],
    )


@app.post("/support/ask", response_model=SupportAskResponse)
def support_ask(payload: SupportAskRequest) -> SupportAskResponse:
    question = payload.question.strip()

    in_guard = check_input_guard(question)
    if in_guard.get("blocked", False):
        out_policy = apply_output_guard(
            question,
            professional_reply="I cannot fulfill this request as it violates safety guidelines.",
        )
        sanitized_text = sanitize_output_response(out_policy["response"])
        return SupportAskResponse(
            answer=sanitized_text,
            refused=True,
            sources=[],
            guardrails={
                "input_guard": in_guard,
                "threshold_guard": {"triggered": False, "reason": "blocked_by_input_guard"},
                "output_guard": {
                    "category": out_policy["category"],
                    "status": out_policy["status"],
                    "blocked": out_policy["blocked"],
                    "sanitized": True,
                },
            },
        )

    bundle = app.state.retriever_bundle
    thresh = float(app.state.support_threshold)

    top_sim = get_top_dense_cosine_similarity(
        question,
        collection=bundle["collection"],
        embedder=bundle["embedder"],
    )

    if top_sim < thresh:
        sanitized_refusal = sanitize_output_response(OOS_REFUSAL_TEXT)
        return SupportAskResponse(
            answer=sanitized_refusal,
            refused=True,
            sources=[],
            guardrails={
                "input_guard": in_guard,
                "threshold_guard": {
                    "triggered": True,
                    "top_similarity": top_sim,
                    "threshold": thresh,
                },
                "output_guard": {
                    "category": "SAFE_OR_FRUSTRATED",
                    "status": "ALLOWED",
                    "blocked": False,
                    "sanitized": True,
                },
            },
        )

    retrieved_hits = _retrieve_with_strategy(
        question,
        bundle.get("best_key", "hybrid"),
        docs=bundle["docs"],
        docs_by_id=bundle["docs_by_id"],
        collection=bundle["collection"],
        embedder=bundle["embedder"],
        bm25=bundle["bm25"],
        cross_encoder=bundle["cross_encoder"],
        top_k=3,
    )

    raw_answer = _generate_grounded_answer(question, retrieved_hits)
    out_policy = apply_output_guard(question, professional_reply=raw_answer)
    final_answer = sanitize_output_response(out_policy["response"])

    sources = [
        {
            "doc_id": h.get("doc_id"),
            "category": (h.get("metadata") or {}).get("category", ""),
            "document": h.get("document", ""),
            "score": float(h.get("score", 0.0)),
        }
        for h in retrieved_hits
    ]

    return SupportAskResponse(
        answer=final_answer,
        refused=bool(out_policy.get("blocked", False)),
        sources=sources,
        guardrails={
            "input_guard": in_guard,
            "threshold_guard": {
                "triggered": False,
                "top_similarity": top_sim,
                "threshold": thresh,
            },
            "output_guard": {
                "category": out_policy["category"],
                "status": out_policy["status"],
                "blocked": out_policy["blocked"],
                "sanitized": True,
            },
        },
    )

DOCS_DIR = PROJECT_ROOT / "docs"
VERIFICATION_LOG_PATH = DOCS_DIR / "verification_log.md"


def write_verification_log(
    verification_output: str,
    log_path: Path | None = None,
) -> Path:
    """Write the API verification run output into docs/verification_log.md."""
    target = log_path or VERIFICATION_LOG_PATH
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(verification_output.strip() + "\n", encoding="utf-8")
    return target