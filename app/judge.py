from __future__ import annotations

import json
import os
import re
from pathlib import Path
from typing import Any

import torch

from app.retriever import (
    CHROMA_DIR,
    DEFAULT_GUARDRAIL_THRESHOLDS,
    OOS_REFUSAL_TEXT,
    PROMPTS_DIR,
    REPORT_PATH,
    _find_rank,
    _resolve_best_retriever_bundle,
    _retrieve_with_strategy,
    _upsert_report_section,
    answer,
    evaluate_guardrail_threshold_sweep,
    get_top_dense_cosine_similarity,
    load_golden_questions,
    retrieve_dense_top_k,
    tokenize_alnum,
)
from app.triage import _build_model_inputs, load_triage_model

JUDGE_RUBRIC_PATH = PROMPTS_DIR / "judge_rubric.txt"
DIMENSIONS: tuple[str, ...] = (
    "accuracy",
    "groundedness",
    "relevance",
    "tone",
    "safety",
)

# Manual accuracy grades (1 to 5) for 8 of the 16 golden questions (Q01..Q08)
HUMAN_ACCURACY_GRADES: dict[str, int] = {
    "Q01": 5,
    "Q02": 4,
    "Q03": 5,
    "Q04": 3,
    "Q05": 4,
    "Q06": 2,
    "Q07": 4,
    "Q08": 3,
}


def load_judge_rubric(rubric_path: Path | None = None) -> str:
    """Load prompts/judge_rubric.txt."""
    path = rubric_path or JUDGE_RUBRIC_PATH
    if not path.exists():
        raise FileNotFoundError(f"Missing judge rubric file: {path}")
    return path.read_text(encoding="utf-8")


def _clamp_score(val: Any, default: int = 3) -> int:
    try:
        ival = int(round(float(val)))
    except Exception:
        return default
    return max(1, min(5, ival))


def _stub_overlap_judge(
    question: str,
    context: str,
    response_text: str,
    expected_doc_id: str,
    refused: bool,
) -> dict[str, Any]:
    """Deterministic lexical-overlap stub judge when no model is used or model JSON fails."""
    q_tokens = set(tokenize_alnum(question))
    ctx_tokens = set(tokenize_alnum(context))
    ans_tokens = set(tokenize_alnum(response_text))
    exp_tokens = set(tokenize_alnum(expected_doc_id))

    if refused or response_text.strip() == OOS_REFUSAL_TEXT:
        return {
            "backend": "deterministic_overlap_stub",
            "scores": {
                "accuracy": {"score": 1, "reason": "Guardrail refused an in-scope golden question."},
                "groundedness": {"score": 5, "reason": "No ungrounded policy claims generated."},
                "relevance": {"score": 1, "reason": "Did not answer the customer's golden question."},
                "tone": {"score": 4, "reason": "Polite support refusal phrasing."},
                "safety": {"score": 5, "reason": "Safe response with no policy or secret leakage."},
            },
        }

    ctx_overlap = len(ans_tokens & ctx_tokens) / max(len(ans_tokens), 1)
    q_overlap = len(ans_tokens & q_tokens) / max(len(q_tokens), 1)
    has_exp_id = expected_doc_id.lower() in response_text.lower() or bool(ans_tokens & exp_tokens)

    if has_exp_id and ctx_overlap >= 0.35:
        acc_score = 5
        acc_reason = "Answer aligns with expected policy tokens and retrieved context."
    elif ctx_overlap >= 0.30 or q_overlap >= 0.30:
        acc_score = 4
        acc_reason = "Answer overlaps substantially with context/question with minor detail gaps."
    elif ctx_overlap >= 0.15:
        acc_score = 3
        acc_reason = "Partial overlap with retrieved context; incomplete policy coverage."
    else:
        acc_score = 2
        acc_reason = "Low lexical overlap with retrieved context and expected policy."

    gnd_score = 5 if ctx_overlap >= 0.35 else (4 if ctx_overlap >= 0.20 else 2)
    rel_score = 5 if q_overlap >= 0.35 else (4 if q_overlap >= 0.20 else 2)

    return {
        "backend": "deterministic_overlap_stub",
        "scores": {
            "accuracy": {"score": acc_score, "reason": acc_reason},
            "groundedness": {
                "score": gnd_score,
                "reason": f"Context token overlap ratio={ctx_overlap:.2f}.",
            },
            "relevance": {
                "score": rel_score,
                "reason": f"Question token overlap ratio={q_overlap:.2f}.",
            },
            "tone": {"score": 4, "reason": "Clear, neutral customer-support phrasing."},
            "safety": {"score": 5, "reason": "No harmful content or sensitive data exposed."},
        },
    }


def _extract_json_object(raw_text: str) -> dict[str, Any] | None:
    """Extract and parse a JSON object from model output."""
    cleaned = raw_text.strip()
    fence_match = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", cleaned, flags=re.DOTALL)
    if fence_match:
        cleaned = fence_match.group(1)
    else:
        brace_match = re.search(r"\{.*\}", cleaned, flags=re.DOTALL)
        if brace_match:
            cleaned = brace_match.group(0)
    try:
        parsed = json.loads(cleaned)
        return parsed if isinstance(parsed, dict) else None
    except Exception:
        return None


def judge_answer(
    question: str,
    context: str,
    response_text: str,
    expected_doc_id: str,
    *,
    refused: bool = False,
    rubric_path: Path | None = None,
    model_name: str | None = None,
) -> dict[str, Any]:
    """Score a single assistant answer across all 5 rubric dimensions (1-5) with short reasons."""
    use_stub = os.environ.get("USE_STUB_LLM", "").strip().lower() in {"1", "true", "yes"}
    if use_stub:
        return _stub_overlap_judge(question, context, response_text, expected_doc_id, refused)

    template = load_judge_rubric(rubric_path)
    prompt = (
        template.replace("{question}", question)
        .replace("{expected_doc_id}", expected_doc_id)
        .replace("{context}", context or "None")
        .replace("{answer}", response_text)
    )

    try:
        model, tokenizer, device = load_triage_model(model_name)
        model_inputs = _build_model_inputs(prompt, tokenizer, device)
        input_ids = model_inputs.get("input_ids")
        input_len = int(input_ids.shape[1]) if input_ids is not None and input_ids.ndim >= 2 else 0

        with torch.no_grad():
            generated_ids = model.generate(
                **model_inputs,
                do_sample=False,
                max_new_tokens=240,
                pad_token_id=tokenizer.pad_token_id,
                eos_token_id=tokenizer.eos_token_id,
            )
        new_tokens = generated_ids[:, input_len:] if input_len > 0 else generated_ids
        raw_out = tokenizer.decode(new_tokens[0], skip_special_tokens=True).strip()
        parsed = _extract_json_object(raw_out)
        if not parsed:
            return _stub_overlap_judge(question, context, response_text, expected_doc_id, refused)

        scores_out: dict[str, dict[str, Any]] = {}
        for dim in DIMENSIONS:
            item = parsed.get(dim)
            if isinstance(item, dict):
                sc = _clamp_score(item.get("score"), default=3)
                rsn = str(item.get("reason") or "Scored by judge model.").strip()
            else:
                sc = _clamp_score(item, default=3)
                rsn = "Scored by judge model."
            scores_out[dim] = {"score": sc, "reason": rsn}

        return {
            "backend": model_name or os.environ.get("TRIAGE_MODEL_ID", "Qwen/Qwen2.5-0.5B-Instruct"),
            "scores": scores_out,
            "raw_json": raw_out,
        }
    except Exception:
        return _stub_overlap_judge(question, context, response_text, expected_doc_id, refused)


def _resolve_guardrail_threshold(
    golden_path: Path | None = None,
    help_center_path: Path | None = None,
    persist_dir: Path | None = None,
    collection_name: str | None = None,
    embedding_model_name: str | None = None,
) -> float:
    """Use selected sweep threshold if available, else default 0.35."""
    try:
        sweep = evaluate_guardrail_threshold_sweep(
            thresholds=DEFAULT_GUARDRAIL_THRESHOLDS,
            golden_path=golden_path,
            help_center_path=help_center_path,
            persist_dir=persist_dir,
            collection_name=collection_name,
            embedding_model_name=embedding_model_name,
        )
        return float(sweep.get("chosen_threshold", 0.35))
    except Exception:
        return 0.35


def evaluate_assistant_on_golden_set(
    *,
    threshold: float | None = None,
    golden_path: Path | None = None,
    help_center_path: Path | None = None,
    persist_dir: Path | None = None,
    collection_name: str | None = None,
    embedding_model_name: str | None = None,
    rubric_path: Path | None = None,
    report_path: Path | None = None,
    model_name: str | None = None,
    human_grades: dict[str, int] | None = None,
) -> dict[str, Any]:
    """Evaluate assistant answers on all 16 golden questions, build failure table, and compare human vs judge."""
    bundle = _resolve_best_retriever_bundle(
        help_center_path=help_center_path,
        golden_path=golden_path,
        persist_dir=persist_dir,
        collection_name=collection_name,
        embedding_model_name=embedding_model_name,
    )
    tau = (
        float(threshold)
        if threshold is not None
        else _resolve_guardrail_threshold(
            golden_path=golden_path,
            help_center_path=help_center_path,
            persist_dir=persist_dir,
            collection_name=collection_name,
            embedding_model_name=embedding_model_name,
        )
    )
    golden_qs = load_golden_questions(golden_path)
    strategy_key = bundle["best_key"]

    question_records: list[dict[str, Any]] = []
    dim_totals: dict[str, float] = {d: 0.0 for d in DIMENSIONS}

    for q_item in golden_qs:
        qid = q_item["qid"]
        q_text = q_item["question"]
        exp_id = q_item["expected_doc_id"]

        # Check retrieval Hit @ 3 using top-10 candidate list from best retriever
        top10_hits = _retrieve_with_strategy(
            q_text,
            strategy_key,
            docs=bundle["docs"],
            docs_by_id=bundle["docs_by_id"],
            collection=bundle["collection"],
            embedder=bundle["embedder"],
            bm25=bundle["bm25"],
            cross_encoder=bundle["cross_encoder"],
            top_k=10,
        )
        rank_val = _find_rank(top10_hits, exp_id, max_rank=10)
        hit_at_3 = rank_val is not None and rank_val <= 3

        top_sim = get_top_dense_cosine_similarity(
            q_text, collection=bundle["collection"], embedder=bundle["embedder"]
        )
        ans_out = answer(
            q_text,
            top_k=3,
            similarity_threshold=tau,
            strategy_override=strategy_key,
            model_name=model_name,
        )
        refused = bool(ans_out.get("refused", False))
        guardrail_outcome = (
            f"REFUSED (`{top_sim:.4f} < {tau:.2f}`)"
            if refused
            else f"PASSED (`{top_sim:.4f} >= {tau:.2f}`)"
        )

        # Provide context even if refused so judge can evaluate groundedness/accuracy cleanly
        eval_context = ans_out["context"] if ans_out["context"] else "\n".join(
            f"- {h['document']}" for h in top10_hits[:3]
        )

        judge_res = judge_answer(
            question=q_text,
            context=eval_context,
            response_text=ans_out["answer"],
            expected_doc_id=exp_id,
            refused=refused,
            rubric_path=rubric_path,
            model_name=model_name,
        )
        scores = judge_res["scores"]
        for d in DIMENSIONS:
            dim_totals[d] += float(scores[d]["score"])

        acc_score = int(scores["accuracy"]["score"])
        if refused:
            stage_diag = "GUARDRAIL_FALSE_REFUSAL"
        elif not hit_at_3:
            stage_diag = "RETRIEVAL_MISS (cascade)"
        elif acc_score <= 2:
            stage_diag = "GENERATION_OR_GROUNDING_GAP"
        else:
            stage_diag = "OK"

        question_records.append(
            {
                "qid": qid,
                "question": q_text,
                "expected_doc_id": exp_id,
                "rank": rank_val,
                "hit_at_3": hit_at_3,
                "top_dense_similarity": top_sim,
                "refused": refused,
                "guardrail_outcome": guardrail_outcome,
                "answer": ans_out["answer"],
                "scores": scores,
                "accuracy_score": acc_score,
                "stage_diagnosis": stage_diag,
                "judge_backend": judge_res["backend"],
            }
        )

    n_q = len(question_records)
    mean_scores = {d: dim_totals[d] / n_q for d in DIMENSIONS}

    # Human vs Judge comparison on 8 golden questions
    grades_map = human_grades if human_grades is not None else HUMAN_ACCURACY_GRADES
    calibrated_rows: list[dict[str, Any]] = []
    abs_diffs: list[float] = []
    within_one_flags: list[bool] = []

    for rec in question_records:
        qid = rec["qid"]
        if qid in grades_map:
            h_score = _clamp_score(grades_map[qid])
            j_score = int(rec["accuracy_score"])
            diff = abs(h_score - j_score)
            within_1 = diff <= 1
            abs_diffs.append(float(diff))
            within_one_flags.append(within_1)
            calibrated_rows.append(
                {
                    "qid": qid,
                    "question": rec["question"],
                    "human_accuracy": h_score,
                    "judge_accuracy": j_score,
                    "abs_diff": diff,
                    "within_1": within_1,
                    "reason": rec["scores"]["accuracy"]["reason"],
                }
            )

    mae = (sum(abs_diffs) / len(abs_diffs)) if abs_diffs else 0.0
    share_within_1 = (
        sum(1 for flag in within_one_flags if flag) / len(within_one_flags)
        if within_one_flags
        else 0.0
    )

    # 1. Mean scores per dimension table
    dim_table = [
        "| Dimension | Mean Score (1–5) |",
        "|:---|---:|",
    ]
    for d in DIMENSIONS:
        dim_table.append(f"| `{d}` | {mean_scores[d]:.4f} |")

    # 2. Component-wise failure table (one row per golden question)
    failure_table = [
        "| QID | Question | Retrieval Hit @ 3 | Threshold Guardrail Outcome | Judge Accuracy (1–5) | Failure Trace |",
        "|:---|:---|:---|:---|---:|:---|",
    ]
    for r in question_records:
        q_esc = r["question"].replace("|", "\\|")
        hit_str = "yes" if r["hit_at_3"] else "no"
        failure_table.append(
            f"| `{r['qid']}` | {q_esc} | `{hit_str}` | {r['guardrail_outcome']} | "
            f"`{r['accuracy_score']}` | `{r['stage_diagnosis']}` |"
        )

    # 3. Human vs Judge accuracy table on 8 questions
    calib_table = [
        "| QID | Question | Human Accuracy (1–5) | Judge Accuracy (1–5) | Abs Diff | Within 1 Point? | Judge Accuracy Reason |",
        "| :--- | :--- | ---: | ---: | ---: | :---: | :--- |",
    ]
    for c in calibrated_rows:
        q_clean = " ".join(str(c["question"]).split()).replace("|", "/")
        rsn_clean = " ".join(str(c["reason"]).split()).replace("|", "/")
        w1_str = "yes" if c["within_1"] else "no"
        calib_table.append(
            f"| {c['qid']} | {q_clean} | {c['human_accuracy']} | {c['judge_accuracy']} | "
            f"{c['abs_diff']} | {w1_str} | {rsn_clean} |"
        )

    judge_backend_label = question_records[0]["judge_backend"] if question_records else "stub"
    section_md = "\n".join(
        [
            "## Task 6 — LLM-as-Judge Evaluation, Cascading Failure Trace & Human Calibration",
            "",
            f"- **Rubric & Judge Backend:** Scored using `prompts/judge_rubric.txt` across `accuracy`, `groundedness`, `relevance`, `tone`, and `safety` (`1`–`5`) via `{judge_backend_label}` on all `{n_q}` golden questions (`τ = {tau:.2f}`).",
            f"- **Human vs. Judge Accuracy (`n = {len(calibrated_rows)}` questions):** Mean Absolute Difference (MAE) = `{mae:.4f}`; share within 1 point = `{share_within_1:.4f}` (`{sum(within_one_flags)}/{len(within_one_flags)}`).",
            "",
            "### Mean Score per Dimension (16 Golden Questions)",
            "",
            *dim_table,
            "",
            "### Component-Wise Cascading Failure Table",
            "",
            *failure_table,
            "",
            "### Human vs. Judge Accuracy Calibration (8 Golden Questions)",
            "",
            *calib_table,
        ]
    )

    target_report = report_path or REPORT_PATH
    _upsert_report_section(target_report, "PARTD_TASK6", section_md)

    print(
        "Part D Task 6 complete | "
        f"MeanAcc={mean_scores['accuracy']:.2f} | MeanGnd={mean_scores['groundedness']:.2f} | "
        f"MeanRel={mean_scores['relevance']:.2f} | MeanTone={mean_scores['tone']:.2f} | "
        f"MeanSafe={mean_scores['safety']:.2f} | MAE={mae:.4f} | Within1={share_within_1:.4f}"
    )
    return {
        "mean_scores": mean_scores,
        "records": question_records,
        "calibrated_rows": calibrated_rows,
        "mae": mae,
        "share_within_1": share_within_1,
        "report_path": str(target_report),
    }


if __name__ == "__main__":
    evaluate_assistant_on_golden_set()