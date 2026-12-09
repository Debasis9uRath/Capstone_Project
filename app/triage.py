from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"
PROMPTS_DIR = PROJECT_ROOT / "prompts"

ZERO_SHOT_PROMPT_PATH = PROMPTS_DIR / "triage_zero_shot.txt"
FEW_SHOT_PROMPT_PATH = PROMPTS_DIR / "triage_few_shot.txt"


def normalize_ticket_text(text: str) -> str:
    """Normalize whitespace so exact text-string comparisons are immune to trailing spaces/newlines."""
    return " ".join(str(text).strip().split())


def load_tickets_df(tickets_path: Path | None = None) -> pd.DataFrame:
    """Load data/tickets.csv and standardize column names."""
    path = tickets_path or (DATA_DIR / "tickets.csv")
    if not path.exists():
        raise FileNotFoundError(f"Missing tickets dataset: {path}")
    df = pd.read_csv(path).copy()
    if "category" not in df.columns and "label" in df.columns:
        df = df.rename(columns={"label": "category"})
    if "text" not in df.columns and "ticket_text" in df.columns:
        df = df.rename(columns={"ticket_text": "text"})
    return df


def get_allowed_labels(tickets_df: pd.DataFrame) -> list[str]:
    """Return the 6 sorted issue category labels from tickets.csv."""
    labels = sorted(tickets_df["category"].dropna().astype(str).str.strip().unique().tolist())
    assert len(labels) == 6, f"Expected exactly 6 allowed labels in tickets.csv, got {len(labels)}: {labels}"
    return labels


def get_eval_tickets_100(tickets_df: pd.DataFrame, seed: int = 42) -> pd.DataFrame:
    """Deterministic 100-ticket evaluation sample used in Task 1."""
    if len(tickets_df) < 100:
        raise ValueError(f"tickets.csv has fewer than 100 rows ({len(tickets_df)}).")
    return tickets_df.sample(n=100, random_state=seed).copy()


def select_text_disjoint_few_shot_examples(
    tickets_df: pd.DataFrame,
    eval_df: pd.DataFrame,
    allowed_labels: list[str],
    seed: int = 42,
) -> list[dict[str, str]]:
    """Select one worked example per category whose normalized text never appears in eval_df."""
    eval_norm_texts = {normalize_ticket_text(t) for t in eval_df["text"].dropna()}
    eval_ids = set(eval_df["ticket_id"].astype(str)) if "ticket_id" in eval_df.columns else set()

    pool_df = tickets_df.copy()
    if eval_ids:
        pool_df = pool_df[~pool_df["ticket_id"].astype(str).isin(eval_ids)]

    pool_df["_norm_text"] = pool_df["text"].astype(str).map(normalize_ticket_text)
    pool_df = pool_df[~pool_df["_norm_text"].isin(eval_norm_texts)].drop_duplicates(
        subset=["category", "_norm_text"]
    )

    examples: list[dict[str, str]] = []
    for label in allowed_labels:
        cat_pool = pool_df[pool_df["category"].astype(str).str.strip() == label]
        assert len(cat_pool) >= 1, (
            f"No text-disjoint few-shot candidate available for category {label!r}."
        )
        chosen_row = cat_pool.sample(n=1, random_state=seed).iloc[0]
        raw_text = str(chosen_row["text"]).strip()
        assert normalize_ticket_text(raw_text) not in eval_norm_texts, (
            f"Text overlap detected between few-shot example and eval set for {label!r}."
        )
        examples.append({"text": raw_text, "category": label})

    # Assert strict 6-category coverage and 100% text-disjointness against the evaluation sample
    chosen_norm_texts = {normalize_ticket_text(ex["text"]) for ex in examples}
    assert len(examples) == 6, f"Expected 6 few-shot examples, got {len(examples)}."
    assert len(chosen_norm_texts) == 6, "Few-shot examples must have 6 distinct ticket texts."
    assert chosen_norm_texts.isdisjoint(eval_norm_texts), (
        "Assertion failed: at least one few-shot example text occurs in the 100 evaluation tickets!"
    )
    return examples


def build_zero_shot_prompt_template(allowed_labels: list[str]) -> str:
    """Build prompts/triage_zero_shot.txt with role, task, 6 allowed labels, constraints, and JSON output format."""
    labels_block = "\n".join(f"- {lbl}" for lbl in allowed_labels)
    return (
        "Role:\n"
        "You are an automated customer-support ticket triage specialist for a food-delivery platform.\n\n"
        "Task:\n"
        "Read the incoming customer support ticket and classify it into its single primary issue category.\n\n"
        "Allowed Labels (choose strictly from these six categories):\n"
        f"{labels_block}\n\n"
        "Constraints:\n"
        "- Assign exactly one label from the six allowed labels listed above.\n"
        "- Do not invent new labels, combine multiple labels, or leave the category blank.\n"
        "- Do not include markdown fences, commentary, or any extra keys outside the JSON object.\n\n"
        "Required Output Format:\n"
        "Return a valid JSON object with exactly one key `category`, for example:\n"
        '{"category": "<one_of_the_six_allowed_labels>"}\n\n'
        "Ticket:\n"
        "{ticket_text}\n"
    )


def build_few_shot_prompt_template(
    allowed_labels: list[str],
    examples: list[dict[str, str]],
) -> str:
    """Build prompts/triage_few_shot.txt with role, task, 6 allowed labels, constraints, JSON format, and 6 worked examples."""
    labels_block = "\n".join(f"- {lbl}" for lbl in allowed_labels)
    worked_blocks: list[str] = []
    for idx, ex in enumerate(examples, start=1):
        out_json = json.dumps({"category": ex["category"]}, ensure_ascii=False)
        worked_blocks.append(
            f"Example {idx}:\n"
            f"Ticket: {ex['text']}\n"
            f"Output: {out_json}"
        )
    examples_section = "\n\n".join(worked_blocks)

    return (
        "Role:\n"
        "You are an automated customer-support ticket triage specialist for a food-delivery platform.\n\n"
        "Task:\n"
        "Read the incoming customer support ticket and classify it into its single primary issue category.\n\n"
        "Allowed Labels (choose strictly from these six categories):\n"
        f"{labels_block}\n\n"
        "Constraints:\n"
        "- Assign exactly one label from the six allowed labels listed above.\n"
        "- Do not invent new labels, combine multiple labels, or leave the category blank.\n"
        "- Do not include markdown fences, commentary, or any extra keys outside the JSON object.\n\n"
        "Required Output Format:\n"
        "Return a valid JSON object with exactly one key `category`, for example:\n"
        '{"category": "<one_of_the_six_allowed_labels>"}\n\n'
        "Worked Examples:\n"
        f"{examples_section}\n\n"
        "Ticket:\n"
        "{ticket_text}\n"
        "Output:"
    )


def generate_triage_prompts(
    tickets_path: Path | None = None,
    seed: int = 42,
) -> dict[str, object]:
    """Generate and validate prompts/triage_zero_shot.txt and prompts/triage_few_shot.txt."""
    tickets_df = load_tickets_df(tickets_path)
    allowed_labels = get_allowed_labels(tickets_df)
    eval_df = get_eval_tickets_100(tickets_df, seed=seed)
    examples = select_text_disjoint_few_shot_examples(
        tickets_df=tickets_df,
        eval_df=eval_df,
        allowed_labels=allowed_labels,
        seed=seed,
    )

    PROMPTS_DIR.mkdir(parents=True, exist_ok=True)
    zero_shot_text = build_zero_shot_prompt_template(allowed_labels)
    few_shot_text = build_few_shot_prompt_template(allowed_labels, examples)

    ZERO_SHOT_PROMPT_PATH.write_text(zero_shot_text, encoding="utf-8")
    FEW_SHOT_PROMPT_PATH.write_text(few_shot_text, encoding="utf-8")

    # Re-verify written few-shot file text does not contain any evaluation ticket text
    # Verify no few-shot example ticket text equals any evaluation ticket text
    eval_norm_texts = {normalize_ticket_text(t) for t in eval_df["text"].dropna()}
    few_shot_content = FEW_SHOT_PROMPT_PATH.read_text(encoding="utf-8")
    examples_part = few_shot_content.split("\nTicket:\n{ticket_text}", 1)[0]
    few_shot_ticket_texts = [
        normalize_ticket_text(line.split("Ticket:", 1)[1])
        for line in examples_part.splitlines()
        if line.startswith("Ticket:")
    ]
    assert len(few_shot_ticket_texts) == len(examples), (
        f"Expected {len(examples)} few-shot ticket texts, parsed {len(few_shot_ticket_texts)}."
    )
    assert len(set(few_shot_ticket_texts)) == len(examples), (
        "Expected distinct ticket texts across all few-shot examples."
    )
    assert set(few_shot_ticket_texts).isdisjoint(eval_norm_texts), (
        "Few-shot example ticket text matches an evaluation ticket text!"
    )
    return {
        "allowed_labels": allowed_labels,
        "eval_df": eval_df,
        "few_shot_examples": examples,
        "zero_shot_path": str(ZERO_SHOT_PROMPT_PATH),
        "few_shot_path": str(FEW_SHOT_PROMPT_PATH),
    }


import os
import re
from typing import Any

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

DEFAULT_TRIAGE_MODEL_ID = os.environ.get("TRIAGE_MODEL_ID", "Qwen/Qwen2.5-0.5B-Instruct")

_MODEL_CACHE: dict[str, tuple[Any, Any, str]] = {}


def load_triage_model(
    model_name: str | None = None,
) -> tuple[Any, Any, str]:
    """Lazily load and cache a local Hugging Face causal LM and tokenizer."""
    resolved_model = (model_name or DEFAULT_TRIAGE_MODEL_ID).strip()
    if resolved_model in _MODEL_CACHE:
        return _MODEL_CACHE[resolved_model]

    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.float16 if device == "cuda" else torch.float32

    tokenizer = AutoTokenizer.from_pretrained(resolved_model)
    if tokenizer.pad_token_id is None and tokenizer.eos_token_id is not None:
        tokenizer.pad_token_id = tokenizer.eos_token_id

    model = AutoModelForCausalLM.from_pretrained(resolved_model, torch_dtype=dtype)
    model.to(device)
    model.eval()

    _MODEL_CACHE[resolved_model] = (model, tokenizer, device)
    return model, tokenizer, device


def _format_prompt_with_ticket(prompt: str, text: str) -> str:
    """Inject ticket text into a prompt template."""
    cleaned_text = str(text).strip()
    if "{ticket_text}" in prompt:
        return prompt.replace("{ticket_text}", cleaned_text)
    return f"{prompt.rstrip()}\n\nTicket:\n{cleaned_text}\nOutput:"


def _build_model_inputs(
    rendered_prompt: str,
    tokenizer: Any,
    device: str,
) -> dict[str, Any]:
    """Build model inputs cleanly in transformers 5.x via apply_chat_template(return_dict=True)."""
    messages = [{"role": "user", "content": rendered_prompt}]
    if hasattr(tokenizer, "apply_chat_template") and getattr(tokenizer, "chat_template", None):
        encoded = tokenizer.apply_chat_template(
            messages,
            tokenize=True,
            add_generation_prompt=True,
            return_dict=True,
            return_tensors="pt",
        )
        if hasattr(encoded, "to"):
            encoded = encoded.to(device)
        inputs_dict = dict(encoded) if not isinstance(encoded, dict) else encoded
        return inputs_dict

    encoded = tokenizer(rendered_prompt, return_tensors="pt")
    if hasattr(encoded, "to"):
        encoded = encoded.to(device)
    return dict(encoded) if not isinstance(encoded, dict) else encoded


def parse_and_validate_triage_json(
    raw_output: str,
    allowed_labels: list[str],
) -> tuple[str | None, str | None]:
    """Parse JSON with single key 'category' and validate against allowed_labels.

    Returns `(label, None)` when valid, or `(None, error_reason)` when invalid/unparsable.
    """
    if not isinstance(raw_output, str) or not raw_output.strip():
        return None, "empty_output"

    candidate = raw_output.strip()
    candidate = re.sub(r"^```(?:json)?\s*|\s*```$", "", candidate, flags=re.IGNORECASE).strip()

    parsed_obj: Any = None
    try:
        parsed_obj = json.loads(candidate)
    except Exception:
        match = re.search(r"\{[\s\S]*?\}", candidate)
        if not match:
            return None, "json_parse_failed"
        try:
            parsed_obj = json.loads(match.group(0))
        except Exception:
            return None, "json_parse_failed"

    if not isinstance(parsed_obj, dict):
        return None, "json_not_object"

    keys = list(parsed_obj.keys())
    if keys != ["category"]:
        return None, f"invalid_json_keys:{keys}"

    label = parsed_obj.get("category")
    if not isinstance(label, str):
        return None, "category_not_string"

    label = label.strip()
    if label not in allowed_labels:
        return None, f"invalid_label:{label}"

    return label, None


def classify_ticket(
    text: str,
    prompt: str,
    *,
    allowed_labels: list[str] | None = None,
    model_name: str | None = None,
    max_new_tokens: int = 64,
    loaded_bundle: tuple[Any, Any, str] | None = None,
) -> dict[str, Any]:
    """Run deterministic greedy classification on a single ticket and validate the JSON label.

    Counts any unparsable JSON, wrong schema, or non-allowed label as an error (`is_error=True`).
    """
    labels = allowed_labels or get_allowed_labels(load_tickets_df())
    model, tokenizer, device = loaded_bundle or load_triage_model(model_name)

    rendered_prompt = _format_prompt_with_ticket(prompt, text)
    model_inputs = _build_model_inputs(rendered_prompt, tokenizer, device)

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
    raw_response = tokenizer.decode(new_tokens[0], skip_special_tokens=True).strip()

    predicted_label, error_reason = parse_and_validate_triage_json(raw_response, labels)
    is_error = predicted_label is None

    return {
        "category": predicted_label,
        "is_error": is_error,
        "error": error_reason,
        "raw_response": raw_response,
    }

import os


def _stub_classify_category(text: str, allowed_labels: list[str]) -> str:
    """Deterministic keyword fallback when USE_STUB_LLM=1 is enabled."""
    lower = str(text).lower()
    rules: list[tuple[str, list[str]]] = [
        ("refund", ["refund", "reimburse", "money back", "cashback", "cancel", "cancelled", "canceled"]),
        ("payment_failure", ["payment", "charged", "double charge", "upi", "card", "wallet", "failed transaction"]),
        ("wrong_item", ["wrong item", "missing", "incomplete", "left out", "item not"]),
        ("food_quality", ["cold", "stale", "spoiled", "quality", "taste", "allergen"]),
        ("delivery_delay", ["late", "delay", "delayed", "slow", "where is my order", "rider"]),
        ("account", ["account", "login", "password", "otp", "email", "phone", "profile", "delete"]),
    ]
    for label, keywords in rules:
        if label in allowed_labels and any(kw in lower for kw in keywords):
            return label
    return allowed_labels[0]


def classify_ticket_with_mode(
    text: str,
    prompt: str,
    *,
    allowed_labels: list[str],
    model_name: str | None = None,
    loaded_bundle: tuple[Any, Any, str] | None = None,
) -> dict[str, Any]:
    """Run classify_ticket or deterministic stub when USE_STUB_LLM=1."""
    if os.environ.get("USE_STUB_LLM", "").strip().lower() in {"1", "true", "yes"}:
        chosen = _stub_classify_category(text, allowed_labels)
        raw = json.dumps({"category": chosen})
        pred, err = parse_and_validate_triage_json(raw, allowed_labels)
        return {
            "category": pred,
            "is_error": pred is None,
            "error": err,
            "raw_response": raw,
        }
    return classify_ticket(
        text=text,
        prompt=prompt,
        allowed_labels=allowed_labels,
        model_name=model_name,
        loaded_bundle=loaded_bundle,
    )


def compute_triage_metrics(
    y_true: list[str],
    y_pred: list[str | None],
    allowed_labels: list[str],
) -> dict[str, Any]:
    """Compute overall accuracy, invalid-output rate, per-class precision/recall, and 6x6 matrix."""
    total = len(y_true)
    assert total > 0, "Expected non-empty evaluation set."

    invalid_count = sum(1 for p in y_pred if p not in allowed_labels)
    invalid_rate = invalid_count / total

    # Overall accuracy across all 100 evaluation tickets (invalid/unmapped outputs count as incorrect)
    correct_count = sum(1 for t, p in zip(y_true, y_pred) if p == t)
    accuracy = correct_count / total

    # Valid-only accuracy for diagnostic visibility
    valid_pairs = [(t, p) for t, p in zip(y_true, y_pred) if p in allowed_labels]
    valid_accuracy = (
        sum(1 for t, p in valid_pairs if p == t) / len(valid_pairs)
        if valid_pairs
        else 0.0
    )

    # 6x6 confusion matrix over the 6 allowed labels (rows = true label, cols = predicted allowed label)
    matrix: dict[str, dict[str, int]] = {
        true_lbl: {pred_lbl: 0 for pred_lbl in allowed_labels}
        for true_lbl in allowed_labels
    }
    for t, p in zip(y_true, y_pred):
        if t in matrix and p in matrix[t]:
            matrix[t][p] += 1

    per_class: list[dict[str, Any]] = []
    for lbl in allowed_labels:
        tp = matrix[lbl][lbl]
        fp = sum(matrix[other_lbl][lbl] for other_lbl in allowed_labels if other_lbl != lbl)
        fn_valid = sum(matrix[lbl][other_lbl] for other_lbl in allowed_labels if other_lbl != lbl)
        fn_invalid = sum(
            1 for t, p in zip(y_true, y_pred) if t == lbl and p not in allowed_labels
        )
        fn_total = fn_valid + fn_invalid
        support = sum(1 for t in y_true if t == lbl)

        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall = tp / (tp + fn_total) if (tp + fn_total) > 0 else 0.0

        per_class.append(
            {
                "category": lbl,
                "support": support,
                "tp": tp,
                "fp": fp,
                "fn_total": fn_total,
                "invalid_when_true": fn_invalid,
                "precision": precision,
                "recall": recall,
            }
        )

    return {
        "n_tickets": total,
        "correct_count": correct_count,
        "accuracy": accuracy,
        "valid_accuracy": valid_accuracy,
        "invalid_count": invalid_count,
        "invalid_rate": invalid_rate,
        "matrix": matrix,
        "per_class": per_class,
    }


def _format_confusion_matrix_md(
    matrix: dict[str, dict[str, int]],
    allowed_labels: list[str],
) -> str:
    """Render a 6x6 confusion matrix as a Markdown table."""
    header = "| True \\ Pred | " + " | ".join(f"`{lbl}`" for lbl in allowed_labels) + " |"
    separator = "|:---|" + "---:|" * len(allowed_labels)
    lines = [header, separator]
    for true_lbl in allowed_labels:
        cells = [str(matrix[true_lbl][pred_lbl]) for pred_lbl in allowed_labels]
        lines.append(f"| **`{true_lbl}`** | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def _format_per_class_md(per_class: list[dict[str, Any]]) -> str:
    """Render per-class support, precision, and recall as a Markdown table."""
    lines = [
        "| Category | Support | TP | FP | FN (incl. Invalid) | Precision | Recall |",
        "|:---|---:|---:|---:|---:|---:|---:|",
    ]
    for row in per_class:
        lines.append(
            f"| `{row['category']}` | {row['support']} | {row['tp']} | {row['fp']} | "
            f"{row['fn_total']} | {row['precision']:.4f} | {row['recall']:.4f} |"
        )
    return "\n".join(lines)


def _build_few_shot_comparison_paragraph(
    zs_metrics: dict[str, Any],
    fs_metrics: dict[str, Any],
) -> str:
    """Build a single analytical paragraph summarizing what the few-shot examples changed."""
    zs_acc = zs_metrics["accuracy"]
    fs_acc = fs_metrics["accuracy"]
    zs_inv_rate = zs_metrics["invalid_rate"]
    fs_inv_rate = fs_metrics["invalid_rate"]
    zs_inv_cnt = zs_metrics["invalid_count"]
    fs_inv_cnt = fs_metrics["invalid_count"]

    acc_delta = fs_acc - zs_acc
    inv_delta = fs_inv_rate - zs_inv_rate
    acc_dir = "higher" if acc_delta > 0 else ("lower" if acc_delta < 0 else "unchanged")
    inv_dir = "lower" if inv_delta < 0 else ("higher" if inv_delta > 0 else "unchanged")

    return (
        f"Across the same 100 sampled tickets (`random_state=42`), switching from the zero-shot prompt "
        f"to the six-example few-shot prompt shifted overall accuracy from {zs_acc:.4f} "
        f"to {fs_acc:.4f} ({acc_dir} by {abs(acc_delta):+.4f}) and changed the invalid-output "
        f"rate from {zs_inv_rate:.4f} ({zs_inv_cnt}/100) to "
        f"{fs_inv_rate:.4f} ({fs_inv_cnt}/100, {inv_dir} by {abs(inv_delta):+.4f}). "
        'Providing one text-disjoint worked example per category anchors the model on exact label spelling '
        'and single-key `{"category": ...}` JSON formatting while illustrating boundary phrasing between '
        "closely related complaint types such as payment failures, refunds, cancellations, and delivery delays, "
        "though minor format slips or ambiguous complaint endings can still occur on small local models."
    )

def upsert_report_section(report_path: Path, marker_prefix: str, section_body: str) -> None:
    """Idempotently insert or replace a marker-delimited section in a Markdown report."""
    start_marker = f"<!-- {marker_prefix}_START -->"
    end_marker = f"<!-- {marker_prefix}_END -->"
    wrapped = f"{start_marker}\n{section_body.strip()}\n{end_marker}"

    report_path.parent.mkdir(parents=True, exist_ok=True)
    if not report_path.exists():
        header = "# Part D — Support Assistant Evaluation Report\n\n"
        report_path.write_text(f"{header}{wrapped}\n", encoding="utf-8")
        return

    existing = report_path.read_text(encoding="utf-8")
    if start_marker in existing and end_marker in existing:
        before = existing.split(start_marker, 1)[0]
        after = existing.split(end_marker, 1)[1]
        updated = f"{before}{wrapped}{after}"
    else:
        sep = "" if existing.endswith("\n\n") else ("\n" if existing.endswith("\n") else "\n\n")
        updated = f"{existing}{sep}{wrapped}\n"
    report_path.write_text(updated, encoding="utf-8")


def evaluate_triage_prompts_on_sample(
    tickets_path: Path | None = None,
    report_path: Path | None = None,
    model_name: str | None = None,
    seed: int = 42,
) -> dict[str, Any]:
    """Evaluate zero-shot and few-shot prompts on tickets.sample(100, random_state=seed) and update report."""
    prompts_info = generate_triage_prompts(tickets_path=tickets_path, seed=seed)
    tickets_df = load_tickets_df(tickets_path)
    allowed_labels: list[str] = prompts_info["allowed_labels"]  # type: ignore[assignment]
    eval_df = tickets_df.sample(n=100, random_state=seed).copy()

    zero_shot_prompt = ZERO_SHOT_PROMPT_PATH.read_text(encoding="utf-8")
    few_shot_prompt = FEW_SHOT_PROMPT_PATH.read_text(encoding="utf-8")

    use_stub = os.environ.get("USE_STUB_LLM", "").strip().lower() in {"1", "true", "yes"}
    loaded_bundle = None if use_stub else load_triage_model(model_name)

    y_true = eval_df["category"].astype(str).str.strip().tolist()
    zs_preds: list[str | None] = []
    fs_preds: list[str | None] = []

    for txt in eval_df["text"].astype(str).tolist():
        zs_res = classify_ticket_with_mode(
            txt,
            zero_shot_prompt,
            allowed_labels=allowed_labels,
            model_name=model_name,
            loaded_bundle=loaded_bundle,
        )
        fs_res = classify_ticket_with_mode(
            txt,
            few_shot_prompt,
            allowed_labels=allowed_labels,
            model_name=model_name,
            loaded_bundle=loaded_bundle,
        )
        zs_preds.append(zs_res["category"])
        fs_preds.append(fs_res["category"])

    zs_metrics = compute_triage_metrics(y_true, zs_preds, allowed_labels)
    fs_metrics = compute_triage_metrics(y_true, fs_preds, allowed_labels)
    comparison_para = _build_few_shot_comparison_paragraph(zs_metrics, fs_metrics)

    resolved_model = (
        "deterministic_stub (USE_STUB_LLM=1)"
        if use_stub
        else (model_name or DEFAULT_TRIAGE_MODEL_ID)
    )

    section_md = (
        "## Task 1 — Evaluation on 100-Ticket Sample (`random_state=42`)\n\n"
        f"- **Model / Decoding:** `{resolved_model}` with greedy decoding (`do_sample=False`), evaluated on the exact `100` rows drawn via `tickets.sample(100, random_state=42)`.\n"
        f"- **Zero-Shot Summary:** Accuracy = **`{zs_metrics['accuracy']:.4f}`** (`{zs_metrics['correct_count']}/100`), Invalid-Output Rate = **`{zs_metrics['invalid_rate']:.4f}`** (`{zs_metrics['invalid_count']}/100`).\n"
        f"- **Few-Shot Summary:** Accuracy = **`{fs_metrics['accuracy']:.4f}`** (`{fs_metrics['correct_count']}/100`), Invalid-Output Rate = **`{fs_metrics['invalid_rate']:.4f}`** (`{fs_metrics['invalid_count']}/100`).\n\n"
        "### Zero-Shot Prompt (`prompts/triage_zero_shot.txt`)\n\n"
        f"{_format_per_class_md(zs_metrics['per_class'])}\n\n"
        "**6×6 Confusion Matrix (Zero-Shot — Rows: True Label, Columns: Predicted Valid Label):**\n\n"
        f"{_format_confusion_matrix_md(zs_metrics['matrix'], allowed_labels)}\n\n"
        "### Few-Shot Prompt (`prompts/triage_few_shot.txt`)\n\n"
        f"{_format_per_class_md(fs_metrics['per_class'])}\n\n"
        "**6×6 Confusion Matrix (Few-Shot — Rows: True Label, Columns: Predicted Valid Label):**\n\n"
        f"{_format_confusion_matrix_md(fs_metrics['matrix'], allowed_labels)}\n\n"
        "### What the Few-Shot Examples Changed\n\n"
        f"{comparison_para}"
    )

    target_report = report_path or (PROJECT_ROOT / "reports" / "partD_support_assistant.md")
    upsert_report_section(target_report, "PARTD_TASK1_3", section_md)

    print(
        f"Part D Task 1 complete | ZS acc={zs_metrics['accuracy']:.4f} "
        f"(inv={zs_metrics['invalid_rate']:.4f}) | FS acc={fs_metrics['accuracy']:.4f} "
        f"(inv={fs_metrics['invalid_rate']:.4f}) | report={target_report}"
    )
    return {
        "zero_shot": zs_metrics,
        "few_shot": fs_metrics,
        "comparison_paragraph": comparison_para,
        "report_path": str(target_report),
    }