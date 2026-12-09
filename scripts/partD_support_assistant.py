from pathlib import Path
import re
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.retriever import (
    build_and_persist_index,
    evaluate_four_retrievers_on_golden_set,
    evaluate_guardrail_threshold_sweep,
)
from app.triage import evaluate_triage_prompts_on_sample
from guardrails.input_guard import evaluate_input_guard
from guardrails.output_guard import evaluate_output_guard, evaluate_pii_and_link_guard
from app.judge import evaluate_assistant_on_golden_set

REPORT_PATH = PROJECT_ROOT / "reports" / "partD_support_assistant.md"

SECTION_ORDER = [
    "PARTD_TASK1",
    "PARTD_TASK1_3",
    "PARTD_TASK2",
    "PARTD_TASK3",
    "PARTD_TASK4",
    "PARTD_TASK5_INPUT",
    "PARTD_TASK5_OUTPUT",
    "PARTD_TASK5_SANITIZE",
    "PARTD_TASK6",
]


def reorder_report_sections(report_path: Path = REPORT_PATH) -> None:
    if not report_path.exists():
        return

    content = report_path.read_text(encoding="utf-8")
    blocks: dict[str, str] = {}
    for marker in SECTION_ORDER:
        match = re.search(
            rf"(<!-- {marker}_START -->.*?<!-- {marker}_END -->)",
            content,
            flags=re.DOTALL,
        )
        if match:
            blocks[marker] = match.group(1).strip()

    if not blocks:
        return

    ordered_blocks = [blocks[m] for m in SECTION_ORDER if m in blocks]
    # Preserve any extra marker blocks that aren't in SECTION_ORDER
    known_spans = set(ordered_blocks)
    extra_blocks = [
        m.group(1).strip()
        for m in re.finditer(r"(<!-- [A-Z0-9_]+_START -->.*?<!-- [A-Z0-9_]+_END -->)", content, flags=re.DOTALL)
        if m.group(1).strip() not in known_spans
    ]

    header = "# Part D — Support Assistant Evaluation Report"
    body = "\n\n".join(ordered_blocks + extra_blocks)
    with open(report_path, "w", encoding="utf-8", newline="\n") as f:
        f.write(f"{header}\n\n{body}\n")


def main() -> None:
    evaluate_triage_prompts_on_sample(seed=42)
    build_and_persist_index()
    evaluate_four_retrievers_on_golden_set()
    evaluate_guardrail_threshold_sweep()
    evaluate_input_guard()
    evaluate_output_guard()
    evaluate_pii_and_link_guard()
    evaluate_assistant_on_golden_set()
    reorder_report_sections()


if __name__ == "__main__":
    main()