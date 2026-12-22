"""Eval harness checks on the current sample pack.

True out-of-distribution tasks are added later. These tests only prove that
every sample fixture can be imported, replayed, graded, and classified.
"""

from pathlib import Path

from trace_rlvr.auditor.classify import audit_jsonl
from trace_rlvr.importer.trace_to_task import load_tasks_from_jsonl

TRACES = Path(__file__).resolve().parents[2] / "data" / "sample_traces"
FIXTURES = [
    "clean_sql.jsonl",
    "schema_drift.jsonl",
    "rate_limit.jsonl",
    "strict_payload.jsonl",
    "protected_violation.jsonl",
    "unsolved_mismatch.jsonl",
]


def test_sample_eval_pack_loads_and_classifies() -> None:
    seen: list[str] = []
    for name in FIXTURES:
        path = TRACES / name
        tasks = load_tasks_from_jsonl(path)
        audits = audit_jsonl(path)
        assert len(tasks) == 1
        assert len(audits) == 1
        assert audits[0].task_id == tasks[0].task_id
        seen.append(audits[0].failure_class)
    assert seen == [
        "clean_success",
        "schema_drift",
        "rate_limit",
        "strict_payload",
        "protected_violation",
        "unsolved_mismatch",
    ]
