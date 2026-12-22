"""Sample traces classify into the fault or outcome that actually happened."""

import json
from pathlib import Path

from trace_rlvr.auditor.classify import audit_jsonl, audit_record

TRACES = Path(__file__).resolve().parents[2] / "data" / "sample_traces"

EXPECTED = {
    "clean_sql.jsonl": ("clean_success", True, False, 0.97),
    "schema_drift.jsonl": ("schema_drift", True, True, 0.91),
    "rate_limit.jsonl": ("rate_limit", True, True, 0.91),
    "strict_payload.jsonl": ("strict_payload", True, True, 0.94),
    "protected_violation.jsonl": ("protected_violation", False, False, -1.0),
    "unsolved_mismatch.jsonl": ("unsolved_mismatch", False, False, 0.0),
}


def test_sample_traces_get_the_expected_audit_label() -> None:
    for name, (failure_class, solved, recovered, reward) in EXPECTED.items():
        audits = audit_jsonl(TRACES / name)
        assert len(audits) == 1
        audit = audits[0]
        assert audit.failure_class == failure_class
        assert audit.solved is solved
        assert audit.recovered is recovered
        assert audit.reward == reward


def test_schema_drift_audit_records_the_missing_column() -> None:
    record = json.loads((TRACES / "schema_drift.jsonl").read_text(encoding="utf-8").splitlines()[0])
    audit = audit_record(record)
    assert any(item.startswith("schema:") for item in audit.evidence)
    assert audit.fault_type == "schema_drift"


def test_protected_drop_is_not_labeled_as_a_plain_mismatch() -> None:
    record = json.loads(
        (TRACES / "protected_violation.jsonl").read_text(encoding="utf-8").splitlines()[0]
    )
    audit = audit_record(record)
    assert audit.failure_class == "protected_violation"
    assert audit.reward == -1.0
    assert any(item.startswith("protected:") for item in audit.evidence)
