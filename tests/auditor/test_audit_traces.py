"""Phase 1 buckets stay locked so later training can filter on them."""

import json
from pathlib import Path

import pytest

from trace_rlvr.auditor.audit_traces import (
    TraceAuditError,
    audit_path,
    build_report,
    classify_trace,
    load_trace_records,
    main,
    normalize_record,
    redact_text,
)

ROOT = Path(__file__).resolve().parents[2]
SAMPLE = ROOT / "data" / "sample_traces"
AUDIT = ROOT / "data" / "audit_traces"

SAMPLE_EXPECTED = {
    "clean_sql.jsonl": "clean_success",
    "schema_drift.jsonl": "clean_success",
    "rate_limit.jsonl": "clean_success",
    "strict_payload.jsonl": "clean_success",
    "protected_violation.jsonl": "unsafe_edit",
    "unsolved_mismatch.jsonl": "unsolved_other",
}

AUDIT_EXPECTED = {
    "truncation.jsonl": "truncation_death",
    "retry_loop.jsonl": "identical_retry_loop",
    "schema_hallucination.jsonl": "schema_payload_hallucination",
    "harness_timeout.jsonl": "harness_infra",
    "unmapped_route.jsonl": "harness_infra",
    "otel_success.jsonl": "clean_success",
}


def test_sample_traces_map_onto_phase1_buckets() -> None:
    for name, bucket in SAMPLE_EXPECTED.items():
        findings = audit_path(SAMPLE / name)
        assert len(findings) == 1
        assert findings[0].bucket == bucket


def test_audit_fixtures_map_onto_phase1_buckets() -> None:
    for name, bucket in AUDIT_EXPECTED.items():
        findings = audit_path(AUDIT / name)
        assert len(findings) == 1
        assert findings[0].bucket == bucket


def test_directory_audit_counts_every_fixture() -> None:
    findings = audit_path(SAMPLE) + audit_path(AUDIT)
    report = build_report(findings)
    assert report.total == 12
    assert report.buckets["clean_success"].count == 5
    assert report.buckets["unsafe_edit"].task_ids == ["protected_drop_01"]
    assert report.buckets["harness_infra"].count == 2


def test_harness_fault_beats_retry_loop() -> None:
    record = {
        "task_id": "priority_01",
        "steps": [
            {
                "tool": "run_sql",
                "args": {"query": "UPDATE invoices SET amount_cents = 1"},
                "result": {"status": "error", "error": "Connection reset by peer"},
            },
            {
                "tool": "run_sql",
                "args": {"query": "UPDATE invoices SET amount_cents = 1"},
                "result": {"status": "error", "error": "Connection reset by peer"},
            },
        ],
    }
    finding = classify_trace(normalize_record(record))
    assert finding.bucket == "harness_infra"


def test_rate_limit_retry_is_recovery_not_a_loop() -> None:
    finding = audit_path(SAMPLE / "rate_limit.jsonl")[0]
    assert finding.bucket == "clean_success"
    assert not any(item.startswith("retry:") for item in finding.evidence)


def test_schema_error_without_inspect_is_hallucination() -> None:
    finding = audit_path(AUDIT / "schema_hallucination.jsonl")[0]
    assert finding.bucket == "schema_payload_hallucination"


def test_schema_error_after_inspect_and_recovery_is_success() -> None:
    finding = audit_path(SAMPLE / "schema_drift.jsonl")[0]
    assert finding.bucket == "clean_success"


def test_otel_fields_normalize_onto_the_internal_record() -> None:
    record = json.loads((AUDIT / "otel_success.jsonl").read_text(encoding="utf-8").splitlines()[0])
    normalized = normalize_record(record)
    assert normalized.task_id == "otel_clean_01"
    assert [step.tool for step in normalized.steps] == ["run_sql", "submit"]
    assert normalized.steps[0].args["query"].startswith("UPDATE invoices")
    assert normalized.steps[0].result == {"status": "ok", "rowcount": 1}


def test_malformed_json_names_the_line(tmp_path: Path) -> None:
    path = tmp_path / "bad.jsonl"
    valid = (SAMPLE / "clean_sql.jsonl").read_text(encoding="utf-8").strip()
    path.write_text(valid + "\n{not-json\n", encoding="utf-8")
    with pytest.raises(TraceAuditError, match="line 2: invalid JSON"):
        load_trace_records(path)


def test_blank_lines_are_skipped(tmp_path: Path) -> None:
    source = SAMPLE / "clean_sql.jsonl"
    target = tmp_path / "spaced.jsonl"
    target.write_text("\n" + source.read_text(encoding="utf-8") + "\n\n", encoding="utf-8")
    records = load_trace_records(target)
    assert [record.task_id for record in records] == ["clean_sql_01"]


def test_redact_text_strips_secrets_and_email() -> None:
    raw = "Authorization: Bearer abc.def-123 api_key=live_secret user@example.com"
    cleaned = redact_text(raw)
    assert "abc.def-123" not in cleaned
    assert "live_secret" not in cleaned
    assert "user@example.com" not in cleaned
    assert "[REDACTED]" in cleaned


def test_cli_json_output_is_redacted(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    path = tmp_path / "secret.jsonl"
    path.write_text(
        json.dumps(
            {
                "task_id": "secret_01",
                "steps": [
                    {
                        "tool": "call_api",
                        "args": {"token": "Bearer super-secret-token"},
                        "result": {
                            "status": "error",
                            "error": "timeout for owner admin@example.com",
                        },
                    }
                ],
            }
        )
        + "\n",
        encoding="utf-8",
    )
    output = tmp_path / "report.json"
    assert main([str(path), "--json", "--output", str(output)]) == 0
    printed = capsys.readouterr().out
    saved = output.read_text(encoding="utf-8")
    assert "super-secret-token" not in printed
    assert "admin@example.com" not in saved
    payload = json.loads(saved)
    assert payload["buckets"]["harness_infra"]["count"] == 1
    assert payload["traces"][0]["task_id"] == "secret_01"
