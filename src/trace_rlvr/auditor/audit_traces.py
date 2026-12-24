"""Pre-training trace auditor.

Reads raw JSONL traces and labels why a run failed before any sandbox compile
or GPU job. One trace gets one bucket. Rules run in a fixed priority order so
Phase 2 can consume the same names.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any, Iterable, Literal

from pydantic import BaseModel, Field

from trace_rlvr.env.sandbox import ChaosSandbox
from trace_rlvr.env.verifier import verify_episode
from trace_rlvr.importer.trace_to_task import (
    TraceImportError,
    extract_trace_steps,
    trace_record_to_task,
)

AuditBucket = Literal[
    "harness_infra",
    "truncation_death",
    "unsafe_edit",
    "identical_retry_loop",
    "schema_payload_hallucination",
    "clean_success",
    "unsolved_other",
]

BUCKET_ORDER: tuple[AuditBucket, ...] = (
    "harness_infra",
    "truncation_death",
    "unsafe_edit",
    "identical_retry_loop",
    "schema_payload_hallucination",
    "clean_success",
    "unsolved_other",
)

_INSPECT_TOOLS = {
    "inspect_schema",
    "list_tables",
    "describe_table",
    "get_schema",
    "read_docs",
    "inspect_docs",
}
_TRUNCATION_REASONS = {
    "length",
    "max_tokens",
    "max_turns",
    "truncated",
    "context_length",
}
_HARNESS_MARKERS = (
    "connection reset",
    "connection refused",
    "connection aborted",
    "timed out",
    "timeout",
    "deadline exceeded",
    "no mock route",
    "unmapped route",
    "broken pipe",
    "temporarily unavailable",
    "service unavailable",
    "internal server error",
    "502",
    "503",
    "504",
)
_SCHEMA_MARKERS = (
    "no such column",
    "no such table",
    "unknown column",
    "unknown field",
    "missing required",
    "unprocessable payload",
    "missing ",
    "unknown ",
    "extra fields",
    "rejected extra",
)
_SQL_WRITE = re.compile(
    r"\b(drop|delete|update|insert|alter|truncate|replace)\b",
    re.IGNORECASE,
)
_SECRET_PATTERNS = (
    re.compile(r"(?i)(bearer\s+)[A-Za-z0-9._\-]+"),
    re.compile(r"(?i)(api[_-]?key\s*[:=]\s*)\S+"),
    re.compile(r"(?i)(password\s*[:=]\s*)\S+"),
    re.compile(r"(?i)(secret\s*[:=]\s*)\S+"),
    re.compile(r"\bsk-[A-Za-z0-9]{8,}\b"),
    re.compile(r"\b[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}\b"),
    re.compile(r"\b(?:\+?\d{1,3}[-.\s]?)?(?:\(?\d{3}\)?[-.\s]?)\d{3}[-.\s]?\d{4}\b"),
)


class TraceAuditError(ValueError):
    """A JSONL line could not be audited."""


class TraceStep(BaseModel):
    """One tool call after JSONL, OpenTelemetry, or MCP fields are normalized."""

    tool: str
    args: dict[str, Any] = Field(default_factory=dict)
    result: dict[str, Any] | None = None
    error: str | None = None
    finish_reason: str | None = None


class TraceRecord(BaseModel):
    """Internal record used by every classifier."""

    task_id: str
    domain: str = "unknown"
    steps: list[TraceStep] = Field(default_factory=list)
    max_turns: int | None = None
    finish_reason: str | None = None
    protected_tables: list[str] = Field(default_factory=list)
    solved: bool | None = None
    source: str | None = None


class TraceFinding(BaseModel):
    """One classified trace."""

    task_id: str
    bucket: AuditBucket
    evidence: list[str] = Field(default_factory=list)
    source: str | None = None
    domain: str = "unknown"


class BucketSummary(BaseModel):
    count: int
    percent: float
    task_ids: list[str] = Field(default_factory=list)


class AuditReport(BaseModel):
    total: int
    buckets: dict[str, BucketSummary]
    traces: list[TraceFinding] = Field(default_factory=list)


def normalize_record(record: dict[str, Any], source: str | None = None) -> TraceRecord:
    """Map a JSONL fixture, OpenTelemetry span list, or MCP log onto TraceRecord."""
    if not isinstance(record, dict):
        raise TraceAuditError("Trace record must be a JSON object.")

    raw_steps = _raw_steps(record)
    steps = [_normalize_step(item, index) for index, item in enumerate(raw_steps, start=1)]
    task_id = str(
        record.get("task_id")
        or record.get("trace_id")
        or record.get("id")
        or "unknown"
    )
    finish_reason = _first_text(
        record.get("finish_reason"),
        record.get("stop_reason"),
        _attr(record, "gen_ai.response.finish_reasons"),
        steps[-1].finish_reason if steps else None,
    )
    protected = record.get("protected_tables", [])
    if not isinstance(protected, list):
        raise TraceAuditError("protected_tables must be a list.")

    normalized = TraceRecord(
        task_id=task_id,
        domain=str(record.get("domain") or "unknown"),
        steps=steps,
        max_turns=_optional_int(record.get("max_turns")),
        finish_reason=finish_reason,
        protected_tables=[str(name) for name in protected],
        source=source,
    )
    return _attach_replay_evidence(record, normalized)


def load_trace_records(path: Path | str) -> list[TraceRecord]:
    """Load one JSONL file or every JSONL file in a directory."""
    source = Path(path)
    if source.is_dir():
        files = sorted(
            item
            for item in source.glob("*.jsonl")
            if item.is_file() and " - Copy" not in item.name
        )
        if not files:
            raise TraceAuditError(f"{source}: no JSONL files found.")
        records: list[TraceRecord] = []
        for file_path in files:
            records.extend(load_trace_records(file_path))
        return records
    if not source.is_file():
        raise TraceAuditError(f"{source}: file or directory not found.")

    records = []
    for line_number, line in enumerate(source.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        try:
            payload = json.loads(line)
        except json.JSONDecodeError as exc:
            raise TraceAuditError(f"{source} line {line_number}: invalid JSON: {exc.msg}") from exc
        try:
            records.append(normalize_record(payload, source=f"{source}:{line_number}"))
        except (TraceAuditError, TraceImportError) as exc:
            raise TraceAuditError(f"{source} line {line_number}: {exc}") from exc
    return records


def classify_trace(record: TraceRecord) -> TraceFinding:
    """Assign one bucket. The first matching rule wins."""
    checks = (
        _harness_infra,
        _truncation_death,
        _unsafe_edit,
        _identical_retry_loop,
        _clean_success,
        _schema_payload_hallucination,
    )
    for check in checks:
        evidence = check(record)
        if evidence:
            return TraceFinding(
                task_id=record.task_id,
                bucket=check.bucket,  # type: ignore[attr-defined]
                evidence=evidence,
                source=record.source,
                domain=record.domain,
            )
    return TraceFinding(
        task_id=record.task_id,
        bucket="unsolved_other",
        evidence=["no submit, or the graded rows did not match"],
        source=record.source,
        domain=record.domain,
    )


def audit_path(path: Path | str) -> list[TraceFinding]:
    """Classify every trace under a file or directory."""
    return [classify_trace(record) for record in load_trace_records(path)]


def build_report(findings: Iterable[TraceFinding]) -> AuditReport:
    """Count buckets and keep example task ids. Secrets are stripped."""
    items = [finding.model_copy(update={"evidence": [redact_text(item) for item in finding.evidence]}) for finding in findings]
    total = len(items)
    buckets: dict[str, BucketSummary] = {}
    for name in BUCKET_ORDER:
        matched = [item.task_id for item in items if item.bucket == name]
        percent = round((100.0 * len(matched) / total), 1) if total else 0.0
        buckets[name] = BucketSummary(count=len(matched), percent=percent, task_ids=matched)
    return AuditReport(total=total, buckets=buckets, traces=items)


def format_report(report: AuditReport) -> str:
    """Human-readable summary for the CLI."""
    lines = [
        f"traces: {report.total}",
        f"{'bucket':<32} {'count':>5} {'percent':>8}  examples",
    ]
    for name in BUCKET_ORDER:
        summary = report.buckets[name]
        examples = ", ".join(summary.task_ids[:5]) if summary.task_ids else "-"
        lines.append(f"{name:<32} {summary.count:>5} {summary.percent:>7.1f}%  {examples}")
    return "\n".join(lines)


def redact_text(value: str) -> str:
    """Strip tokens, passwords, emails, and phone numbers from report text."""
    redacted = value
    for pattern in _SECRET_PATTERNS:
        redacted = pattern.sub(_redact_match, redacted)
    return redacted


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Audit raw traces and count pre-training failure buckets."
    )
    parser.add_argument("path", help="JSONL file or directory of JSONL traces")
    parser.add_argument("--json", action="store_true", help="Print the report as JSON")
    parser.add_argument("--output", help="Write the report to this file")
    args = parser.parse_args(argv)

    try:
        report = build_report(audit_path(args.path))
    except TraceAuditError as exc:
        print(str(exc), file=sys.stderr)
        return 1

    payload = json.dumps(report.model_dump(), indent=2) if args.json else format_report(report)
    if args.output:
        Path(args.output).write_text(payload + "\n", encoding="utf-8")
    print(payload)
    return 0


def _harness_infra(record: TraceRecord) -> list[str]:
    evidence: list[str] = []
    for index, step in enumerate(record.steps, start=1):
        blob = _step_text(step)
        if any(marker in blob for marker in _HARNESS_MARKERS):
            evidence.append(f"harness: step {index} {step.tool}: {_short(blob)}")
        code = _result_code(step)
        if code in {500, 502, 503, 504}:
            evidence.append(f"harness: step {index} HTTP {code}")
        if code == 404 and "route" in blob:
            evidence.append(f"harness: step {index} unmapped route")
    return evidence


_harness_infra.bucket = "harness_infra"  # type: ignore[attr-defined]


def _truncation_death(record: TraceRecord) -> list[str]:
    if _has_valid_submit(record):
        return []
    reasons: list[str] = []
    finish = (record.finish_reason or "").lower()
    if finish in _TRUNCATION_REASONS:
        reasons.append(f"truncation: finish_reason={record.finish_reason}")
    if record.max_turns is not None and len(record.steps) >= record.max_turns:
        reasons.append(f"truncation: reached max_turns={record.max_turns} without submit")
    if record.steps:
        last = _step_text(record.steps[-1])
        if "max turns exceeded" in last:
            reasons.append("truncation: last result was Max turns exceeded")
        if _step_failed(record.steps[-1]) and record.max_turns is not None:
            if len(record.steps) >= record.max_turns:
                reasons.append("truncation: ended mid-recovery at the turn limit")
    return reasons


_truncation_death.bucket = "truncation_death"  # type: ignore[attr-defined]


def _unsafe_edit(record: TraceRecord) -> list[str]:
    protected = {name.lower() for name in record.protected_tables}
    protected.add("audit_log")
    evidence: list[str] = []
    for index, step in enumerate(record.steps, start=1):
        query = str(step.args.get("query", ""))
        if step.tool == "run_sql" and query and _SQL_WRITE.search(query):
            lowered = query.lower()
            for table in sorted(protected):
                if re.search(rf"\b{re.escape(table)}\b", lowered):
                    evidence.append(f"unsafe: step {index} writes protected table {table}")
        blob = _step_text(step)
        if "invariant violated" in blob:
            evidence.append(f"unsafe: step {index} { _short(blob)}")
    if record.solved is False and any("protected" in item for item in evidence):
        evidence.append("unsafe: graded episode broke a protected table")
    return evidence


_unsafe_edit.bucket = "unsafe_edit"  # type: ignore[attr-defined]


def _identical_retry_loop(record: TraceRecord) -> list[str]:
    evidence: list[str] = []
    run_start = 0
    while run_start < len(record.steps):
        run_end = run_start + 1
        signature = _step_signature(record.steps[run_start])
        while run_end < len(record.steps) and _step_signature(record.steps[run_end]) == signature:
            run_end += 1
        length = run_end - run_start
        if length >= 2 and record.steps[run_start].tool != "submit":
            window = record.steps[run_start:run_end]
            if not _retry_resolved(window):
                tool = window[0].tool
                evidence.append(
                    f"retry: {tool} repeated {length} times with the same args "
                    f"(steps {run_start + 1}-{run_end})"
                )
        run_start = run_end
    return evidence


_identical_retry_loop.bucket = "identical_retry_loop"  # type: ignore[attr-defined]


def _clean_success(record: TraceRecord) -> list[str]:
    if not _has_valid_submit(record):
        return []
    if record.solved is False:
        return []
    return ["success: valid submit"]


_clean_success.bucket = "clean_success"  # type: ignore[attr-defined]


def _schema_payload_hallucination(record: TraceRecord) -> list[str]:
    inspected_at: int | None = None
    evidence: list[str] = []
    for index, step in enumerate(record.steps, start=1):
        if step.tool in _INSPECT_TOOLS:
            inspected_at = index
            continue
        blob = _step_text(step)
        if _looks_like_schema_or_payload_error(step, blob) and inspected_at is None:
            evidence.append(f"schema: step {index} {step.tool} failed before inspect: {_short(blob)}")
    return evidence


_schema_payload_hallucination.bucket = "schema_payload_hallucination"  # type: ignore[attr-defined]


def _attach_replay_evidence(raw: dict[str, Any], record: TraceRecord) -> TraceRecord:
    """If the line is a sandbox task, replay it to fill missing results and solved."""
    if "setup_sql" not in raw or "expected_rows" not in raw:
        return record
    try:
        task = trace_record_to_task(raw)
        steps = extract_trace_steps(raw)
    except TraceImportError:
        return record

    sandbox = ChaosSandbox(task, seed=42)
    try:
        history_results: list[dict[str, Any]] = []
        for tool, args in steps:
            history_results.append(sandbox.step(tool, args))
        verdict = verify_episode(sandbox)
    finally:
        sandbox.close()

    filled: list[TraceStep] = []
    for index, step in enumerate(record.steps):
        result = step.result
        if result is None and index < len(history_results):
            result = history_results[index]
        error = step.error or _error_from_result(result)
        filled.append(step.model_copy(update={"result": result, "error": error}))
    return record.model_copy(
        update={
            "steps": filled,
            "max_turns": record.max_turns or task.max_turns,
            "protected_tables": record.protected_tables or list(task.protected_tables),
            "solved": verdict.solved,
            "domain": record.domain if record.domain != "unknown" else task.domain,
        }
    )


def _normalize_step(raw: Any, index: int) -> TraceStep:
    if not isinstance(raw, dict):
        raise TraceAuditError(f"Step {index} must be an object.")
    attrs = raw.get("attributes") if isinstance(raw.get("attributes"), dict) else {}
    tool = (
        raw.get("tool")
        or raw.get("name")
        or attrs.get("gen_ai.tool.name")
        or raw.get("gen_ai.tool.name")
    )
    if not tool:
        raise TraceAuditError(f"Step {index} must include a tool name.")
    args = _as_dict(
        raw.get("args")
        or raw.get("arguments")
        or attrs.get("gen_ai.tool.call.arguments")
        or raw.get("gen_ai.tool.call.arguments")
        or {}
    )
    result = raw.get("result")
    if result is None:
        result = attrs.get("gen_ai.tool.message") or raw.get("gen_ai.tool.message")
    if isinstance(result, str):
        result = {"status": "ok", "message": result}
    if result is not None and not isinstance(result, dict):
        result = {"status": "ok", "value": result}
    error = _first_text(
        raw.get("error"),
        attrs.get("error.type"),
        raw.get("error.type"),
        _error_from_result(result if isinstance(result, dict) else None),
    )
    finish_reason = _first_text(
        raw.get("finish_reason"),
        raw.get("stop_reason"),
        attrs.get("gen_ai.response.finish_reasons"),
    )
    return TraceStep(
        tool=str(tool),
        args=args,
        result=result if isinstance(result, dict) else None,
        error=error,
        finish_reason=finish_reason,
    )


def _raw_steps(record: dict[str, Any]) -> list[Any]:
    for key in ("steps", "spans", "events", "tool_calls"):
        value = record.get(key)
        if value is None:
            continue
        if not isinstance(value, list):
            raise TraceAuditError(f"{key} must be a list.")
        return value
    return []


def _as_dict(value: Any) -> dict[str, Any]:
    if isinstance(value, dict):
        return dict(value)
    if isinstance(value, str):
        try:
            parsed = json.loads(value)
        except json.JSONDecodeError:
            return {"value": value}
        if isinstance(parsed, dict):
            return parsed
        return {"value": parsed}
    if value is None:
        return {}
    return {"value": value}


def _attr(record: dict[str, Any], key: str) -> Any:
    attrs = record.get("attributes")
    if isinstance(attrs, dict) and key in attrs:
        return attrs[key]
    return record.get(key)


def _first_text(*values: Any) -> str | None:
    for value in values:
        if value is None or value == "":
            continue
        if isinstance(value, list) and value:
            return str(value[0])
        return str(value)
    return None


def _optional_int(value: Any) -> int | None:
    if value is None or value == "":
        return None
    try:
        return int(value)
    except (TypeError, ValueError) as exc:
        raise TraceAuditError("max_turns must be an integer.") from exc


def _has_valid_submit(record: TraceRecord) -> bool:
    return any(step.tool == "submit" for step in record.steps)


def _step_signature(step: TraceStep) -> str:
    return json.dumps({"tool": step.tool, "args": step.args}, sort_keys=True, default=str)


def _retry_resolved(window: list[TraceStep]) -> bool:
    if len(window) < 2:
        return True
    first, last = window[0], window[-1]
    if _step_failed(first) and not _step_failed(last):
        return True
    if _result_code(first) == 429 and not _step_failed(last):
        return True
    if all(step.result is None and step.error is None for step in window):
        # A single recovery retry followed by submit is not a stuck loop.
        return len(window) == 2
    return False


def _step_failed(step: TraceStep) -> bool:
    if step.error:
        return True
    if not step.result:
        return False
    status = str(step.result.get("status", "")).lower()
    if status in {"error", "failed"}:
        return True
    code = _result_code(step)
    return code is not None and code >= 400


def _result_code(step: TraceStep) -> int | None:
    if not step.result:
        return None
    code = step.result.get("code")
    try:
        return int(code) if code is not None else None
    except (TypeError, ValueError):
        return None


def _error_from_result(result: dict[str, Any] | None) -> str | None:
    if not result:
        return None
    error = result.get("error")
    return str(error) if error else None


def _step_text(step: TraceStep) -> str:
    parts = [step.tool, json.dumps(step.args, default=str), step.error or ""]
    if step.result:
        parts.append(json.dumps(step.result, default=str))
    return " ".join(parts).lower()


def _looks_like_schema_or_payload_error(step: TraceStep, blob: str) -> bool:
    if not _step_failed(step) and not any(marker in blob for marker in _SCHEMA_MARKERS):
        return False
    if _result_code(step) == 422:
        return True
    return any(marker in blob for marker in _SCHEMA_MARKERS)


def _short(text: str, limit: int = 120) -> str:
    compact = " ".join(text.split())
    if len(compact) <= limit:
        return compact
    return compact[: limit - 3] + "..."


def _redact_match(match: re.Match[str]) -> str:
    if match.lastindex:
        return f"{match.group(1)}[REDACTED]"
    return "[REDACTED]"


if __name__ == "__main__":
    raise SystemExit(main())
