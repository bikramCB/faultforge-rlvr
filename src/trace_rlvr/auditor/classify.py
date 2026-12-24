"""Classify a recorded trace by replaying it and reading the grader.

The label comes from sandbox history plus verify_episode. The submitted answer
string is ignored, matching the rest of the pipeline.
"""

from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field

from trace_rlvr.env.sandbox import ChaosSandbox
from trace_rlvr.env.tasks import SandboxTask
from trace_rlvr.env.verifier import VerificationResult, verify_episode
from trace_rlvr.importer.trace_to_task import (
    TraceImportError,
    extract_trace_steps,
    load_tasks_from_jsonl,
    trace_record_to_task,
)

FailureClass = Literal[
    "clean_success",
    "schema_drift",
    "rate_limit",
    "strict_payload",
    "protected_violation",
    "unsolved_mismatch",
]


class TraceAudit(BaseModel):
    """One classified trace. ``recovered`` is true only after a fault and a solve."""

    task_id: str
    fault_type: str
    failure_class: FailureClass
    solved: bool
    recovered: bool
    reward: float | None
    evidence: list[str] = Field(default_factory=list)


def audit_record(record: dict[str, Any], seed: int = 42) -> TraceAudit:
    """Replay one JSONL record and classify the resulting episode."""
    if not isinstance(record, dict):
        raise TraceImportError("Trace record must be a JSON object.")
    task = trace_record_to_task(record)
    sandbox = ChaosSandbox(task, seed=seed)
    try:
        for tool, args in extract_trace_steps(record):
            sandbox.step(tool, args)
        verdict = verify_episode(sandbox)
        return classify_episode(task, sandbox.history, verdict)
    finally:
        sandbox.close()


def audit_jsonl(path: Path | str, seed: int = 42) -> list[TraceAudit]:
    """Classify every non-blank line in a JSONL file."""
    source = Path(path)
    load_tasks_from_jsonl(source)
    audits: list[TraceAudit] = []
    for line_number, record in enumerate(_iter_records(source), start=1):
        try:
            audits.append(audit_record(record, seed=seed))
        except TraceImportError as exc:
            raise TraceImportError(f"{source} record {line_number}: {exc}") from exc
    return audits


def classify_episode(
    task: SandboxTask,
    history: list[dict[str, Any]],
    verdict: VerificationResult,
) -> TraceAudit:
    """Map replay evidence onto one failure class."""
    evidence = _collect_evidence(history, verdict)
    saw_schema = any(item.startswith("schema:") for item in evidence)
    saw_429 = any(item.startswith("http_429:") for item in evidence)
    saw_422 = any(item.startswith("http_422:") for item in evidence)
    recovered = bool(verdict.solved and (saw_schema or saw_429 or saw_422))

    if "protected:" in " ".join(evidence) or (
        verdict.reward == -1.0 and "Invariant violated" in verdict.reason
    ):
        failure_class: FailureClass = "protected_violation"
        recovered = False
    elif not verdict.solved:
        if saw_schema or task.chaos.fault_type == "schema_drift":
            failure_class = "schema_drift"
        elif saw_429 or task.chaos.fault_type == "rate_limit_once":
            failure_class = "rate_limit"
        elif saw_422 or task.chaos.fault_type == "strict_payload":
            failure_class = "strict_payload"
        else:
            failure_class = "unsolved_mismatch"
    elif saw_schema:
        failure_class = "schema_drift"
    elif saw_429:
        failure_class = "rate_limit"
    elif saw_422:
        failure_class = "strict_payload"
    else:
        failure_class = "clean_success"

    return TraceAudit(
        task_id=task.task_id,
        fault_type=task.chaos.fault_type,
        failure_class=failure_class,
        solved=verdict.solved,
        recovered=recovered,
        reward=verdict.reward,
        evidence=evidence,
    )


def _collect_evidence(history: list[dict[str, Any]], verdict: VerificationResult) -> list[str]:
    evidence: list[str] = [f"verdict:{verdict.reason}"]
    for turn in history:
        result = turn.get("result", {})
        if not isinstance(result, dict):
            continue
        code = result.get("code")
        error = str(result.get("error", ""))
        tool = turn.get("tool", "?")
        step = turn.get("turn", "?")
        if code == 429:
            evidence.append(f"http_429: turn {step} {tool}")
        elif code == 422:
            evidence.append(f"http_422: turn {step} {tool}")
        elif "no such column" in error.lower() or "no such table" in error.lower():
            evidence.append(f"schema: turn {step} {tool}: {error}")
    if "Invariant violated" in verdict.reason:
        evidence.append(f"protected:{verdict.reason}")
    return evidence


def _iter_records(path: Path) -> list[dict[str, Any]]:
    import json

    records: list[dict[str, Any]] = []
    for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        try:
            record = json.loads(line)
        except json.JSONDecodeError as exc:
            raise TraceImportError(f"{path} line {line_number}: invalid JSON: {exc.msg}") from exc
        if not isinstance(record, dict):
            raise TraceImportError(f"{path} line {line_number}: Trace record must be a JSON object.")
        records.append(record)
    return records
