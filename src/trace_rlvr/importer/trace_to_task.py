"""Turn JSONL trace fixtures into playable SandboxTask objects.

Each line carries the grading contract explicitly: setup SQL, the fault, the
verification query, and the expected rows. Recorded steps stay on the line for
replay. They are not copied into the task, so a failed trajectory cannot become
the answer key.
"""

import json
from pathlib import Path
from typing import Any

from pydantic import ValidationError

from trace_rlvr.env.tasks import ApiRoute, ChaosConfig, SandboxTask


class TraceImportError(ValueError):
    """A JSONL line could not be turned into a SandboxTask."""


def trace_record_to_task(record: dict[str, Any]) -> SandboxTask:
    """Build one validated task. JSON rows become tuples before grading compares them."""
    if not isinstance(record, dict):
        raise TraceImportError("Trace record must be a JSON object.")

    try:
        raw_rows = record["expected_rows"]
        expected_rows = [tuple(row) for row in raw_rows]
    except KeyError as exc:
        raise TraceImportError(f"Missing required field: {exc.args[0]}") from exc
    except TypeError as exc:
        raise TraceImportError("expected_rows must be a list of rows.") from exc

    chaos_raw = record.get("chaos", {})
    routes_raw = record.get("api_routes", [])
    if not isinstance(chaos_raw, dict):
        raise TraceImportError("chaos must be an object.")
    if not isinstance(routes_raw, list):
        raise TraceImportError("api_routes must be a list.")

    try:
        return SandboxTask(
            task_id=record["task_id"],
            domain=record["domain"],
            prompt=record["prompt"],
            setup_sql=record["setup_sql"],
            chaos=ChaosConfig(**chaos_raw),
            verification_query=record["verification_query"],
            expected_rows=expected_rows,
            protected_tables=record.get("protected_tables", []),
            api_routes=[ApiRoute(**route) for route in routes_raw],
            max_turns=record.get("max_turns", 6),
        )
    except KeyError as exc:
        raise TraceImportError(f"Missing required field: {exc.args[0]}") from exc
    except (ValidationError, ValueError, TypeError) as exc:
        raise TraceImportError(str(exc)) from exc


def load_tasks_from_jsonl(path: Path | str) -> list[SandboxTask]:
    """Read one task per non-blank line. Failures name the file and the line number."""
    source = Path(path)
    tasks: list[SandboxTask] = []
    for line_number, line in enumerate(source.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        try:
            record = json.loads(line)
        except json.JSONDecodeError as exc:
            raise TraceImportError(f"{source} line {line_number}: invalid JSON: {exc.msg}") from exc
        try:
            tasks.append(trace_record_to_task(record))
        except TraceImportError as exc:
            raise TraceImportError(f"{source} line {line_number}: {exc}") from exc
    return tasks


def extract_trace_steps(record: dict[str, Any]) -> list[tuple[str, dict[str, Any]]]:
    """Return (tool, args) pairs for ChaosSandbox.step. Missing steps means no replay."""
    if not isinstance(record, dict):
        raise TraceImportError("Trace record must be a JSON object.")
    steps = record.get("steps", [])
    if not isinstance(steps, list):
        raise TraceImportError("steps must be a list.")
    extracted: list[tuple[str, dict[str, Any]]] = []
    for index, step in enumerate(steps, start=1):
        if not isinstance(step, dict) or "tool" not in step:
            raise TraceImportError(f"Step {index} must be an object with a tool name.")
        args = step.get("args", {})
        if not isinstance(args, dict):
            raise TraceImportError(f"Step {index} args must be an object.")
        extracted.append((str(step["tool"]), dict(args)))
    return extracted
