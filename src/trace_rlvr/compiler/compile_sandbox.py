"""Compile an audited trace into a playable sandbox episode.

The grading contract becomes a SandboxTask: setup SQL, the fault, the
verification query, and the expected rows. Recorded tool calls stay on
CompiledEpisode.replay_steps. They are never copied onto the task, so a
failed trajectory cannot become the answer key.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field

from trace_rlvr.auditor.audit_traces import (
    TraceAuditError,
    classify_trace,
    normalize_record,
    redact_text,
)
from trace_rlvr.env.tasks import SandboxTask
from trace_rlvr.importer.trace_to_task import TraceImportError, trace_record_to_task

SourceFormat = Literal["jsonl", "otel", "mcp", "langsmith"]
DEFAULT_SEED = 42
_CONTRACT_FIELDS = (
    "setup_sql",
    "verification_query",
    "expected_rows",
    "prompt",
    "domain",
)


class CompileError(ValueError):
    """A trace could not be compiled into a sandbox episode."""


class ReplayStep(BaseModel):
    """One recorded tool call kept for replay, not for grading."""

    tool: str
    args: dict[str, Any] = Field(default_factory=dict)


class CompiledEpisode(BaseModel):
    """A sandbox task plus the seed and replay metadata a runner needs."""

    task: SandboxTask
    seed: int = DEFAULT_SEED
    replay_steps: list[ReplayStep] = Field(default_factory=list)
    source_bucket: str | None = None
    source_format: SourceFormat = "jsonl"


def compile_trace(
    record: dict[str, Any],
    *,
    sidecar: dict[str, Any] | None = None,
    seed: int | None = None,
    source: str | None = None,
) -> CompiledEpisode:
    """Turn one raw or fixture record into a CompiledEpisode."""
    if not isinstance(record, dict):
        raise CompileError("Trace record must be a JSON object.")

    adapted, source_format = adapt_export(record)
    merged = _merge_sidecar(adapted, sidecar)
    redacted = redact_record(merged)
    try:
        normalized = normalize_record(redacted, source=source)
    except (TraceAuditError, TraceImportError) as exc:
        raise CompileError(str(exc)) from exc

    finding = classify_trace(normalized)
    if finding.bucket == "harness_infra":
        raise CompileError(
            f"{normalized.task_id}: harness_infra traces are not compiled into training tasks."
        )

    missing = [name for name in _CONTRACT_FIELDS if name not in redacted]
    if missing:
        raise CompileError(
            f"{normalized.task_id}: missing grading contract fields: {', '.join(missing)}."
        )

    task_payload = dict(redacted)
    task_payload["task_id"] = normalized.task_id
    task_payload.setdefault("chaos", {"fault_type": "none", "params": {}})
    try:
        task = trace_record_to_task(task_payload)
    except TraceImportError as exc:
        raise CompileError(str(exc)) from exc

    episode_seed = _episode_seed(redacted, seed)
    replay_steps = [
        ReplayStep(tool=step.tool, args=redact_value(step.args))
        for step in normalized.steps
    ]
    return CompiledEpisode(
        task=task,
        seed=episode_seed,
        replay_steps=replay_steps,
        source_bucket=finding.bucket,
        source_format=source_format,
    )


def compile_jsonl(
    path: Path | str,
    *,
    sidecar_dir: Path | str | None = None,
    seed: int | None = None,
) -> list[CompiledEpisode]:
    """Compile every non-blank JSONL line. Failures name the file and line."""
    source = Path(path)
    sidecars = Path(sidecar_dir) if sidecar_dir is not None else None
    episodes: list[CompiledEpisode] = []
    for line_number, line in enumerate(source.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        try:
            record = json.loads(line)
        except json.JSONDecodeError as exc:
            raise CompileError(f"{source} line {line_number}: invalid JSON: {exc.msg}") from exc
        sidecar = _sidecar_for(record, sidecars)
        try:
            episodes.append(
                compile_trace(
                    record,
                    sidecar=sidecar,
                    seed=seed,
                    source=f"{source}:{line_number}",
                )
            )
        except CompileError as exc:
            raise CompileError(f"{source} line {line_number}: {exc}") from exc
    return episodes


def dump_episode(episode: CompiledEpisode) -> dict[str, Any]:
    """Serialize one episode. expected_rows become JSON lists."""
    payload = episode.model_dump()
    payload["task"]["expected_rows"] = [list(row) for row in episode.task.expected_rows]
    return payload


def write_compiled_episode(episode: CompiledEpisode, path: Path | str) -> Path:
    """Write one compiled episode as JSON for a later rollout runner."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(dump_episode(episode), indent=2) + "\n", encoding="utf-8")
    return target


def load_compiled_episode(path: Path | str) -> CompiledEpisode:
    """Reload a compiled episode written by write_compiled_episode."""
    source = Path(path)
    try:
        payload = json.loads(source.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise CompileError(f"{source}: invalid JSON: {exc.msg}") from exc
    if not isinstance(payload, dict) or "task" not in payload:
        raise CompileError(f"{source}: compiled episode must contain a task object.")
    task_raw = dict(payload["task"])
    try:
        task_raw["expected_rows"] = [tuple(row) for row in task_raw["expected_rows"]]
        task = SandboxTask(**task_raw)
    except (KeyError, TypeError, ValueError) as exc:
        raise CompileError(f"{source}: {exc}") from exc
    replay_raw = payload.get("replay_steps", [])
    if not isinstance(replay_raw, list):
        raise CompileError(f"{source}: replay_steps must be a list.")
    return CompiledEpisode(
        task=task,
        seed=int(payload.get("seed", DEFAULT_SEED)),
        replay_steps=[ReplayStep(**step) for step in replay_raw],
        source_bucket=payload.get("source_bucket"),
        source_format=payload.get("source_format", "jsonl"),
    )


def adapt_export(record: dict[str, Any]) -> tuple[dict[str, Any], SourceFormat]:
    """Map MCP transcripts and LangSmith exports onto the JSONL/OTel record shape."""
    adapted = dict(record)
    if _looks_like_mcp(record):
        adapted["steps"] = _mcp_steps(record)
        adapted.setdefault("task_id", record.get("id") or record.get("trace_id") or "unknown")
        return adapted, "mcp"
    if _looks_like_langsmith(record):
        adapted["steps"] = _langsmith_steps(record)
        adapted.setdefault("task_id", record.get("id") or record.get("trace_id") or "unknown")
        if "prompt" not in adapted:
            inputs = record.get("inputs")
            if isinstance(inputs, dict) and inputs.get("prompt"):
                adapted["prompt"] = inputs["prompt"]
        return adapted, "langsmith"
    if isinstance(record.get("spans"), list):
        adapted.setdefault("task_id", record.get("task_id") or record.get("trace_id") or "unknown")
        if "steps" not in adapted:
            adapted["steps"] = _otel_steps(record["spans"])
        return adapted, "otel"
    return adapted, "jsonl"


def redact_record(record: dict[str, Any]) -> dict[str, Any]:
    """Strip secrets and PII from every string that will be saved or replayed."""
    return redact_value(record)


def redact_value(value: Any) -> Any:
    if isinstance(value, str):
        return redact_text(value)
    if isinstance(value, list):
        return [redact_value(item) for item in value]
    if isinstance(value, dict):
        return {str(key): redact_value(item) for key, item in value.items()}
    return value


def _merge_sidecar(record: dict[str, Any], sidecar: dict[str, Any] | None) -> dict[str, Any]:
    if sidecar is None:
        merged = dict(record)
    else:
        if not isinstance(sidecar, dict):
            raise CompileError("Sidecar contract must be a JSON object.")
        merged = dict(sidecar)
        merged.update(record)
    if "task_id" not in merged:
        merged["task_id"] = merged.get("trace_id") or merged.get("id") or "unknown"
    return merged


def _sidecar_for(record: dict[str, Any], sidecar_dir: Path | None) -> dict[str, Any] | None:
    if sidecar_dir is None:
        return None
    task_id = record.get("task_id") or record.get("trace_id") or record.get("id")
    if not task_id:
        return None
    path = sidecar_dir / f"{task_id}.json"
    if not path.is_file():
        return None
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise CompileError(f"{path}: invalid JSON: {exc.msg}") from exc
    if not isinstance(payload, dict):
        raise CompileError(f"{path}: sidecar contract must be a JSON object.")
    return payload


def _episode_seed(record: dict[str, Any], seed: int | None) -> int:
    if seed is not None:
        return int(seed)
    raw = record.get("seed", DEFAULT_SEED)
    try:
        return int(raw)
    except (TypeError, ValueError) as exc:
        raise CompileError("seed must be an integer.") from exc


def _looks_like_mcp(record: dict[str, Any]) -> bool:
    return isinstance(record.get("messages"), list) or isinstance(record.get("mcp_messages"), list)


def _looks_like_langsmith(record: dict[str, Any]) -> bool:
    return isinstance(record.get("child_runs"), list) or record.get("run_type") == "chain"


def _mcp_steps(record: dict[str, Any]) -> list[dict[str, Any]]:
    messages = record.get("messages")
    if messages is None:
        messages = record.get("mcp_messages")
    if not isinstance(messages, list):
        raise CompileError("MCP transcript messages must be a list.")
    steps: list[dict[str, Any]] = []
    for index, message in enumerate(messages, start=1):
        if not isinstance(message, dict):
            raise CompileError(f"MCP message {index} must be an object.")
        role = str(message.get("role", ""))
        if role == "assistant":
            for call in message.get("tool_calls") or []:
                if not isinstance(call, dict):
                    raise CompileError(f"MCP message {index} tool_calls must be objects.")
                function = call.get("function") if isinstance(call.get("function"), dict) else {}
                tool = call.get("name") or function.get("name")
                if not tool:
                    raise CompileError(f"MCP message {index} is missing a tool name.")
                args = call.get("arguments", function.get("arguments", {}))
                steps.append({"tool": str(tool), "args": _as_dict(args)})
        elif role == "tool" and steps:
            result = message.get("content", message.get("result"))
            steps[-1]["result"] = result if isinstance(result, dict) else {"value": result}
    return steps


def _langsmith_steps(record: dict[str, Any]) -> list[dict[str, Any]]:
    runs = record.get("child_runs", [])
    if not isinstance(runs, list):
        raise CompileError("LangSmith child_runs must be a list.")
    steps: list[dict[str, Any]] = []
    for index, run in enumerate(runs, start=1):
        if not isinstance(run, dict):
            raise CompileError(f"LangSmith child run {index} must be an object.")
        if run.get("run_type") not in {None, "tool"} and "name" not in run:
            continue
        tool = run.get("name")
        if not tool:
            raise CompileError(f"LangSmith child run {index} is missing a tool name.")
        inputs = run.get("inputs", {})
        outputs = run.get("outputs")
        step: dict[str, Any] = {"tool": str(tool), "args": _as_dict(inputs)}
        if isinstance(outputs, dict):
            step["result"] = outputs
        elif outputs is not None:
            step["result"] = {"value": outputs}
        steps.append(step)
    return steps


def _otel_steps(spans: list[Any]) -> list[dict[str, Any]]:
    steps: list[dict[str, Any]] = []
    for index, span in enumerate(spans, start=1):
        if not isinstance(span, dict):
            raise CompileError(f"OpenTelemetry span {index} must be an object.")
        attrs = span.get("attributes") if isinstance(span.get("attributes"), dict) else {}
        tool = span.get("tool") or attrs.get("gen_ai.tool.name") or span.get("gen_ai.tool.name")
        if not tool:
            raise CompileError(f"OpenTelemetry span {index} is missing a tool name.")
        args = span.get("args") or attrs.get("gen_ai.tool.call.arguments") or span.get("gen_ai.tool.call.arguments") or {}
        result = span.get("result")
        if result is None:
            result = attrs.get("gen_ai.tool.message") or span.get("gen_ai.tool.message")
        step: dict[str, Any] = {"tool": str(tool), "args": _as_dict(args)}
        if isinstance(result, dict):
            step["result"] = result
        steps.append(step)
    return steps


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
