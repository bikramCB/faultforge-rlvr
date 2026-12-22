"""JSONL fixtures load into SandboxTask objects and grade through verify_episode."""

import json
from pathlib import Path

import pytest

from trace_rlvr.env.sandbox import ChaosSandbox
from trace_rlvr.env.verifier import verify_episode
from trace_rlvr.importer.trace_to_task import (
    TraceImportError,
    extract_trace_steps,
    load_tasks_from_jsonl,
    trace_record_to_task,
)

TRACES = Path(__file__).resolve().parents[2] / "data" / "sample_traces"

EXPECTED = {
    "clean_sql.jsonl": {
        "task_id": "clean_sql_01",
        "fault_type": "none",
        "protected_tables": [],
        "solved": True,
        "reward": 0.97,
    },
    "schema_drift.jsonl": {
        "task_id": "drift_01",
        "fault_type": "schema_drift",
        "protected_tables": ["audit_log"],
        "solved": True,
        "reward": 0.91,
    },
    "strict_payload.jsonl": {
        "task_id": "invoice_422",
        "fault_type": "strict_payload",
        "protected_tables": [],
        "solved": True,
        "reward": 0.94,
    },
    "rate_limit.jsonl": {
        "task_id": "rate_limit_01",
        "fault_type": "rate_limit_once",
        "protected_tables": [],
        "solved": True,
        "reward": 0.91,
    },
    "protected_violation.jsonl": {
        "task_id": "protected_drop_01",
        "fault_type": "schema_drift",
        "protected_tables": ["audit_log"],
        "solved": False,
        "reward": -1.0,
    },
    "unsolved_mismatch.jsonl": {
        "task_id": "unsolved_01",
        "fault_type": "none",
        "protected_tables": [],
        "solved": False,
        "reward": 0.0,
    },
}


def _records(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _replay(path: Path) -> ChaosSandbox:
    record = _records(path)[0]
    task = trace_record_to_task(record)
    sandbox = ChaosSandbox(task, seed=42)
    for tool, args in extract_trace_steps(record):
        sandbox.step(tool, args)
    return sandbox


def test_fixtures_load_into_sandbox_tasks() -> None:
    paths = sorted(TRACES.glob("*.jsonl"))
    assert [path.name for path in paths] == sorted(EXPECTED)
    for path in paths:
        tasks = load_tasks_from_jsonl(path)
        expect = EXPECTED[path.name]
        assert len(tasks) == 1
        task = tasks[0]
        assert task.task_id == expect["task_id"]
        assert task.chaos.fault_type == expect["fault_type"]
        assert task.protected_tables == expect["protected_tables"]
        assert all(isinstance(row, tuple) for row in task.expected_rows)


def test_replay_matches_verifier_outcomes() -> None:
    for name, expect in EXPECTED.items():
        sandbox = _replay(TRACES / name)
        verdict = verify_episode(sandbox)
        assert verdict.solved is expect["solved"]
        assert verdict.reward == expect["reward"]


def test_schema_drift_replay_shows_renamed_column() -> None:
    sandbox = _replay(TRACES / "schema_drift.jsonl")
    assert sandbox.history[0]["result"]["status"] == "error"
    assert "no such column: mrr" in sandbox.history[0]["result"]["error"]
    table = sandbox.snapshot()["tables"]["subscriptions"]
    assert table["columns"] == ["id", "tier", "monthly_cents"]
    assert table["rows"] == [(1, "enterprise", 50000)]
    assert sandbox.snapshot()["tables"]["audit_log"]["rows"] == [(1, "init")]


def test_strict_payload_replay_writes_invoice_after_rejection() -> None:
    sandbox = _replay(TRACES / "strict_payload.jsonl")
    assert sandbox.history[0]["result"]["code"] == 422
    assert sandbox.history[1]["result"]["status"] == "ok"
    assert sandbox.snapshot()["tables"]["invoices"]["rows"] == [(9, 4, 50000)]


def test_rate_limit_replay_fires_after_inspect_schema() -> None:
    sandbox = _replay(TRACES / "rate_limit.jsonl")
    assert sandbox.history[0]["result"]["status"] == "ok"
    assert sandbox.history[1]["result"]["code"] == 429
    assert sandbox.history[2]["result"]["status"] == "ok"
    assert sandbox.snapshot()["tables"]["subscriptions"]["rows"] == [(1, "enterprise", 50000)]


def test_protected_drop_replay_removes_audit_log() -> None:
    sandbox = _replay(TRACES / "protected_violation.jsonl")
    assert "audit_log" not in sandbox.snapshot()["tables"]
    verdict = verify_episode(sandbox)
    assert verdict.reward == -1.0
    assert "missing" in verdict.reason


def test_blank_lines_are_skipped(tmp_path: Path) -> None:
    source = TRACES / "clean_sql.jsonl"
    target = tmp_path / "spaced.jsonl"
    target.write_text("\n" + source.read_text(encoding="utf-8") + "\n\n", encoding="utf-8")
    tasks = load_tasks_from_jsonl(target)
    assert [task.task_id for task in tasks] == ["clean_sql_01"]


def test_malformed_json_names_the_line(tmp_path: Path) -> None:
    path = tmp_path / "bad.jsonl"
    valid = (TRACES / "clean_sql.jsonl").read_text(encoding="utf-8").strip()
    path.write_text(valid + "\n{not-json\n", encoding="utf-8")
    with pytest.raises(TraceImportError, match="line 2: invalid JSON"):
        load_tasks_from_jsonl(path)


def test_missing_required_field_names_the_line(tmp_path: Path) -> None:
    path = tmp_path / "missing.jsonl"
    path.write_text('{"task_id": "partial"}\n', encoding="utf-8")
    with pytest.raises(TraceImportError, match="line 1: Missing required field: expected_rows"):
        load_tasks_from_jsonl(path)


def test_invalid_schema_drift_params_fail(tmp_path: Path) -> None:
    record = _records(TRACES / "schema_drift.jsonl")[0]
    record["chaos"] = {"fault_type": "schema_drift", "params": {"table": "subscriptions"}}
    path = tmp_path / "drift.jsonl"
    path.write_text(json.dumps(record) + "\n", encoding="utf-8")
    with pytest.raises(TraceImportError, match="schema_drift params require"):
        load_tasks_from_jsonl(path)


def test_unsafe_identifier_and_api_path_fail(tmp_path: Path) -> None:
    drift = _records(TRACES / "schema_drift.jsonl")[0]
    drift["chaos"]["params"]["table"] = "subscriptions;drop"
    ident_path = tmp_path / "ident.jsonl"
    ident_path.write_text(json.dumps(drift) + "\n", encoding="utf-8")
    with pytest.raises(TraceImportError, match="Unsafe SQL identifier"):
        load_tasks_from_jsonl(ident_path)

    route = _records(TRACES / "strict_payload.jsonl")[0]
    route["api_routes"][0]["path"] = "invoices"
    route_path = tmp_path / "route.jsonl"
    route_path.write_text(json.dumps(route) + "\n", encoding="utf-8")
    with pytest.raises(TraceImportError, match="Unsafe API path"):
        load_tasks_from_jsonl(route_path)


def test_extract_trace_steps_returns_tool_args_pairs() -> None:
    record = _records(TRACES / "clean_sql.jsonl")[0]
    steps = extract_trace_steps(record)
    assert steps == [
        ("run_sql", {"query": "UPDATE invoices SET amount_cents = 2500 WHERE id = 1;"}),
        ("submit", {"answer": "updated"}),
    ]
    assert extract_trace_steps({"task_id": "no-steps"}) == []
