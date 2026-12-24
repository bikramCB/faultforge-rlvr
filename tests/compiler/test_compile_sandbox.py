"""Phase 2 compiler: traces become sandbox episodes without leaking the answer key."""

import json
from pathlib import Path

import pytest

from trace_rlvr.compiler.compile_sandbox import (
    CompileError,
    compile_jsonl,
    compile_trace,
    dump_episode,
    load_compiled_episode,
    write_compiled_episode,
)
from trace_rlvr.compiler.runner import EpisodeRunner, task_bundle
from trace_rlvr.env.sandbox import ChaosSandbox
from trace_rlvr.env.verifier import verify_episode
from trace_rlvr.importer.trace_to_task import load_tasks_from_jsonl, trace_record_to_task

ROOT = Path(__file__).resolve().parents[2]
SAMPLE = ROOT / "data" / "sample_traces"
INVENTORY = ROOT / "data" / "inventory_traces"
COMPILE = ROOT / "data" / "compile_traces"
SIDECARS = ROOT / "data" / "compile_sidecars"
AUDIT = ROOT / "data" / "audit_traces"


def _record(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8").splitlines()[0])


def test_compiler_package_exports_compile_trace() -> None:
    from trace_rlvr.compiler.compile_sandbox import compile_trace as imported

    assert imported is compile_trace


def test_sample_fixtures_compile_to_the_same_tasks_as_the_importer() -> None:
    for path in sorted(SAMPLE.glob("*.jsonl")):
        imported = load_tasks_from_jsonl(path)[0]
        compiled = compile_jsonl(path)[0]
        assert compiled.task == imported
        assert compiled.seed == 42
        assert compiled.replay_steps
        assert "steps" not in compiled.task.model_dump()


def test_failing_schema_steps_stay_off_the_grading_target() -> None:
    record = _record(SAMPLE / "schema_drift.jsonl")
    episode = compile_trace(record)
    imported = trace_record_to_task(record)

    assert episode.task.verification_query == imported.verification_query
    assert episode.task.expected_rows == imported.expected_rows
    assert episode.replay_steps[0].args["query"] == "UPDATE subscriptions SET mrr = 50000"
    assert episode.task.expected_rows == [(1, 50000)]

    sandbox = ChaosSandbox(episode.task, seed=episode.seed)
    failed = sandbox.step("run_sql", episode.replay_steps[0].args)
    assert failed["status"] == "error"
    assert "no such column: mrr" in failed["error"]

    for step in episode.replay_steps[1:]:
        sandbox.step(step.tool, step.args)
    verdict = verify_episode(sandbox)
    assert verdict.solved is True
    sandbox.close()


def test_harness_infra_traces_are_not_compiled() -> None:
    record = _record(AUDIT / "harness_timeout.jsonl")
    with pytest.raises(CompileError, match="harness_infra"):
        compile_trace(record)


def test_otel_record_compiles_with_a_sidecar_contract() -> None:
    sidecar = json.loads((SIDECARS / "otel_clean_01.json").read_text(encoding="utf-8"))
    episode = compile_trace(_record(COMPILE / "otel_clean.jsonl"), sidecar=sidecar)
    assert episode.source_format == "otel"
    assert episode.task.task_id == "otel_clean_01"
    assert [step.tool for step in episode.replay_steps] == ["run_sql", "submit"]

    runner = EpisodeRunner(episode)
    runner.reset()
    for step in episode.replay_steps:
        runner.step(step.tool, step.args)
    assert runner.grade().solved is True
    runner.close()


def test_mcp_and_langsmith_exports_compile_and_redact_secrets() -> None:
    mcp = compile_jsonl(COMPILE / "mcp_clean.jsonl")[0]
    langsmith = compile_jsonl(COMPILE / "langsmith_clean.jsonl")[0]
    assert mcp.source_format == "mcp"
    assert langsmith.source_format == "langsmith"
    assert "mcp-secret-token" not in mcp.task.prompt
    assert "owner@example.com" not in mcp.task.prompt
    assert "[REDACTED]" in mcp.task.prompt
    assert langsmith.task.prompt == "Set invoice 1 amount_cents to 2500."

    dumped = json.dumps(dump_episode(mcp))
    assert "mcp-secret-token" not in dumped
    assert "owner@example.com" not in dumped


def test_compiled_episode_round_trips_through_json(tmp_path: Path) -> None:
    episode = compile_jsonl(SAMPLE / "rate_limit.jsonl")[0]
    path = write_compiled_episode(episode, tmp_path / "rate_limit.json")
    loaded = load_compiled_episode(path)
    assert loaded.task == episode.task
    assert loaded.seed == episode.seed
    assert loaded.replay_steps == episode.replay_steps
    assert loaded.task.chaos.fault_type == "rate_limit_once"


def test_same_compiled_task_starts_from_the_same_snapshot() -> None:
    episode = compile_jsonl(SAMPLE / "schema_drift.jsonl")[0]
    first = ChaosSandbox(episode.task, seed=episode.seed)
    second = ChaosSandbox(episode.task, seed=episode.seed)
    assert first.snapshot() == second.snapshot()
    first.close()
    second.close()


def test_inventory_fixtures_compile_replay_and_grade() -> None:
    expected = {
        "schema_drift.jsonl": "schema_drift",
        "strict_payload.jsonl": "strict_payload",
        "stale_cursor.jsonl": "stale_cursor",
    }
    for name, fault_type in expected.items():
        episode = compile_jsonl(INVENTORY / name)[0]
        assert episode.task.domain == "inventory"
        assert episode.task.chaos.fault_type == fault_type
        runner = EpisodeRunner(episode)
        runner.reset()
        for step in episode.replay_steps:
            runner.step(step.tool, step.args)
        verdict = runner.grade()
        assert verdict.solved is True
        runner.close()


def test_stale_cursor_rejects_the_poisoned_page_token() -> None:
    episode = compile_jsonl(INVENTORY / "stale_cursor.jsonl")[0]
    runner = EpisodeRunner(episode)
    first = runner.step("list_rows", {"table": "orders"})
    poisoned = runner.step("list_rows", {"table": "orders", "cursor": first["next_cursor"]})
    recovered = runner.step("list_rows", {"table": "orders", "cursor": "2"})
    assert first["next_cursor"] == "expired"
    assert poisoned["code"] == 409
    assert recovered["rows"] == [(3, "widget-c", 1)]
    runner.close()


def test_runner_bundle_exposes_prompt_tools_and_seed() -> None:
    episode = compile_jsonl(SAMPLE / "clean_sql.jsonl")[0]
    bundle = task_bundle(episode)
    assert bundle["format"] == "trace-rlvr.sandbox.v1"
    assert bundle["prompt"] == episode.task.prompt
    assert bundle["seed"] == 42
    assert "run_sql" in bundle["tools"]
    assert bundle["compiled"]["task"]["expected_rows"] == [[1, 2500]]
    assert "steps" not in bundle["compiled"]["task"]


def test_malformed_json_names_the_line(tmp_path: Path) -> None:
    path = tmp_path / "bad.jsonl"
    valid = (SAMPLE / "schema_drift.jsonl").read_text(encoding="utf-8").strip()
    path.write_text(valid + "\n{not-json\n", encoding="utf-8")
    with pytest.raises(CompileError, match="line 2: invalid JSON"):
        compile_jsonl(path)


def test_otel_without_sidecar_reports_the_missing_contract() -> None:
    with pytest.raises(CompileError, match="missing grading contract"):
        compile_jsonl(COMPILE / "otel_clean.jsonl")
