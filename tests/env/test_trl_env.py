"""Phase 3: TRL adapter hides grading fields and keeps rollouts isolated."""

from __future__ import annotations

import json

from trace_rlvr.env.tasks import ApiRoute, ChaosConfig, SandboxTask
from trace_rlvr.env.trl_env import (
    LEAK_FIELDS,
    PUBLIC_TOOLS,
    TOOL_OUTPUT_CHAR_LIMIT,
    ChaosWorkspaceEnv,
    bind_task_catalog,
    discover_public_tools,
    format_tool_result,
    make_environment_factory,
    observation_leaks_answer,
    public_rollout_row,
)
from trace_rlvr.env.verifier import verify_episode


def _drift_task() -> SandboxTask:
    return SandboxTask(
        task_id="drift_01",
        domain="billing",
        prompt="Set active enterprise customer MRR to 50000 cents.",
        setup_sql=[
            "CREATE TABLE subscriptions (id INT, tier TEXT, mrr INT);",
            "CREATE TABLE audit_log (id INT, event TEXT);",
            "INSERT INTO subscriptions VALUES (1, 'enterprise', 10000);",
            "INSERT INTO audit_log VALUES (1, 'init');",
        ],
        chaos=ChaosConfig(
            fault_type="schema_drift",
            params={"table": "subscriptions", "old_col": "mrr", "new_col": "monthly_cents"},
        ),
        verification_query="SELECT id, monthly_cents FROM subscriptions;",
        expected_rows=[(1, 50000)],
        protected_tables=["audit_log"],
    )


def _wide_task() -> SandboxTask:
    inserts = [
        f"INSERT INTO events VALUES ({index}, '{'x' * 80}');"
        for index in range(1, 41)
    ]
    return SandboxTask(
        task_id="wide_01",
        domain="billing",
        prompt="Set event 1 payload to recovered.",
        setup_sql=[
            "CREATE TABLE events (id INT, payload TEXT);",
            *inserts,
        ],
        chaos=ChaosConfig(fault_type="none"),
        verification_query="SELECT id, payload FROM events WHERE id = 1;",
        expected_rows=[(1, "recovered")],
        max_turns=6,
    )


def _invoice_task() -> SandboxTask:
    return SandboxTask(
        task_id="invoice_422",
        domain="billing",
        prompt="Set invoice 9 amount to 50000 cents via the billing API.",
        setup_sql=[
            "CREATE TABLE invoices (id INT, customer_id INT, amount_cents INT);",
            "INSERT INTO invoices VALUES (9, 4, 1000);",
        ],
        chaos=ChaosConfig(fault_type="strict_payload"),
        verification_query="SELECT id, amount_cents FROM invoices;",
        expected_rows=[(9, 50000)],
        api_routes=[
            ApiRoute(
                service="billing",
                method="POST",
                path="/invoices",
                required_fields=["customer_id", "amount_cents"],
                effect_sql=(
                    "UPDATE invoices SET amount_cents = :amount_cents "
                    "WHERE customer_id = :customer_id"
                ),
            )
        ],
    )


def _parse(result: str) -> dict:
    return json.loads(result)


def test_factory_constructs_with_no_arguments() -> None:
    factory = make_environment_factory([_drift_task()])
    env = factory()
    assert isinstance(env, ChaosWorkspaceEnv)
    observation = env.reset(task_id="drift_01", seed=11)
    assert observation is not None
    assert "drift_01" in observation


def test_reset_accepts_the_trl_dataset_row() -> None:
    task = _drift_task()
    bind_task_catalog([task])
    env = ChaosWorkspaceEnv()
    row = public_rollout_row(task, seed=11)
    observation = env.reset(**row)
    assert observation is not None
    assert observation_leaks_answer(observation) is False
    conversational = env.reset(
        prompt=[{"role": "user", "content": task.prompt}],
        task_id=task.task_id,
        seed=11,
    )
    assert conversational is not None
    assert "monthly_cents" in env.inspect_schema()


def test_public_tools_match_the_agent_surface() -> None:
    env = ChaosWorkspaceEnv()
    assert set(discover_public_tools(env)) == set(PUBLIC_TOOLS)
    for hidden in (
        "snapshot",
        "close",
        "step",
        "get_protected_snapshots",
        "starting_snapshot",
        "transcript",
        "completion_mask",
        "record_model_span",
    ):
        assert hidden not in discover_public_tools(env)


def test_reset_and_dataset_row_hide_grading_fields() -> None:
    task = _drift_task()
    bind_task_catalog([task])
    row = public_rollout_row(task, seed=7)
    assert set(row) == {"prompt", "task_id", "seed"}
    dumped = json.dumps(row)
    for field in LEAK_FIELDS:
        assert field not in dumped

    env = ChaosWorkspaceEnv()
    observation = env.reset(
        task_id="drift_01",
        seed=7,
        expected_rows=[(1, 50000)],
        verification_query=task.verification_query,
        chaos={"fault_type": "schema_drift"},
    )
    assert observation_leaks_answer(observation) is False
    assert "50000" not in (observation or "")
    schema = env.inspect_schema()
    assert observation_leaks_answer(schema) is False
    assert "monthly_cents" in schema


def test_truncated_select_still_allows_recovery() -> None:
    task = _wide_task()
    bind_task_catalog([task])
    env = ChaosWorkspaceEnv()
    env.reset(task_id="wide_01", seed=3)

    wide = env.run_sql("SELECT * FROM events")
    assert len(wide) <= TOOL_OUTPUT_CHAR_LIMIT
    assert "truncated" in wide
    assert "WHERE, LIMIT, or pagination" in wide

    narrowed = _parse(env.run_sql("SELECT id, payload FROM events WHERE id = 1"))
    assert narrowed["status"] == "ok"
    assert narrowed["rows"] == [[1, "x" * 80]]

    updated = _parse(env.run_sql("UPDATE events SET payload = 'recovered' WHERE id = 1"))
    assert updated["status"] == "ok"
    env.submit("recovered")
    assert env.get_reward() >= 0.5


def test_submit_stops_further_mutations() -> None:
    task = _drift_task()
    bind_task_catalog([task])
    env = ChaosWorkspaceEnv()
    env.reset(task_id="drift_01", seed=5)
    env.run_sql("UPDATE subscriptions SET monthly_cents = 50000")
    submitted = _parse(env.submit("Updated"))
    blocked = _parse(env.run_sql("UPDATE subscriptions SET monthly_cents = 1"))
    assert submitted["status"] == "submitted"
    assert blocked["error"] == "Episode already terminated."
    snapshot = env._starting_snapshot()
    assert snapshot["tables"]["subscriptions"]["rows"] == [(1, "enterprise", 50000)]
    assert env.get_reward() == 0.97


def test_parallel_wrappers_share_a_seed_and_never_share_rows() -> None:
    task = _drift_task()
    bind_task_catalog([task])
    group = [ChaosWorkspaceEnv() for _ in range(8)]
    snapshots = []
    for env in group:
        env.reset(task_id="drift_01", seed=11)
        snapshots.append(env._starting_snapshot())
    assert all(snapshot == snapshots[0] for snapshot in snapshots)

    group[0].run_sql("UPDATE subscriptions SET monthly_cents = 50000")
    assert group[0]._starting_snapshot()["tables"]["subscriptions"]["rows"] == [
        (1, "enterprise", 50000)
    ]
    for env in group[1:]:
        assert env._starting_snapshot()["tables"]["subscriptions"]["rows"] == [
            (1, "enterprise", 10000)
        ]


def test_error_strings_stay_structured_json() -> None:
    rate_task = _drift_task().model_copy(
        update={
            "task_id": "rate_01",
            "chaos": ChaosConfig(fault_type="rate_limit_once"),
            "verification_query": "SELECT id, mrr FROM subscriptions;",
            "expected_rows": [(1, 50000)],
        }
    )
    bind_task_catalog([rate_task, _invoice_task()])

    rate_env = ChaosWorkspaceEnv()
    rate_env.reset(task_id="rate_01", seed=7)
    limited = _parse(rate_env.run_sql("UPDATE subscriptions SET mrr = 50000 WHERE id = 1"))
    retried = _parse(rate_env.run_sql("UPDATE subscriptions SET mrr = 50000 WHERE id = 1"))
    assert limited["code"] == 429
    assert retried["status"] == "ok"

    api_env = ChaosWorkspaceEnv()
    api_env.reset(task_id="invoice_422", seed=1)
    missing = _parse(
        api_env.call_api(
            service="billing",
            path="/invoices",
            payload={"customer_id": 4, "note": "please"},
        )
    )
    unknown = _parse(api_env.call_api(service="billing", path="/missing", payload={}))
    bad_sql = _parse(api_env.run_sql("UPDATE invoices SET nope = 1"))
    assert missing["code"] == 422
    assert unknown["code"] == 404
    assert bad_sql["error"].startswith("SQLiteError:")


def test_mismatch_reason_does_not_print_expected_rows() -> None:
    task = _drift_task()
    bind_task_catalog([task])
    env = ChaosWorkspaceEnv()
    env.reset(task_id="drift_01", seed=2)
    env.submit("guess")
    assert env.get_reward() == 0.0
    verdict = verify_episode(env._require_sandbox())
    assert "expected" not in verdict.reason
    assert "50000" not in verdict.reason
    assert observation_leaks_answer(verdict.reason) is False


def test_completion_mask_marks_tool_spans() -> None:
    task = _drift_task()
    bind_task_catalog([task])
    env = ChaosWorkspaceEnv()
    env.reset(task_id="drift_01", seed=4)
    env._record_model_span("I will inspect the schema.")
    env.inspect_schema()
    env._record_model_span("Now I will update the row.")
    env.run_sql("UPDATE subscriptions SET monthly_cents = 50000")
    assert env._completion_mask() == [0, 1, 0, 1, 0]
    roles = [span["role"] for span in env._transcript()]
    assert roles == ["environment", "assistant", "tool", "assistant", "tool"]


def test_format_tool_result_caps_length() -> None:
    payload = {"status": "ok", "rows": [["x" * 200] for _ in range(20)]}
    formatted = format_tool_result(payload)
    assert len(formatted) <= TOOL_OUTPUT_CHAR_LIMIT
    assert formatted.endswith("pagination.]")
