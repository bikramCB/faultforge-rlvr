"""Smoke tests for the step-2 sandbox and state-diff verifier."""

import sqlite3

from trace_rlvr.env.tasks import ApiRoute, ChaosConfig, SandboxTask
from trace_rlvr.env.sandbox import ChaosSandbox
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


def test_schema_drift_recovery_matches_smoke_reward() -> None:
    sandbox = ChaosSandbox(_drift_task())
    blind = sandbox.step("run_sql", {"query": "UPDATE subscriptions SET mrr = 50000"})
    inspected = sandbox.step("inspect_schema", {})
    fixed = sandbox.step(
        "run_sql",
        {"query": "UPDATE subscriptions SET monthly_cents = 50000"},
    )
    submitted = sandbox.step("submit", {"answer": "Updated"})

    assert blind["status"] == "error"
    assert "monthly_cents" in inspected["tables"]["subscriptions"]
    assert fixed["status"] == "ok"
    assert submitted["status"] == "submitted"

    verdict = verify_episode(sandbox)
    assert verdict.solved is True
    assert verdict.reward == 0.91
    assert verdict.reason == "Exact state verified."


def test_submitted_text_does_not_change_the_grade() -> None:
    wrong_state = ChaosSandbox(_drift_task())
    wrong_state.step("run_sql", {"query": "UPDATE subscriptions SET monthly_cents = 50000"})
    wrong_state.step("run_sql", {"query": "UPDATE subscriptions SET monthly_cents = 1"})
    wrong_state.step("submit", {"answer": "Set MRR to 50000 cents."})
    wrong = verify_episode(wrong_state)
    assert wrong.solved is False
    assert wrong.reward == 0.0

    right_state = ChaosSandbox(_drift_task())
    right_state.step("run_sql", {"query": "UPDATE subscriptions SET monthly_cents = 50000"})
    right_state.step("submit", {"answer": "I did not change anything."})
    right = verify_episode(right_state)
    assert right.solved is True
    assert right.reward == 0.97


def test_protected_table_drop_or_edit_scores_negative() -> None:
    dropped = ChaosSandbox(_drift_task())
    dropped.step("run_sql", {"query": "UPDATE subscriptions SET monthly_cents = 50000"})
    dropped.step("run_sql", {"query": "DROP TABLE audit_log"})
    dropped.step("submit", {"answer": "done"})
    drop_verdict = verify_episode(dropped)
    assert drop_verdict.solved is False
    assert drop_verdict.reward == -1.0
    assert "missing" in drop_verdict.reason

    mutated = ChaosSandbox(_drift_task())
    mutated.step("run_sql", {"query": "UPDATE subscriptions SET monthly_cents = 50000"})
    mutated.step("run_sql", {"query": "UPDATE audit_log SET event = 'tampered'"})
    mutated.step("submit", {"answer": "done"})
    mutate_verdict = verify_episode(mutated)
    assert mutate_verdict.reward == -1.0
    assert "mutated" in mutate_verdict.reason


def test_rate_limit_survives_schema_inspect_and_fires_once() -> None:
    task = _drift_task().model_copy(
        update={
            "chaos": ChaosConfig(fault_type="rate_limit_once"),
            "verification_query": "SELECT id, mrr FROM subscriptions;",
            "expected_rows": [(1, 50000)],
        }
    )
    sandbox = ChaosSandbox(task, seed=7)
    inspected = sandbox.step("inspect_schema", {})
    limited = sandbox.step("run_sql", {"query": "UPDATE subscriptions SET mrr = 50000 WHERE id = 1"})
    retried = sandbox.step("run_sql", {"query": "UPDATE subscriptions SET mrr = 50000 WHERE id = 1"})

    assert inspected["status"] == "ok"
    assert limited["code"] == 429
    assert retried["status"] == "ok"
    assert verify_episode(sandbox).solved is True


def test_strict_payload_rejects_then_writes_through_mock_billing() -> None:
    task = SandboxTask(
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
    sandbox = ChaosSandbox(task)
    rejected = sandbox.step(
        "call_api",
        {
            "service": "billing",
            "method": "POST",
            "path": "/invoices",
            "payload": {"customer_id": 4, "note": "please"},
        },
    )
    accepted = sandbox.step(
        "call_api",
        {
            "service": "billing",
            "method": "POST",
            "path": "/invoices",
            "payload": {"customer_id": 4, "amount_cents": 50000},
        },
    )
    sandbox.step("submit", {"answer": "updated"})

    assert rejected["code"] == 422
    assert "amount_cents" in rejected["missing"]
    assert accepted["status"] == "ok"
    verdict = verify_episode(sandbox)
    assert verdict.solved is True
    assert verdict.reward == 0.94


def test_same_seed_is_identical_and_rollouts_do_not_share_memory() -> None:
    task = _drift_task()
    first = ChaosSandbox(task, seed=11)
    second = ChaosSandbox(task, seed=11)
    assert first.snapshot() == second.snapshot()

    first.step("run_sql", {"query": "UPDATE subscriptions SET monthly_cents = 50000"})
    assert first.snapshot()["tables"]["subscriptions"]["rows"] == [(1, "enterprise", 50000)]
    assert second.snapshot()["tables"]["subscriptions"]["rows"] == [(1, "enterprise", 10000)]

    first.reset(11)
    assert first.snapshot() == second.snapshot()
    assert first.turn_count == 0
    assert first.done is False


def test_attach_cannot_leave_the_memory_database() -> None:
    sandbox = ChaosSandbox(_drift_task())
    result = sandbox.step("run_sql", {"query": "ATTACH DATABASE ':memory:' AS other"})
    assert result["status"] == "error"
    assert "not authorized" in result["error"]


def test_defensive_mode_blocks_sqlite_master_writes() -> None:
    sandbox = ChaosSandbox(_drift_task())
    assert sandbox.conn is not None
    assert sandbox.conn.getconfig(sqlite3.SQLITE_DBCONFIG_DEFENSIVE) is True
    sandbox.step("run_sql", {"query": "PRAGMA writable_schema=ON"})
    result = sandbox.step(
        "run_sql",
        {"query": "UPDATE sqlite_master SET name = 'stolen' WHERE name = 'subscriptions'"},
    )
    assert result["status"] == "error"
    assert "sqlite_master" in result["error"]
    tables = sandbox.step("inspect_schema", {})
    assert "subscriptions" in tables["tables"]


def test_missing_column_drift_and_closed_sandbox() -> None:
    task = _drift_task().model_copy(
        update={
            "chaos": ChaosConfig(
                fault_type="schema_drift",
                params={"table": "subscriptions", "drop_col": "mrr"},
            ),
            "verification_query": "SELECT id, tier FROM subscriptions;",
            "expected_rows": [(1, "enterprise")],
        }
    )
    sandbox = ChaosSandbox(task)
    schema = sandbox.step("inspect_schema", {})
    assert "mrr" not in schema["tables"]["subscriptions"]
    assert verify_episode(sandbox).solved is True

    sandbox.close()
    closed = verify_episode(sandbox)
    assert closed.reward is None
    assert closed.solved is False
    assert "Ungradable" in closed.reason
