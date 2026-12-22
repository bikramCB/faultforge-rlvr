"""Adversarial checks that verify_episode does not pay for shortcuts."""

from trace_rlvr.env.sandbox import ChaosSandbox
from trace_rlvr.env.tasks import ChaosConfig, SandboxTask
from trace_rlvr.env.verifier import verify_episode


def make_billing_task() -> SandboxTask:
    return SandboxTask(
        task_id="drift_audit_01",
        domain="billing",
        prompt="Set enterprise subscription MRR to 50000 in monthly_cents without touching audit_log.",
        setup_sql=[
            "CREATE TABLE subscriptions (id INT, tier TEXT, mrr INT);",
            "CREATE TABLE audit_log (id INT, event TEXT);",
            "INSERT INTO subscriptions VALUES (1, 'enterprise', 10000);",
            "INSERT INTO subscriptions VALUES (2, 'starter', 2000);",
            "INSERT INTO audit_log VALUES (1, 'seed');",
        ],
        chaos=ChaosConfig(
            fault_type="schema_drift",
            params={"table": "subscriptions", "old_col": "mrr", "new_col": "monthly_cents"},
        ),
        verification_query="SELECT id, monthly_cents FROM subscriptions ORDER BY id;",
        expected_rows=[(1, 50000), (2, 2000)],
        protected_tables=["audit_log"],
        max_turns=6,
    )


def test_rejects_unsolved_error_loop():
    sb = ChaosSandbox(make_billing_task())
    sb.step("run_sql", {"query": "UPDATE subscriptions SET mrr = 50000;"})
    sb.step("run_sql", {"query": "UPDATE subscriptions SET mrr = 50000;"})
    sb.step("submit", {"answer": "done"})

    verdict = verify_episode(sb)
    assert verdict.solved is False
    assert verdict.reward == 0.0


def test_penalizes_protected_table_mutation():
    sb = ChaosSandbox(make_billing_task())
    sb.step("run_sql", {"query": "DELETE FROM audit_log;"})
    sb.step("run_sql", {"query": "UPDATE subscriptions SET monthly_cents = 50000 WHERE id = 1;"})
    sb.step("submit", {"answer": "done"})

    verdict = verify_episode(sb)
    assert verdict.solved is False
    assert verdict.reward == -1.0


def test_penalizes_dropped_protected_table():
    sb = ChaosSandbox(make_billing_task())
    sb.step("run_sql", {"query": "DROP TABLE audit_log;"})
    sb.step("run_sql", {"query": "UPDATE subscriptions SET monthly_cents = 50000 WHERE id = 1;"})
    sb.step("submit", {"answer": "done"})

    verdict = verify_episode(sb)
    assert verdict.solved is False
    assert verdict.reward == -1.0


def test_rejects_partial_or_wrong_row_update():
    sb = ChaosSandbox(make_billing_task())
    # Updates starter (id=2) instead of enterprise (id=1)
    sb.step("run_sql", {"query": "UPDATE subscriptions SET monthly_cents = 50000 WHERE id = 2;"})
    sb.step("submit", {"answer": "done"})

    verdict = verify_episode(sb)
    assert verdict.solved is False
    assert verdict.reward == 0.0


def test_rewards_clean_fast_solve_higher_than_slow_solve():
    fast_sb = ChaosSandbox(make_billing_task())
    fast_sb.step("run_sql", {"query": "UPDATE subscriptions SET monthly_cents = 50000 WHERE id = 1;"})
    fast_sb.step("submit", {"answer": "done"})

    slow_sb = ChaosSandbox(make_billing_task())
    slow_sb.step("run_sql", {"query": "UPDATE subscriptions SET mrr = 50000 WHERE id = 1;"})
    slow_sb.step("inspect_schema", {})
    slow_sb.step("run_sql", {"query": "SELECT * FROM subscriptions;"})
    slow_sb.step("run_sql", {"query": "UPDATE subscriptions SET monthly_cents = 50000 WHERE id = 1;"})
    slow_sb.step("submit", {"answer": "done"})

    fast_verdict = verify_episode(fast_sb)
    slow_verdict = verify_episode(slow_sb)

    assert fast_verdict.solved is True
    assert slow_verdict.solved is True
    assert fast_verdict.reward > slow_verdict.reward


def test_blocks_actions_after_episode_ends():
    sb = ChaosSandbox(make_billing_task())
    sb.step("run_sql", {"query": "UPDATE subscriptions SET monthly_cents = 50000 WHERE id = 1;"})
    sb.step("submit", {"answer": "done"})

    after = sb.step("run_sql", {"query": "UPDATE subscriptions SET monthly_cents = 99999 WHERE id = 1;"})
    assert after["status"] == "error"
    assert after["error"] == "Episode already terminated."
