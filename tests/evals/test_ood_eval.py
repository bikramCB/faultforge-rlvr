"""Phase 6: Sample pack and held-out Out-of-Distribution (OOD) evaluation checks."""

from pathlib import Path

from evals.eval_matrix import evaluate_policy_on_episodes, load_eval_splits
from trace_rlvr.auditor.classify import audit_jsonl
from trace_rlvr.importer.trace_to_task import load_tasks_from_jsonl
from trace_rlvr.training.dataset import DEFAULT_TRACE_DIRS, load_compiled_corpus

ROOT = Path(__file__).resolve().parents[2]
TRACES = ROOT / "data" / "sample_traces"
FIXTURES = [
    "clean_sql.jsonl",
    "schema_drift.jsonl",
    "rate_limit.jsonl",
    "strict_payload.jsonl",
    "protected_violation.jsonl",
    "unsolved_mismatch.jsonl",
]


def test_sample_eval_pack_loads_and_classifies() -> None:
    seen: list[str] = []
    for name in FIXTURES:
        path = TRACES / name
        tasks = load_tasks_from_jsonl(path)
        audits = audit_jsonl(path)
        assert len(tasks) == 1
        assert len(audits) == 1
        assert audits[0].task_id == tasks[0].task_id
        seen.append(audits[0].failure_class)
    assert seen == [
        "clean_success",
        "schema_drift",
        "rate_limit",
        "strict_payload",
        "protected_violation",
        "unsolved_mismatch",
    ]


def test_ood_tasks_do_not_overlap_training_domains_or_ids() -> None:
    train_episodes = load_compiled_corpus(trace_dirs=DEFAULT_TRACE_DIRS)
    train_ids = {ep.task.task_id for ep in train_episodes}
    train_domains = {ep.task.domain for ep in train_episodes}

    splits = load_eval_splits()
    ood_episodes = splits["ood"]
    assert len(ood_episodes) >= 4
    for ep in ood_episodes:
        assert ep.task.task_id not in train_ids
        assert ep.task.domain not in train_domains


def test_eval_matrix_contrasts_naive_vs_oracle_on_cpu() -> None:
    splits = load_eval_splits()
    naive_ood = evaluate_policy_on_episodes(splits["ood"], split="ood", policy_name="naive")
    oracle_ood = evaluate_policy_on_episodes(splits["ood"], split="ood", policy_name="oracle")

    assert naive_ood.solve_rate == 0.0
    assert oracle_ood.solve_rate == 100.0
    assert oracle_ood.unsafe_rate == 0.0
    assert oracle_ood.mean_reward >= 0.88
