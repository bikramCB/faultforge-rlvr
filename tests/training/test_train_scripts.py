"""CPU dry-run tests for train_sft.py and train_grpo.py."""

from __future__ import annotations

from trace_rlvr.training.train_grpo import run_grpo_training
from trace_rlvr.training.train_sft import run_sft_training


def test_sft_dry_run_validates_prepared_data() -> None:
    result = run_sft_training(dry_run=True)
    assert result["mode"] == "dry_run"
    assert result["examples"] >= 9
    assert result["assistant_turns"] > 0


def test_grpo_dry_run_validates_env_rollout() -> None:
    result = run_grpo_training(dry_run=True)
    assert result["mode"] == "dry_run"
    assert result["tasks"] >= 12
    assert result["sample_task_id"] == "drift_01"
    assert result["sample_reward"] == 0.91
