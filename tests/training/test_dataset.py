"""Verify Step 1 of Phase 5: SFT replay trajectories and leak-free GRPO rows."""

from __future__ import annotations

import json
from pathlib import Path

from trace_rlvr.env.trl_env import LEAK_FIELDS, observation_leaks_answer
from trace_rlvr.training.dataset import export_training_artifacts, prepare_training_data

ROOT = Path(__file__).resolve().parents[2]


def test_prepare_training_data_builds_verified_sft_and_clean_grpo() -> None:
    prepared = prepare_training_data(
        trace_dirs=(
            ROOT / "data" / "sample_traces",
            ROOT / "data" / "inventory_traces",
            ROOT / "data" / "compile_traces",
        ),
        sidecar_dir=ROOT / "data" / "compile_sidecars",
        seeds=(42, 99),
    )

    # All clean_success fixtures across sample, inventory, and compile traces replay cleanly
    assert len(prepared.sft_examples) >= 9
    for example in prepared.sft_examples:
        assert example.reward >= 0.5
        assert example.messages[0]["role"] == "system"
        assert example.messages[1]["role"] == "user"
        assert observation_leaks_answer(example.messages[1]["content"]) is False
        assert any(msg["role"] == "assistant" for msg in example.messages)
        assert any(msg["role"] == "tool" for msg in example.messages)

    # GRPO rows contain zero grading fields
    assert len(prepared.grpo_rows) == len(prepared.grpo_tasks) * 2
    for row in prepared.grpo_rows:
        assert set(row) == {"prompt", "task_id", "seed", "messages"}
        dumped = json.dumps(row)
        for leak in LEAK_FIELDS:
            assert leak not in dumped


def test_export_training_artifacts_writes_files(tmp_path: Path) -> None:
    paths = export_training_artifacts(
        output_dir=tmp_path,
        trace_dirs=(
            ROOT / "data" / "sample_traces",
            ROOT / "data" / "inventory_traces",
            ROOT / "data" / "compile_traces",
        ),
        sidecar_dir=ROOT / "data" / "compile_sidecars",
    )
    assert paths["sft_train"].is_file()
    assert paths["grpo_prompts"].is_file()
    assert paths["grpo_catalog"].is_file()
