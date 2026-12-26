"""Step 1 of Phase 5: Build SFT replay trajectories and GRPO task rows."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field

from trace_rlvr.compiler.compile_sandbox import (
    DEFAULT_SEED,
    CompileError,
    CompiledEpisode,
    compile_trace,
)
from trace_rlvr.compiler.runner import EpisodeRunner
from trace_rlvr.env.tasks import SandboxTask
from trace_rlvr.env.trl_env import (
    PUBLIC_TOOLS,
    format_tool_result,
    observation_leaks_answer,
    public_rollout_row,
)

DEFAULT_TRACE_DIRS: tuple[str, ...] = (
    "data/sample_traces",
    "data/inventory_traces",
    "data/compile_traces",
)
DEFAULT_SIDECAR_DIR = "data/compile_sidecars"

SYSTEM_PROMPT = (
    "You are a database and API recovery agent. Solve the user's task inside an "
    "isolated SQLite sandbox using only the provided tools: "
    f"{', '.join(PUBLIC_TOOLS)}. "
    "When a SQL query or API call fails (such as schema drift, HTTP 422, HTTP 429, "
    "or HTTP 409 stale cursor), inspect the schema or error payload, recover safely "
    "without modifying unrelated rows or protected tables, and call submit when done."
)


class SFTExample(BaseModel):
    """One verified multi-turn trajectory formatted for chat SFT."""

    task_id: str
    domain: str
    fault_type: str
    seed: int
    reward: float
    messages: list[dict[str, Any]] = Field(default_factory=list)


class PreparedTrainingData(BaseModel):
    """Container holding both SFT trajectories and leak-free GRPO tasks."""

    sft_examples: list[SFTExample]
    grpo_tasks: list[SandboxTask]
    grpo_rows: list[dict[str, Any]]


def _project_root() -> Path:
    return Path(__file__).resolve().parents[3]


def _resolve_path(path: Path | str) -> Path:
    candidate = Path(path)
    if candidate.is_absolute():
        return candidate
    cwd_candidate = Path.cwd() / candidate
    if cwd_candidate.exists():
        return cwd_candidate
    return _project_root() / candidate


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


def load_compiled_corpus(
    trace_dirs: tuple[Path | str, ...] | list[Path | str] = DEFAULT_TRACE_DIRS,
    sidecar_dir: Path | str | None = DEFAULT_SIDECAR_DIR,
    seed: int | None = None,
) -> list[CompiledEpisode]:
    """Compile every JSONL fixture across the configured directories."""
    episodes: list[CompiledEpisode] = []
    sidecars = _resolve_path(sidecar_dir) if sidecar_dir is not None else None
    for raw_dir in trace_dirs:
        directory = _resolve_path(raw_dir)
        if not directory.is_dir():
            continue
        for path in sorted(directory.glob("*.jsonl")):
            if " - Copy" in path.name:
                continue
            for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
                if not line.strip():
                    continue
                try:
                    record = json.loads(line)
                except json.JSONDecodeError as exc:
                    raise CompileError(f"{path} line {line_number}: invalid JSON: {exc.msg}") from exc
                if not isinstance(record, dict):
                    raise CompileError(f"{path} line {line_number}: Trace record must be a JSON object.")
                sidecar = _sidecar_for(record, sidecars)
                try:
                    episodes.append(
                        compile_trace(
                            record,
                            sidecar=sidecar,
                            seed=seed,
                            source=f"{path}:{line_number}",
                        )
                    )
                except CompileError as exc:
                    if "harness_infra" in str(exc):
                        continue
                    raise CompileError(f"{path} line {line_number}: {exc}") from exc
    return episodes


def replay_to_sft_example(episode: CompiledEpisode) -> SFTExample | None:
    """Replay a compiled episode and return chat messages if it solves cleanly."""
    if episode.source_bucket != "clean_success" or not episode.replay_steps:
        return None

    runner = EpisodeRunner(episode)
    try:
        runner.reset()
        env_obs = (
            f"\nTask {episode.task.task_id}. Domain {episode.task.domain}. "
            f"Max turns {episode.task.max_turns}. "
            "Use inspect_schema, list_rows, run_sql, call_api, and submit."
        )
        user_content = f"{episode.task.prompt}{env_obs}"
        if observation_leaks_answer(user_content):
            raise ValueError(f"Leak detected in SFT user prompt for {episode.task.task_id}")

        messages: list[dict[str, Any]] = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_content},
        ]

        for turn_idx, step in enumerate(episode.replay_steps, start=1):
            call_id = f"call_{episode.task.task_id}_{turn_idx}"
            messages.append(
                {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [
                        {
                            "id": call_id,
                            "type": "function",
                            "function": {
                                "name": step.tool,
                                "arguments": json.dumps(step.args, ensure_ascii=True),
                            },
                        }
                    ],
                }
            )
            raw_result = runner.step(step.tool, step.args)
            formatted_result = format_tool_result(raw_result)
            messages.append(
                {
                    "role": "tool",
                    "tool_call_id": call_id,
                    "name": step.tool,
                    "content": formatted_result,
                }
            )

        verdict = runner.grade()
        if not verdict.solved or verdict.reward is None or verdict.reward <= 0.0:
            return None

        return SFTExample(
            task_id=episode.task.task_id,
            domain=episode.task.domain,
            fault_type=episode.task.chaos.fault_type,
            seed=episode.seed,
            reward=verdict.reward,
            messages=messages,
        )
    finally:
        runner.close()


def prepare_training_data(
    trace_dirs: tuple[Path | str, ...] | list[Path | str] = DEFAULT_TRACE_DIRS,
    sidecar_dir: Path | str | None = DEFAULT_SIDECAR_DIR,
    seeds: tuple[int, ...] = (DEFAULT_SEED,),
) -> PreparedTrainingData:
    """Build verified SFT chat examples and deduplicated GRPO rollout rows."""
    episodes = load_compiled_corpus(trace_dirs=trace_dirs, sidecar_dir=sidecar_dir)

    sft_examples: list[SFTExample] = []
    seen_sft_ids: set[str] = set()
    tasks_by_id: dict[str, SandboxTask] = {}

    for episode in episodes:
        tasks_by_id[episode.task.task_id] = episode.task
        if episode.task.task_id in seen_sft_ids:
            continue
        example = replay_to_sft_example(episode)
        if example is not None:
            sft_examples.append(example)
            seen_sft_ids.add(episode.task.task_id)

    grpo_tasks = [tasks_by_id[tid] for tid in sorted(tasks_by_id)]
    grpo_rows: list[dict[str, Any]] = []
    for seed in seeds:
        for task in grpo_tasks:
            row = public_rollout_row(task, seed=seed)
            row["messages"] = [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": task.prompt},
            ]
            grpo_rows.append(row)

    return PreparedTrainingData(
        sft_examples=sft_examples,
        grpo_tasks=grpo_tasks,
        grpo_rows=grpo_rows,
    )


def export_training_artifacts(
    output_dir: Path | str = "data/prepared",
    trace_dirs: tuple[Path | str, ...] | list[Path | str] = DEFAULT_TRACE_DIRS,
    sidecar_dir: Path | str | None = DEFAULT_SIDECAR_DIR,
    seeds: tuple[int, ...] = (DEFAULT_SEED,),
) -> dict[str, Path]:
    """Write SFT JSONL, GRPO rollout JSONL, and private task catalog JSON to disk."""
    out = Path(output_dir)
    if not out.is_absolute():
        out = Path.cwd() / out
    out.mkdir(parents=True, exist_ok=True)
    prepared = prepare_training_data(
        trace_dirs=trace_dirs,
        sidecar_dir=sidecar_dir,
        seeds=seeds,
    )

    sft_path = out / "sft_train.jsonl"
    sft_lines = [json.dumps(ex.model_dump(), ensure_ascii=True) for ex in prepared.sft_examples]
    sft_path.write_text("\n".join(sft_lines) + ("\n" if sft_lines else ""), encoding="utf-8")

    grpo_path = out / "grpo_prompts.jsonl"
    grpo_lines = [json.dumps(row, ensure_ascii=True) for row in prepared.grpo_rows]
    grpo_path.write_text("\n".join(grpo_lines) + ("\n" if grpo_lines else ""), encoding="utf-8")

    catalog_path = out / "grpo_task_catalog.json"
    catalog_payload = []
    for task in prepared.grpo_tasks:
        dumped = task.model_dump()
        dumped["expected_rows"] = [list(r) for r in task.expected_rows]
        catalog_payload.append(dumped)
    catalog_path.write_text(json.dumps(catalog_payload, indent=2) + "\n", encoding="utf-8")

    return {
        "sft_train": sft_path,
        "grpo_prompts": grpo_path,
        "grpo_catalog": catalog_path,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Prepare SFT and GRPO datasets from audited traces.")
    parser.add_argument("--output-dir", default="data/prepared", help="Directory for output JSON/JSONL files")
    parser.add_argument("--seeds", type=int, nargs="+", default=[DEFAULT_SEED], help="Rollout seeds for GRPO")
    args = parser.parse_args(argv)

    paths = export_training_artifacts(output_dir=args.output_dir, seeds=tuple(args.seeds))
    prepared = prepare_training_data(seeds=tuple(args.seeds))
    print(f"SFT verified trajectories : {len(prepared.sft_examples)} -> {paths['sft_train']}")
    print(f"GRPO unique tasks         : {len(prepared.grpo_tasks)} -> {paths['grpo_catalog']}")
    print(f"GRPO rollout rows         : {len(prepared.grpo_rows)} -> {paths['grpo_prompts']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
