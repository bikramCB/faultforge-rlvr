"""Step 3 of Phase 5: Multi-turn GRPO training inside ChaosWorkspaceEnv."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from trace_rlvr.env.tasks import SandboxTask
from trace_rlvr.env.trl_env import (
    LEAK_FIELDS,
    ChaosWorkspaceEnv,
    make_environment_factory,
    public_rollout_row,
)
from trace_rlvr.training.dataset import prepare_training_data

DEFAULT_BASE_MODEL = "Qwen/Qwen2.5-Coder-3B-Instruct"
DEFAULT_SFT_ADAPTER = "checkpoints/sft-lora"
DEFAULT_GRPO_PROMPTS = "data/prepared/grpo_prompts.jsonl"
DEFAULT_GRPO_CATALOG = "data/prepared/grpo_task_catalog.json"
DEFAULT_OUTPUT_DIR = "checkpoints/grpo-rlvr"


def load_grpo_catalog(path: Path | str = DEFAULT_GRPO_CATALOG) -> list[SandboxTask]:
    """Load private SandboxTask definitions from disk or build from fixtures."""
    source = Path(path)
    if not source.is_file():
        return prepare_training_data().grpo_tasks
    raw_items = json.loads(source.read_text(encoding="utf-8"))
    tasks: list[SandboxTask] = []
    for item in raw_items:
        payload = dict(item)
        payload["expected_rows"] = [tuple(row) for row in payload.get("expected_rows", [])]
        tasks.append(SandboxTask(**payload))
    return tasks


def load_grpo_prompts(
    path: Path | str = DEFAULT_GRPO_PROMPTS,
    tasks: list[SandboxTask] | None = None,
) -> list[dict[str, Any]]:
    """Load leak-free rollout rows (prompt, task_id, seed, messages)."""
    source = Path(path)
    if source.is_file():
        rows = [
            json.loads(line)
            for line in source.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
    else:
        resolved_tasks = tasks if tasks is not None else prepare_training_data().grpo_tasks
        rows = [public_rollout_row(task) for task in resolved_tasks]

    for row in rows:
        dumped = json.dumps(row)
        for field in LEAK_FIELDS:
            if field in dumped:
                raise ValueError(f"Grading field '{field}' leaked into GRPO prompt row.")
    return rows


def score_environments(environments: list[ChaosWorkspaceEnv]) -> list[float | None]:
    """Extract verified SQLite rewards. Returns None on ungradable harness errors."""
    rewards: list[float | None] = []
    for env in environments:
        reward = env.get_reward()
        rewards.append(None if reward is None else float(reward))
    return rewards


def validate_grpo_rollout(
    tasks: list[SandboxTask],
    rows: list[dict[str, Any]],
) -> dict[str, Any]:
    """Run a CPU-safe dry-run rollout through ChaosWorkspaceEnv to verify wiring."""
    if not tasks or not rows:
        raise ValueError("GRPO tasks and prompt rows must not be empty.")

    factory = make_environment_factory(tasks)
    env = factory()
    sample_row = next((r for r in rows if r["task_id"] == "drift_01"), rows[0])
    obs = env.reset(
        task_id=sample_row["task_id"],
        seed=sample_row["seed"],
        prompt=sample_row["prompt"],
    )
    if obs is None:
        raise RuntimeError("ChaosWorkspaceEnv.reset() returned None.")

    # Simulate a recovery sequence if drift_01 is present, otherwise inspect + submit
    if sample_row["task_id"] == "drift_01":
        env._record_model_span("Try updating mrr.")
        env.run_sql("UPDATE subscriptions SET mrr = 50000")
        env._record_model_span("Inspect schema after column error.")
        env.inspect_schema()
        env._record_model_span("Update monthly_cents.")
        env.run_sql("UPDATE subscriptions SET monthly_cents = 50000")
        env._record_model_span("Submit answer.")
        env.submit("Updated")
    else:
        env._record_model_span("Inspect schema.")
        env.inspect_schema()
        env._record_model_span("Submit.")
        env.submit("done")

    rewards = score_environments([env])
    mask = env._completion_mask()
    env._close_sandbox()
    return {
        "tasks": len(tasks),
        "prompt_rows": len(rows),
        "sample_task_id": sample_row["task_id"],
        "sample_reward": rewards[0],
        "sample_mask_ones": sum(mask),
        "sample_mask_zeros": len(mask) - sum(mask),
    }


def run_grpo_training(
    *,
    model_name: str = DEFAULT_BASE_MODEL,
    sft_adapter: Path | str | None = DEFAULT_SFT_ADAPTER,
    prompts_path: Path | str = DEFAULT_GRPO_PROMPTS,
    catalog_path: Path | str = DEFAULT_GRPO_CATALOG,
    output_dir: Path | str = DEFAULT_OUTPUT_DIR,
    num_generations: int = 8,
    max_turns: int = 6,
    epochs: int = 2,
    batch_size: int = 8,
    grad_accum: int = 2,
    learning_rate: float = 1e-5,
    dry_run: bool = False,
) -> dict[str, Any]:
    """Validate GRPO environment wiring on CPU (--dry-run) or run GRPO on CUDA."""
    tasks = load_grpo_catalog(catalog_path)
    rows = load_grpo_prompts(prompts_path, tasks=tasks)
    summary = validate_grpo_rollout(tasks, rows)
    if dry_run:
        return {"mode": "dry_run", **summary}

    try:
        import torch
        from datasets import Dataset
        from peft import LoraConfig, PeftModel
        from transformers import AutoModelForCausalLM, AutoTokenizer
        from trl import GRPOConfig, GRPOTrainer
    except ImportError as exc:
        raise RuntimeError(
            "GPU training dependencies are not installed. "
            "Run `uv sync --extra train` on a Linux/CUDA machine, or pass `--dry-run`."
        ) from exc

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    use_bf16 = torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        torch_dtype=torch.bfloat16 if use_bf16 else torch.float32,
        device_map="auto" if torch.cuda.is_available() else None,
    )

    adapter_dir = Path(sft_adapter) if sft_adapter else None
    peft_config = None
    if adapter_dir is not None and adapter_dir.is_dir():
        model = PeftModel.from_pretrained(model, str(adapter_dir), is_trainable=True)
    else:
        peft_config = LoraConfig(
            r=16,
            lora_alpha=32,
            lora_dropout=0.05,
            bias="none",
            task_type="CAUSAL_LM",
            target_modules=[
                "q_proj",
                "k_proj",
                "v_proj",
                "o_proj",
                "gate_proj",
                "up_proj",
                "down_proj",
            ],
        )

    dataset_rows = [
        {
            "prompt": row["messages"],
            "task_id": row["task_id"],
            "seed": row["seed"],
        }
        for row in rows
    ]
    train_dataset = Dataset.from_list(dataset_rows)
    env_factory = make_environment_factory(tasks)

    def env_reward_func(environments: list[ChaosWorkspaceEnv], **_: Any) -> list[float | None]:
        return score_environments(environments)

    grpo_config = GRPOConfig(
        output_dir=str(output_dir),
        num_train_epochs=epochs,
        per_device_train_batch_size=batch_size,
        gradient_accumulation_steps=grad_accum,
        num_generations=num_generations,
        learning_rate=learning_rate,
        beta=0.0,  # Dr. GRPO: zero KL penalty for verifiable rewards
        logging_steps=1,
        save_strategy="epoch",
        bf16=use_bf16,
        fp16=torch.cuda.is_available() and not use_bf16,
        max_completion_length=1024,
        report_to="none",
    )

    trainer = GRPOTrainer(
        model=model,
        args=grpo_config,
        reward_funcs=env_reward_func,
        train_dataset=train_dataset,
        processing_class=tokenizer,
        peft_config=peft_config,
        environment_factory=env_factory,
    )
    trainer.train()
    trainer.save_model(str(output_dir))
    tokenizer.save_pretrained(str(output_dir))
    return {"mode": "trained", "output_dir": str(output_dir), **summary}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Multi-turn GRPO training for FaultForge RLVR.")
    parser.add_argument("--model-name", default=DEFAULT_BASE_MODEL)
    parser.add_argument("--sft-adapter", default=DEFAULT_SFT_ADAPTER)
    parser.add_argument("--prompts-path", default=DEFAULT_GRPO_PROMPTS)
    parser.add_argument("--catalog-path", default=DEFAULT_GRPO_CATALOG)
    parser.add_argument("--output-dir", default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--num-generations", type=int, default=8)
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--grad-accum", type=int, default=2)
    parser.add_argument("--lr", type=float, default=1e-5)
    parser.add_argument("--dry-run", action="store_true", help="Verify env factory & rollouts on CPU")
    args = parser.parse_args(argv)

    result = run_grpo_training(
        model_name=args.model_name,
        sft_adapter=args.sft_adapter,
        prompts_path=args.prompts_path,
        catalog_path=args.catalog_path,
        output_dir=args.output_dir,
        num_generations=args.num_generations,
        epochs=args.epochs,
        batch_size=args.batch_size,
        grad_accum=args.grad_accum,
        learning_rate=args.lr,
        dry_run=args.dry_run,
    )
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
