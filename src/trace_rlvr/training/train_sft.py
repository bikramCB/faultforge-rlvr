"""Step 2 of Phase 5: Cold-start SFT with assistant-only loss masking."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from trace_rlvr.env.trl_env import ChaosWorkspaceEnv, discover_public_tools
from trace_rlvr.training.dataset import SFTExample, prepare_training_data

DEFAULT_BASE_MODEL = "Qwen/Qwen2.5-Coder-3B-Instruct"
DEFAULT_SFT_DATA = "data/prepared/sft_train.jsonl"
DEFAULT_OUTPUT_DIR = "checkpoints/sft-lora"


def load_sft_examples(path: Path | str = DEFAULT_SFT_DATA) -> list[SFTExample]:
    """Load pre-exported SFT examples or build them directly from fixtures."""
    source = Path(path)
    if not source.is_file():
        return prepare_training_data().sft_examples
    examples: list[SFTExample] = []
    for line in source.read_text(encoding="utf-8").splitlines():
        if line.strip():
            examples.append(SFTExample(**json.loads(line)))
    return examples


def tool_declarations() -> list[dict[str, Any]]:
    """Return OpenAI/HF-style JSON tool schemas for ChaosWorkspaceEnv."""
    return [
        {
            "type": "function",
            "function": {
                "name": "inspect_schema",
                "description": "List table names and CREATE statements for the current database.",
                "parameters": {"type": "object", "properties": {}, "required": []},
            },
        },
        {
            "type": "function",
            "function": {
                "name": "list_rows",
                "description": "Read one page of rows from a table.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "table": {"type": "string", "description": "Bare table name to page through."},
                        "cursor": {"type": "string", "description": "Pagination cursor from previous page."},
                        "limit": {"type": "integer", "description": "Page size.", "default": 2},
                    },
                    "required": ["table"],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "run_sql",
                "description": "Run one SQL statement on this episode's isolated database.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "query": {"type": "string", "description": "A single SQL statement."},
                    },
                    "required": ["query"],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "call_api",
                "description": "Call a mock billing, CRM, or inventory route.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "service": {"type": "string", "enum": ["billing", "crm", "inventory"]},
                        "path": {"type": "string", "description": "Route path, such as /invoices."},
                        "method": {"type": "string", "default": "POST"},
                        "payload": {"type": "object", "description": "JSON object of route fields."},
                    },
                    "required": ["service", "path"],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "submit",
                "description": "End the episode once the database state is updated.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "answer": {"type": "string", "description": "Short final summary."},
                    },
                    "required": ["answer"],
                },
            },
        },
    ]


def tokenize_with_assistant_mask(
    messages: list[dict[str, Any]],
    tokenizer: Any,
    tools: list[dict[str, Any]],
    max_length: int = 2048,
) -> dict[str, list[int]]:
    """Tokenize a multi-turn trajectory and mask all non-assistant tokens with -100."""
    input_ids: list[int] = []
    labels: list[int] = []

    for idx in range(len(messages)):
        prefix_messages = messages[: idx + 1]
        full_ids = tokenizer.apply_chat_template(
            prefix_messages,
            tools=tools,
            tokenize=True,
            add_generation_prompt=False,
        )
        if hasattr(full_ids, "input_ids"):
            full_ids = full_ids.input_ids
        if full_ids and isinstance(full_ids[0], list):
            full_ids = full_ids[0]

        prev_len = len(input_ids)
        new_tokens = list(full_ids[prev_len:])
        input_ids.extend(new_tokens)

        role = messages[idx].get("role")
        if role == "assistant":
            labels.extend(new_tokens)
        else:
            labels.extend([-100] * len(new_tokens))

    input_ids = input_ids[:max_length]
    labels = labels[:max_length]
    attention_mask = [1] * len(input_ids)
    return {
        "input_ids": input_ids,
        "labels": labels,
        "attention_mask": attention_mask,
    }


def validate_sft_batch(examples: list[SFTExample]) -> dict[str, Any]:
    """Run CPU-safe validation on SFT examples and tool schemas."""
    if not examples:
        raise ValueError("No SFT examples found. Run `python -m trace_rlvr.training.dataset` first.")

    declared_names = [tool["function"]["name"] for tool in tool_declarations()]
    env_tools = discover_public_tools(ChaosWorkspaceEnv())
    if set(declared_names) != set(env_tools):
        raise ValueError(f"Tool schema mismatch: {declared_names} vs {env_tools}")

    assistant_turns = 0
    tool_turns = 0
    for ex in examples:
        for msg in ex.messages:
            if msg["role"] == "assistant":
                assistant_turns += 1
                for call in msg.get("tool_calls", []):
                    name = call["function"]["name"]
                    if name not in env_tools:
                        raise ValueError(f"Unknown tool in SFT trace {ex.task_id}: {name}")
            elif msg["role"] == "tool":
                tool_turns += 1

    return {
        "examples": len(examples),
        "assistant_turns": assistant_turns,
        "tool_turns": tool_turns,
        "tools": declared_names,
    }


def run_sft_training(
    *,
    model_name: str = DEFAULT_BASE_MODEL,
    data_path: Path | str = DEFAULT_SFT_DATA,
    output_dir: Path | str = DEFAULT_OUTPUT_DIR,
    epochs: int = 3,
    batch_size: int = 2,
    grad_accum: int = 4,
    learning_rate: float = 2e-4,
    max_length: int = 2048,
    dry_run: bool = False,
) -> dict[str, Any]:
    """Validate SFT data on CPU (--dry-run) or train a LoRA adapter on CUDA."""
    examples = load_sft_examples(data_path)
    summary = validate_sft_batch(examples)
    if dry_run:
        return {"mode": "dry_run", **summary}

    try:
        import torch
        from datasets import Dataset
        from peft import LoraConfig
        from transformers import AutoModelForCausalLM, AutoTokenizer
        from trl import SFTConfig, SFTTrainer
    except ImportError as exc:
        raise RuntimeError(
            "GPU training dependencies are not installed. "
            "Run `uv sync --extra train` on a Linux/CUDA machine, or pass `--dry-run`."
        ) from exc

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    tools = tool_declarations()
    tokenized_rows = [
        tokenize_with_assistant_mask(
            ex.messages,
            tokenizer=tokenizer,
            tools=tools,
            max_length=max_length,
        )
        for ex in examples
    ]
    train_dataset = Dataset.from_list(tokenized_rows)

    use_bf16 = torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        torch_dtype=torch.bfloat16 if use_bf16 else torch.float32,
        device_map="auto" if torch.cuda.is_available() else None,
    )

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

    sft_config = SFTConfig(
        output_dir=str(output_dir),
        num_train_epochs=epochs,
        per_device_train_batch_size=batch_size,
        gradient_accumulation_steps=grad_accum,
        learning_rate=learning_rate,
        logging_steps=1,
        save_strategy="epoch",
        bf16=use_bf16,
        fp16=torch.cuda.is_available() and not use_bf16,
        max_length=max_length,
        report_to="none",
    )

    trainer = SFTTrainer(
        model=model,
        args=sft_config,
        train_dataset=train_dataset,
        processing_class=tokenizer,
        peft_config=peft_config,
    )
    trainer.train()
    trainer.save_model(str(output_dir))
    tokenizer.save_pretrained(str(output_dir))
    return {"mode": "trained", "output_dir": str(output_dir), **summary}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Cold-start SFT warmup for FaultForge RLVR.")
    parser.add_argument("--model-name", default=DEFAULT_BASE_MODEL)
    parser.add_argument("--data-path", default=DEFAULT_SFT_DATA)
    parser.add_argument("--output-dir", default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--grad-accum", type=int, default=4)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--max-length", type=int, default=2048)
    parser.add_argument("--dry-run", action="store_true", help="Validate data and tool schemas on CPU")
    args = parser.parse_args(argv)
    result = run_sft_training(
        model_name=args.model_name,
        data_path=args.data_path,
        output_dir=args.output_dir,
        epochs=args.epochs,
        batch_size=args.batch_size,
        grad_accum=args.grad_accum,
        learning_rate=args.lr,
        max_length=args.max_length,
        dry_run=args.dry_run,
    )
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
