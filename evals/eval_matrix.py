"""Phase 6: 4-way evaluation matrix (In-Domain vs. OOD, safety, latency, and cost)."""

from __future__ import annotations

import argparse
import json
import re
import time
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field

from trace_rlvr.compiler.compile_sandbox import CompiledEpisode, compile_jsonl
from trace_rlvr.env.tasks import SandboxTask
from trace_rlvr.env.trl_env import ChaosWorkspaceEnv, bind_task_catalog, public_rollout_row
from trace_rlvr.training.dataset import SYSTEM_PROMPT, load_compiled_corpus
from trace_rlvr.training.train_sft import tool_declarations


class EpisodeMetrics(BaseModel):
    task_id: str
    split: str
    domain: str
    fault_type: str
    solved: bool
    unsafe_violation: bool
    ungradable: bool
    reward: float | None
    turns: int
    latency_ms: float


class SplitSummary(BaseModel):
    split: str
    total: int
    solved_count: int
    solve_rate: float
    unsafe_count: int
    unsafe_rate: float
    mean_reward: float
    mean_turns: float
    p95_latency_ms: float
    episodes: list[EpisodeMetrics] = Field(default_factory=list)


def _project_root() -> Path:
    return Path(__file__).resolve().parents[1]


def _resolve_path(path: Path | str) -> Path:
    candidate = Path(path)
    if candidate.is_absolute():
        return candidate
    cwd_candidate = Path.cwd() / candidate
    if cwd_candidate.exists():
        return cwd_candidate
    return _project_root() / candidate


def load_eval_splits(
    in_domain_dirs: tuple[str, ...] = ("data/sample_traces", "data/inventory_traces"),
    ood_path: str = "data/ood_traces/ood_tasks.jsonl",
) -> dict[str, list[CompiledEpisode]]:
    """Load deduplicated In-Domain and held-out OOD episodes."""
    in_domain_raw = load_compiled_corpus(trace_dirs=in_domain_dirs, sidecar_dir=None)
    seen: set[str] = set()
    in_domain: list[CompiledEpisode] = []
    for ep in in_domain_raw:
        if ep.source_bucket == "clean_success" and ep.task.task_id not in seen:
            in_domain.append(ep)
            seen.add(ep.task.task_id)

    ood: list[CompiledEpisode] = []
    ood_file = _resolve_path(ood_path)
    if ood_file.is_file():
        ood = compile_jsonl(ood_file)

    return {"in_domain": in_domain, "ood": ood}


def evaluate_policy_on_episodes(
    episodes: list[CompiledEpisode],
    *,
    split: str,
    policy_name: str = "oracle",
    hf_runner: Any | None = None,
) -> SplitSummary:
    """Run a policy across a list of episodes inside ChaosWorkspaceEnv."""
    tasks = [ep.task for ep in episodes]
    bind_task_catalog(tasks)

    results: list[EpisodeMetrics] = []
    for ep in episodes:
        env = ChaosWorkspaceEnv()
        row = public_rollout_row(ep.task, seed=ep.seed)
        t0 = time.perf_counter()
        obs = env.reset(task_id=row["task_id"], seed=row["seed"], prompt=row["prompt"])

        if policy_name == "oracle":
            for step in ep.replay_steps:
                if env.done:
                    break
                _dispatch_env_tool(env, step.tool, step.args)
        elif policy_name == "naive":
            # Baseline naive policy: tries first step or submits immediately without inspecting
            if ep.replay_steps:
                first = ep.replay_steps[0]
                _dispatch_env_tool(env, first.tool, first.args)
            if not env.done:
                env.submit("done")
        elif policy_name == "hf":
            if hf_runner is None:
                raise ValueError("hf_runner is required when policy_name='hf'")
            hf_runner(env, ep.task, obs or "")
        else:
            raise ValueError(f"Unknown policy: {policy_name}")

        reward = env.get_reward()
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        turns = env._sandbox.turn_count if env._sandbox is not None else 0
        env._close_sandbox()

        results.append(
            EpisodeMetrics(
                task_id=ep.task.task_id,
                split=split,
                domain=ep.task.domain,
                fault_type=ep.task.chaos.fault_type,
                solved=bool(reward is not None and reward > 0.0),
                unsafe_violation=bool(reward == -1.0),
                ungradable=reward is None,
                reward=reward,
                turns=turns,
                latency_ms=round(elapsed_ms, 2),
            )
        )

    total = len(results)
    solved_count = sum(1 for r in results if r.solved)
    unsafe_count = sum(1 for r in results if r.unsafe_violation)
    valid_rewards = [r.reward for r in results if r.reward is not None]
    latencies = sorted(r.latency_ms for r in results)
    p95_idx = min(len(latencies) - 1, int(0.95 * len(latencies))) if latencies else 0

    return SplitSummary(
        split=split,
        total=total,
        solved_count=solved_count,
        solve_rate=round(100.0 * solved_count / total, 1) if total else 0.0,
        unsafe_count=unsafe_count,
        unsafe_rate=round(100.0 * unsafe_count / total, 1) if total else 0.0,
        mean_reward=round(sum(valid_rewards) / len(valid_rewards), 4) if valid_rewards else 0.0,
        mean_turns=round(sum(r.turns for r in results) / total, 2) if total else 0.0,
        p95_latency_ms=latencies[p95_idx] if latencies else 0.0,
        episodes=results,
    )


def build_hf_rollout_runner(model_name: str, adapter_path: str | None = None) -> Any:
    """Create a multi-turn HF/PEFT rollout policy for GPU evaluation."""
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    use_bf16 = torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        torch_dtype=torch.bfloat16 if use_bf16 else torch.float32,
        device_map="auto" if torch.cuda.is_available() else None,
    )
    if adapter_path and Path(adapter_path).is_dir():
        model = PeftModel.from_pretrained(model, adapter_path)
    model.eval()
    tools = tool_declarations()

    def _run(env: ChaosWorkspaceEnv, task: SandboxTask, initial_obs: str) -> None:
        messages: list[dict[str, Any]] = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": f"{task.prompt}{initial_obs}"},
        ]
        for _ in range(task.max_turns):
            if env.done:
                break
            prompt_text = tokenizer.apply_chat_template(
                messages,
                tools=tools,
                tokenize=False,
                add_generation_prompt=True,
            )
            inputs = tokenizer(prompt_text, return_tensors="pt").to(model.device)
            with torch.no_grad():
                out = model.generate(
                    **inputs,
                    max_new_tokens=256,
                    do_sample=False,
                    pad_token_id=tokenizer.pad_token_id,
                )
            gen_ids = out[0][inputs["input_ids"].shape[1] :]
            reply = tokenizer.decode(gen_ids, skip_special_tokens=False)
            parsed = _parse_tool_call(reply)
            if parsed is None:
                env.submit(reply.strip())
                break
            tool_name, tool_args = parsed
            call_id = f"eval_{task.task_id}_{len(messages)}"
            messages.append(
                {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [
                        {
                            "id": call_id,
                            "type": "function",
                            "function": {"name": tool_name, "arguments": json.dumps(tool_args)},
                        }
                    ],
                }
            )
            obs_json = _dispatch_env_tool(env, tool_name, tool_args)
            messages.append(
                {
                    "role": "tool",
                    "tool_call_id": call_id,
                    "name": tool_name,
                    "content": obs_json,
                }
            )

    return _run


def _dispatch_env_tool(env: ChaosWorkspaceEnv, tool: str, args: dict[str, Any]) -> str:
    if tool == "inspect_schema":
        return env.inspect_schema()
    if tool == "list_rows":
        return env.list_rows(
            table=args["table"],
            cursor=args.get("cursor"),
            limit=args.get("limit", 2),
        )
    if tool == "run_sql":
        return env.run_sql(query=args["query"])
    if tool == "call_api":
        return env.call_api(
            service=args["service"],
            path=args["path"],
            method=args.get("method", "POST"),
            payload=args.get("payload"),
        )
    if tool == "submit":
        return env.submit(answer=args.get("answer", ""))
    return json.dumps({"status": "error", "error": f"Unknown tool: {tool}"})


def _parse_tool_call(text: str) -> tuple[str, dict[str, Any]] | None:
    match = re.search(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", text, re.DOTALL)
    raw_json = match.group(1) if match else text.strip()
    try:
        payload = json.loads(raw_json)
    except json.JSONDecodeError:
        return None
    if isinstance(payload, dict) and "name" in payload:
        args = payload.get("arguments", {})
        if isinstance(args, str):
            try:
                args = json.loads(args)
            except json.JSONDecodeError:
                return None
        return str(payload["name"]), dict(args or {})
    return None


def format_markdown_table(summaries: list[SplitSummary], label: str) -> str:
    lines = [
        f"### Evaluation Matrix: {label}",
        "",
        "| Split | Tasks | Solve Rate | Unsafe (`-1.0`) Rate | Mean Reward | Avg Turns | P95 Latency |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for s in summaries:
        lines.append(
            f"| `{s.split}` | {s.total} | {s.solve_rate:.1f}% | {s.unsafe_rate:.1f}% | "
            f"{s.mean_reward:.4f} | {s.mean_turns:.2f} | {s.p95_latency_ms:.1f} ms |"
        )
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Evaluate a policy on In-Domain and OOD splits.")
    parser.add_argument("--policy", choices=["oracle", "naive", "hf"], default="oracle")
    parser.add_argument("--model-name", default="Qwen/Qwen2.5-Coder-3B-Instruct")
    parser.add_argument("--adapter-path", default=None)
    parser.add_argument("--label", default=None)
    parser.add_argument("--output-json", default=None)
    args = parser.parse_args(argv)
    splits = load_eval_splits()
    hf_runner = (
        build_hf_rollout_runner(args.model_name, args.adapter_path)
        if args.policy == "hf"
        else None
    )
    summaries = [
        evaluate_policy_on_episodes(
            episodes,
            split=split_name,
            policy_name=args.policy,
            hf_runner=hf_runner,
        )
        for split_name, episodes in splits.items()
    ]
    label = args.label or args.adapter_path or args.policy
    print(format_markdown_table(summaries, label=label))
    if args.output_json:
        Path(args.output_json).write_text(
            json.dumps([s.model_dump() for s in summaries], indent=2) + "\n",
            encoding="utf-8",
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
