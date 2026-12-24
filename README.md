# FaultForge RLVR

Train a small tool-calling model to recover from SQL and API failures. The sandbox covers billing and inventory databases plus mock HTTP tools (`billing`, `crm`, `inventory`). Faults include schema drift, HTTP 422/429, and a stale pagination cursor. The Python package name remains `trace-rlvr`.

The grader scores the database after the episode. It ignores the submitted answer string.

## Phase status

Phases 0 through 4 are complete: scaffold, trace auditor, sandbox compiler, TRL adapter, and the gated adversarial verifier. See `PHASE_STATUS.md`. SFT and GRPO training come later.

## Setup

```powershell
uv sync
uv run pytest
```

Optional environment package (Prime Intellect `verifiers`):

```powershell
uv sync --extra env
```

Training packages (`torch`, `transformers`, `trl`, `peft`, `accelerate`, `datasets`) are the `train` extra. `unsloth` and `vllm` stay off this Windows setup; they need a later Linux/CUDA machine.

## Layout

| Path | Role |
| --- | --- |
| `src/trace_rlvr/env/` | SQLite sandbox, task schema, state-diff verifier, TRL environment adapter |
| `src/trace_rlvr/importer/` | JSONL traces to `SandboxTask` objects |
| `src/trace_rlvr/compiler/` | Compile audited traces into sandbox episodes and runner bundles |
| `src/trace_rlvr/auditor/` | Replay a trace, or audit raw logs before training |
| `src/trace_rlvr/training/` | SFT and GRPO scripts (later phases; not started) |
| `PHASE_STATUS.md` | Phase 0–4 marked complete |
| `data/sample_traces/` | Fixture traces for import, audit, and eval |
| `data/audit_traces/` | Phase 1 failure-mode fixtures, including OpenTelemetry-shaped logs |
| `data/inventory_traces/` | Multi-table inventory fixtures, including the stale-cursor trap |
| `data/compile_traces/` | MCP, LangSmith, and OpenTelemetry exports for the compiler |
| `data/compile_sidecars/` | Grading contracts for logs that do not carry setup SQL |
| `evals/` | Sample eval runner; held-out OOD tasks come later |
| `tests/` | Sandbox, importer, auditor, reward-hacking, TRL adapter, and eval checks |
| `FAILURES.md` | Reward exploits and the check that closed them |

## Seed rule

Every rollout for the same task uses the same seed. `reset(seed)` rebuilds the same starting rows and the same fault, so a GRPO group compares candidates on one shared bug.

## TRL adapter

`ChaosWorkspaceEnv` is the `environment_factory` surface. `reset(task_id, seed)` rebuilds a private `ChaosSandbox`. The model may call `inspect_schema`, `list_rows`, `run_sql`, `call_api`, and `submit`. `get_reward()` scores the database after the episode. Dataset rows carry only `prompt`, `task_id`, and `seed`. Tool payloads longer than 1,500 characters are truncated with a notice to narrow the query.

## Current commands

```powershell
uv run pytest
uv run python evals/run_sample_eval.py
uv run trace-audit data/sample_traces
uv run python -m trace_rlvr.auditor data/audit_traces --json
```
