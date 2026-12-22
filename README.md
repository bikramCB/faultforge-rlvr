# FaultForge RLVR

Train a small tool-calling model to recover from SQL and API failures. The v1 domain is one isolated SQLite billing database plus two mock HTTP tools (`billing`, `crm`). Faults in v1 are schema drift and HTTP 422/429. The Python package name remains `trace-rlvr`.

The grader scores the database after the episode. It ignores the submitted answer string.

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
| `src/trace_rlvr/env/` | SQLite sandbox, task schema, state-diff verifier |
| `src/trace_rlvr/importer/` | JSONL traces to `SandboxTask` objects |
| `src/trace_rlvr/auditor/` | Replay a trace and classify the fault or outcome |
| `src/trace_rlvr/training/` | SFT and GRPO scripts (not written yet) |
| `data/sample_traces/` | Fixture traces for import, audit, and eval |
| `evals/` | Sample eval runner; held-out OOD tasks come later |
| `tests/` | Sandbox, importer, auditor, reward-hacking, and eval checks |
| `FAILURES.md` | Reward exploits and the check that closed them |

## Seed rule

Every rollout for the same task uses the same seed. `reset(seed)` rebuilds the same starting rows and the same fault, so a GRPO group compares candidates on one shared bug.

## Current commands

```powershell
uv run pytest
uv run python evals/run_sample_eval.py
```
