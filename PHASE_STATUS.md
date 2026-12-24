# Phase status

Date: 2026-12-24

| Phase | Name | Status |
| --- | --- | --- |
| 0 | Project scaffold, uv, layout, git | Complete |
| 1 | Pre-training trace auditor | Complete |
| 2 | Trace-to-sandbox compiler | Complete |
| 3 | TRL `environment_factory` adapter | Complete |
| 4 | Gated verifier and adversarial suite | Complete |
| 5+ | SFT / GRPO training | Not started |

Phases 0 through 4 are implemented in this repo. `uv run pytest` is the current check for that work.

Training scripts in `src/trace_rlvr/training/` stay empty until the later training phases.
