"""Play one compiled episode and export a runner bundle.

The bundle is the hand-off format for a later OpenEnv or verifiers wrapper:
prompt, tool names, max turns, seed, and the compiled JSON. reset/step/grade
already run against ChaosSandbox.
"""

from __future__ import annotations

from typing import Any

from trace_rlvr.compiler.compile_sandbox import CompiledEpisode, dump_episode
from trace_rlvr.env.sandbox import ChaosSandbox
from trace_rlvr.env.verifier import VerificationResult, verify_episode

SANDBOX_TOOLS: tuple[str, ...] = (
    "inspect_schema",
    "list_rows",
    "run_sql",
    "call_api",
    "submit",
)


class EpisodeRunner:
    """One isolated rollout of a compiled episode."""

    def __init__(self, episode: CompiledEpisode):
        self.episode = episode
        self.sandbox = ChaosSandbox(episode.task, seed=episode.seed)

    def reset(self) -> dict[str, Any]:
        """Rebuild the same starting rows and the same fault."""
        self.sandbox.reset(self.episode.seed)
        return {
            "task_id": self.episode.task.task_id,
            "prompt": self.episode.task.prompt,
            "tools": list(SANDBOX_TOOLS),
            "max_turns": self.episode.task.max_turns,
            "seed": self.episode.seed,
        }

    def step(self, tool: str, args: dict[str, Any] | None = None) -> dict[str, Any]:
        return self.sandbox.step(tool, dict(args or {}))

    def grade(self) -> VerificationResult:
        return verify_episode(self.sandbox)

    def bundle(self) -> dict[str, Any]:
        return task_bundle(self.episode)

    def close(self) -> None:
        self.sandbox.close()


def task_bundle(episode: CompiledEpisode) -> dict[str, Any]:
    """Export a compiled episode as a standard sandbox task bundle."""
    return {
        "format": "trace-rlvr.sandbox.v1",
        "task_id": episode.task.task_id,
        "domain": episode.task.domain,
        "prompt": episode.task.prompt,
        "tools": list(SANDBOX_TOOLS),
        "max_turns": episode.task.max_turns,
        "seed": episode.seed,
        "fault_type": episode.task.chaos.fault_type,
        "compiled": dump_episode(episode),
    }
