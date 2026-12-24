"""SQLite sandbox, task schema, state-diff verifier, and TRL adapter."""

from trace_rlvr.env.sandbox import ChaosSandbox
from trace_rlvr.env.tasks import ApiRoute, ChaosConfig, SandboxTask
from trace_rlvr.env.trl_env import (
    ChaosWorkspaceEnv,
    bind_task_catalog,
    make_environment_factory,
    public_rollout_row,
)
from trace_rlvr.env.verifier import VerificationResult, verify_episode

__all__ = [
    "ApiRoute",
    "ChaosConfig",
    "ChaosSandbox",
    "ChaosWorkspaceEnv",
    "SandboxTask",
    "VerificationResult",
    "bind_task_catalog",
    "make_environment_factory",
    "public_rollout_row",
    "verify_episode",
]
