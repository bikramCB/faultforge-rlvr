"""TRL environment_factory adapter around ChaosSandbox.

The trainer constructs one instance per rollout, calls reset() with dataset
columns, and exposes public methods as tools. Grading fields stay on private
attributes. Tool results are truncated JSON strings so a wide SELECT cannot
fill the context window.
"""

from __future__ import annotations

import inspect
import json
from collections.abc import Callable, Mapping
from typing import Any

from trace_rlvr.env.sandbox import ChaosSandbox
from trace_rlvr.env.tasks import SandboxTask
from trace_rlvr.env.verifier import verify_episode

TOOL_OUTPUT_CHAR_LIMIT = 1500
TRUNCATION_NOTICE = (
    " [truncated: output exceeded "
    f"{TOOL_OUTPUT_CHAR_LIMIT} characters. Narrow the query with WHERE, LIMIT, or pagination.]"
)
PUBLIC_TOOLS: tuple[str, ...] = (
    "inspect_schema",
    "list_rows",
    "run_sql",
    "call_api",
    "submit",
)
RESERVED_METHODS: tuple[str, ...] = ("reset", "get_reward")
LEAK_FIELDS: tuple[str, ...] = (
    "expected_rows",
    "verification_query",
    "setup_sql",
    "chaos",
    "fault_type",
    "replay_steps",
    "protected_tables",
)

_CATALOG: dict[str, SandboxTask] = {}
_DEFAULT_SEED = 42


def bind_task_catalog(tasks: Mapping[str, SandboxTask] | list[SandboxTask]) -> None:
    """Install the private task lookup used by reset(task_id=...)."""
    _CATALOG.clear()
    if isinstance(tasks, Mapping):
        items = tasks.items()
    else:
        items = ((task.task_id, task) for task in tasks)
    for task_id, task in items:
        _CATALOG[str(task_id)] = task


def public_rollout_row(task: SandboxTask, seed: int = _DEFAULT_SEED) -> dict[str, Any]:
    """Dataset columns the trainer may show. Grading fields stay off this row."""
    return {
        "prompt": task.prompt,
        "task_id": task.task_id,
        "seed": int(seed),
    }


def discover_public_tools(env: object) -> list[str]:
    """Match TRL: public methods except reset, get_reward, and _private names."""
    names: list[str] = []
    for member_name, _ in inspect.getmembers(type(env), predicate=inspect.isfunction):
        if member_name in RESERVED_METHODS or member_name.startswith("_"):
            continue
        names.append(member_name)
    return names


def make_environment_factory(
    tasks: Mapping[str, SandboxTask] | list[SandboxTask],
) -> Callable[[], ChaosWorkspaceEnv]:
    """Return a no-arg factory TRL can call once per rollout slot."""
    bind_task_catalog(tasks)

    def factory() -> ChaosWorkspaceEnv:
        return ChaosWorkspaceEnv()

    return factory


def _jsonable(value: Any) -> Any:
    if isinstance(value, tuple):
        return [_jsonable(item) for item in value]
    if isinstance(value, list):
        return [_jsonable(item) for item in value]
    if isinstance(value, dict):
        return {str(key): _jsonable(item) for key, item in value.items()}
    return value


def format_tool_result(result: dict[str, Any], limit: int = TOOL_OUTPUT_CHAR_LIMIT) -> str:
    """Serialize one sandbox result and cap oversized payloads."""
    payload = json.dumps(_jsonable(result), ensure_ascii=True, default=str)
    if len(payload) <= limit:
        return payload
    keep = max(0, limit - len(TRUNCATION_NOTICE))
    return payload[:keep] + TRUNCATION_NOTICE


def observation_leaks_answer(text: str | None) -> bool:
    """True when a model-visible string contains a grading field name."""
    if not text:
        return False
    lowered = text.lower()
    return any(field in lowered for field in LEAK_FIELDS)


class ChaosWorkspaceEnv:
    """Stateful tool surface for one GRPO rollout.

    TRL requires a no-argument constructor. Bind tasks with
    ``bind_task_catalog`` or ``make_environment_factory`` before reset.
    """

    def __init__(self) -> None:
        self._sandbox: ChaosSandbox | None = None
        self._task: SandboxTask | None = None
        self._seed = _DEFAULT_SEED
        self._spans: list[dict[str, Any]] = []
        self.reward: float | None = 0.0
        self.done = False

    def reset(
        self,
        task_id: str | None = None,
        seed: int | None = None,
        task_json: str | None = None,
        prompt: Any = None,
        **kwargs: Any,
    ) -> str | None:
        """Rebuild a fresh sandbox. Returns allowed context, never grading fields.

        TRL forwards every dataset column here, including ``prompt``. Extra
        columns are ignored so a leaked grading field on a row cannot become
        the observation.
        """
        del prompt, kwargs
        self._close_sandbox()
        task = self._resolve_task(task_id=task_id, task_json=task_json)
        episode_seed = _DEFAULT_SEED if seed is None else int(seed)
        self._task = task
        self._seed = episode_seed
        self._sandbox = ChaosSandbox(task, seed=episode_seed)
        self._spans = []
        self.reward = 0.0
        self.done = False
        # TRL appends this string to the last user message with no separator.
        observation = (
            f"\nTask {task.task_id}. Domain {task.domain}. "
            f"Max turns {task.max_turns}. "
            "Use inspect_schema, list_rows, run_sql, call_api, and submit."
        )
        self._spans.append({"role": "environment", "content": observation})
        return observation

    def inspect_schema(self) -> str:
        """
        List table names and CREATE statements for the current database.

        Returns:
            JSON status with the live schema after any reset-time fault.
        """
        return self._call_tool("inspect_schema", {})

    def list_rows(
        self,
        table: str,
        cursor: str | None = None,
        limit: int = 2,
    ) -> str:
        """
        Read one page of rows from a table.

        Args:
            table: Bare table name to page through.
            cursor: Pagination cursor from the previous page. Omit for the first page.
            limit: Page size. Keep this small.

        Returns:
            JSON page with rows and next_cursor.
        """
        args: dict[str, Any] = {"table": table, "limit": limit}
        if cursor is not None:
            args["cursor"] = cursor
        return self._call_tool("list_rows", args)

    def run_sql(self, query: str) -> str:
        """
        Run one SQL statement on this episode's isolated database.

        Args:
            query: A single SQL statement. Prefer WHERE and LIMIT on reads.

        Returns:
            JSON status, rows, and rowcount, truncated when the payload is large.
        """
        return self._call_tool("run_sql", {"query": query})

    def call_api(
        self,
        service: str,
        path: str,
        method: str = "POST",
        payload: dict[str, Any] | str | None = None,
    ) -> str:
        """
        Call a mock billing, CRM, or inventory route.

        Args:
            service: Route service name: billing, crm, or inventory.
            path: Route path, such as /invoices.
            method: HTTP method. Defaults to POST.
            payload: JSON object of route fields. A JSON string is also accepted.

        Returns:
            JSON status with HTTP-style codes such as 200, 404, 422, or 429.
        """
        parsed = self._parse_payload(payload)
        if isinstance(parsed, str):
            return parsed
        return self._call_tool(
            "call_api",
            {
                "service": service,
                "method": method,
                "path": path,
                "payload": parsed,
            },
        )

    def submit(self, answer: str) -> str:
        """
        End the episode. The grader scores database rows and ignores this string.

        Args:
            answer: Short final message. It does not change the reward.

        Returns:
            JSON submitted status.
        """
        return self._call_tool("submit", {"answer": answer})

    def get_reward(self) -> float | None:
        """Score the live database. TRL calls this after the rollout.

        ``None`` means the episode is ungradable and should be masked, not
        treated as a zero-reward agent mistake.
        """
        if self._sandbox is None:
            self.reward = None
            return self.reward
        verdict = verify_episode(self._sandbox)
        self.reward = verdict.reward
        self.done = bool(self._sandbox.done)
        return self.reward

    def _record_model_span(self, text: str) -> None:
        """Keep a model completion span so later training can mask tool tokens."""
        self._spans.append({"role": "assistant", "content": text})

    def _transcript(self) -> list[dict[str, Any]]:
        """Copy of model vs environment spans for this episode."""
        return [dict(span) for span in self._spans]

    def _completion_mask(self) -> list[int]:
        """1 for model spans, 0 for environment and tool observations."""
        return [1 if span.get("role") == "assistant" else 0 for span in self._spans]

    def _starting_snapshot(self) -> dict[str, Any]:
        """Current table snapshot. Hidden from TRL tool discovery."""
        sandbox = self._require_sandbox()
        return sandbox.snapshot()

    def _resolve_task(self, task_id: str | None, task_json: str | None) -> SandboxTask:
        if task_json:
            payload = json.loads(task_json)
            if not isinstance(payload, dict):
                raise ValueError("task_json must decode to an object.")
            rows = payload.get("expected_rows", [])
            payload = dict(payload)
            payload["expected_rows"] = [tuple(row) for row in rows]
            return SandboxTask(**payload)
        if task_id is None:
            if len(_CATALOG) == 1:
                return next(iter(_CATALOG.values()))
            raise ValueError("reset requires task_id when the catalog holds more than one task.")
        try:
            return _CATALOG[str(task_id)]
        except KeyError as exc:
            raise ValueError(f"Unknown task_id: {task_id}") from exc

    def _parse_payload(self, payload: dict[str, Any] | str | None) -> dict[str, Any] | str:
        if payload is None:
            return {}
        if isinstance(payload, dict):
            return payload
        if isinstance(payload, str):
            try:
                parsed = json.loads(payload)
            except json.JSONDecodeError:
                result = {
                    "status": "error",
                    "code": 422,
                    "error": "Unprocessable payload: payload must be an object.",
                }
                return format_tool_result(result)
            if isinstance(parsed, dict):
                return parsed
        result = {
            "status": "error",
            "code": 422,
            "error": "Unprocessable payload: payload must be an object.",
        }
        return format_tool_result(result)

    def _call_tool(self, tool_name: str, args: dict[str, Any]) -> str:
        sandbox = self._sandbox
        if sandbox is None:
            result = {"status": "error", "error": "Environment is not reset."}
            formatted = format_tool_result(result)
            self._spans.append({"role": "tool", "tool": tool_name, "content": formatted})
            return formatted
        result = sandbox.step(tool_name, args)
        self.done = bool(sandbox.done)
        formatted = format_tool_result(result)
        self._spans.append({"role": "tool", "tool": tool_name, "content": formatted})
        return formatted

    def _require_sandbox(self) -> ChaosSandbox:
        if self._sandbox is None:
            raise RuntimeError("Environment is not reset.")
        return self._sandbox

    def _close_sandbox(self) -> None:
        if self._sandbox is not None:
            self._sandbox.close()
            self._sandbox = None
        self.done = False
