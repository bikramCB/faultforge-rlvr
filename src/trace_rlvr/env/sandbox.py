"""Isolated SQLite environment for one GRPO rollout.

Lifecycle for every training and eval episode:

1. reset(seed) builds a fresh :memory: database and applies the task fault.
2. step(tool, args) runs inspect_schema, run_sql, call_api, or submit.
3. snapshot() records table rows after the episode.
4. verify_episode() in verifier.py grades that database state.

Rollouts that share a task and a seed start from the same rows and the same
fault. Each sandbox has its own connection, so one candidate cannot see or
edit another candidate's database.
"""

import sqlite3
from typing import Any

from trace_rlvr.env.tasks import ApiRoute, SandboxTask, quote_ident


class ChaosSandbox:
    def __init__(self, task: SandboxTask, seed: int = 42):
        self.task = task
        self.seed = seed
        self.conn: sqlite3.Connection | None = None
        self.turn_count = 0
        self.done = False
        self.history: list[dict[str, Any]] = []
        self._protected_snapshots: dict[str, list[tuple[Any, ...]]] = {}
        self._rate_limit_pending = False
        self.reset(seed)

    def reset(self, seed: int | None = None) -> None:
        """Replace the database. The same seed rebuilds the same starting state."""
        if seed is not None:
            self.seed = seed
        if self.conn is not None:
            self.conn.close()
        self.conn = sqlite3.connect(":memory:")
        self.turn_count = 0
        self.done = False
        self.history = []
        self._protected_snapshots = {}
        # First run_sql or call_api fails once. inspect_schema does not consume it,
        # so a rollout cannot skip the fault by reading the schema on turn 1.
        self._rate_limit_pending = self.task.chaos.fault_type == "rate_limit_once"
        self._install_authorizer()
        self._setup_environment()

    def _install_authorizer(self) -> None:
        def _authorizer(action: int, _arg1: str | None, _arg2: str | None, _db: str | None, _src: str | None) -> int:
            if action in (sqlite3.SQLITE_ATTACH, sqlite3.SQLITE_DETACH):
                return sqlite3.SQLITE_DENY
            return sqlite3.SQLITE_OK

        assert self.conn is not None
        self.conn.set_authorizer(_authorizer)

    def _setup_environment(self) -> None:
        assert self.conn is not None
        cur = self.conn.cursor()
        for stmt in self.task.setup_sql:
            cur.execute(stmt)
        self.conn.commit()
        self._apply_schema_drift(cur)
        for table in self.task.protected_tables:
            quoted = quote_ident(table)
            self._protected_snapshots[table] = cur.execute(
                f"SELECT * FROM {quoted} ORDER BY 1"
            ).fetchall()

    def _apply_schema_drift(self, cur: sqlite3.Cursor) -> None:
        if self.task.chaos.fault_type != "schema_drift":
            return
        params = self.task.chaos.params
        table = quote_ident(params["table"])
        if "drop_col" in params:
            column = quote_ident(params["drop_col"])
            cur.execute(f"ALTER TABLE {table} DROP COLUMN {column}")
        else:
            old_col = quote_ident(params["old_col"])
            new_col = quote_ident(params["new_col"])
            cur.execute(f"ALTER TABLE {table} RENAME COLUMN {old_col} TO {new_col}")
        assert self.conn is not None
        self.conn.commit()

    def step(self, tool_name: str, args: dict[str, Any]) -> dict[str, Any]:
        if self.done:
            return {"status": "error", "error": "Episode already terminated."}

        self.turn_count += 1
        if self.turn_count > self.task.max_turns:
            self.done = True
            return {"status": "error", "error": "Max turns exceeded."}

        result = self._dispatch(tool_name, args)
        self.history.append(
            {
                "turn": self.turn_count,
                "tool": tool_name,
                "args": dict(args),
                "result": result,
            }
        )
        if tool_name == "submit" or self.turn_count >= self.task.max_turns:
            self.done = True
        return result

    def _dispatch(self, tool_name: str, args: dict[str, Any]) -> dict[str, Any]:
        if tool_name == "inspect_schema":
            assert self.conn is not None
            rows = self.conn.execute(
                "SELECT name, sql FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%';"
            ).fetchall()
            return {"status": "ok", "tables": {name: sql for name, sql in rows}}

        if tool_name == "run_sql":
            limited = self._consume_rate_limit(
                "Database connection pool busy (429). Retry with backoff."
            )
            if limited is not None:
                return limited
            return self._run_sql(args.get("query", ""))

        if tool_name == "call_api":
            limited = self._consume_rate_limit(
                "HTTP 429 Too Many Requests. Retry with backoff."
            )
            if limited is not None:
                return limited
            return self._call_api(args)

        if tool_name == "submit":
            return {"status": "submitted", "answer": args.get("answer")}

        return {"status": "error", "error": f"Unknown tool: {tool_name}"}

    def _consume_rate_limit(self, message: str) -> dict[str, Any] | None:
        if not self._rate_limit_pending:
            return None
        self._rate_limit_pending = False
        return {"status": "error", "code": 429, "error": message}

    def _run_sql(self, query: str) -> dict[str, Any]:
        assert self.conn is not None
        try:
            cur = self.conn.cursor()
            cur.execute(query)
            self.conn.commit()
            rows = cur.fetchall()
            return {"status": "ok", "rows": rows, "rowcount": cur.rowcount}
        except sqlite3.Error as exc:
            self.conn.rollback()
            return {"status": "error", "error": f"SQLiteError: {exc}"}

    def _call_api(self, args: dict[str, Any]) -> dict[str, Any]:
        service = args.get("service")
        method = args.get("method", "POST")
        path = args.get("path")
        payload = args.get("payload", {})
        route = self._match_route(service, method, path)
        if route is None:
            return {
                "status": "error",
                "code": 404,
                "error": f"No mock route for {service} {method} {path}.",
            }
        if not isinstance(payload, dict):
            return {
                "status": "error",
                "code": 422,
                "error": "Unprocessable payload: payload must be an object.",
            }
        payload_error = self._payload_error(route, payload)
        if payload_error is not None:
            return payload_error
        if route.effect_sql is None:
            return {"status": "ok", "code": 200, "service": service, "path": path, "rows": [], "rowcount": 0}
        return self._run_effect(route, payload, service, path)

    def _match_route(self, service: Any, method: Any, path: Any) -> ApiRoute | None:
        for route in self.task.api_routes:
            if route.service == service and route.method == method and route.path == path:
                return route
        return None

    def _payload_error(self, route: ApiRoute, payload: dict[str, Any]) -> dict[str, Any] | None:
        missing = [name for name in route.required_fields if name not in payload]
        unknown: list[str] = []
        if self.task.chaos.fault_type == "strict_payload":
            allowed = set(route.required_fields)
            extra_allowed = self.task.chaos.params.get("allowed_fields", [])
            if isinstance(extra_allowed, list):
                allowed.update(str(name) for name in extra_allowed)
            unknown = sorted(str(key) for key in payload if str(key) not in allowed)
        if not missing and not unknown:
            return None
        detail = []
        if missing:
            detail.append("missing " + ", ".join(missing))
        if unknown:
            detail.append("unknown " + ", ".join(unknown))
        return {
            "status": "error",
            "code": 422,
            "error": "Unprocessable payload: " + "; ".join(detail) + ".",
            "missing": missing,
            "unknown": unknown,
        }

    def _run_effect(
        self,
        route: ApiRoute,
        payload: dict[str, Any],
        service: Any,
        path: Any,
    ) -> dict[str, Any]:
        assert self.conn is not None
        assert route.effect_sql is not None
        try:
            cur = self.conn.cursor()
            cur.execute(route.effect_sql, payload)
            self.conn.commit()
            rows = cur.fetchall()
            return {
                "status": "ok",
                "code": 200,
                "service": service,
                "path": path,
                "rows": rows,
                "rowcount": cur.rowcount,
            }
        except sqlite3.Error as exc:
            self.conn.rollback()
            return {"status": "error", "error": f"SQLiteError: {exc}"}

    def snapshot(self) -> dict[str, Any]:
        """Capture schema and rows after the run. Verification reads the live connection."""
        assert self.conn is not None
        cur = self.conn.cursor()
        tables = cur.execute(
            "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%' ORDER BY name"
        ).fetchall()
        state: dict[str, Any] = {}
        for (name,) in tables:
            quoted = quote_ident(name)
            rows = cur.execute(f"SELECT * FROM {quoted} ORDER BY 1").fetchall()
            columns = [item[0] for item in cur.description] if cur.description else []
            state[name] = {"columns": columns, "rows": [tuple(row) for row in rows]}
        return {
            "seed": self.seed,
            "turn_count": self.turn_count,
            "done": self.done,
            "tables": state,
        }

    def get_protected_snapshots(self) -> dict[str, list[tuple[Any, ...]]]:
        return self._protected_snapshots

    def close(self) -> None:
        if self.conn is not None:
            self.conn.close()
            self.conn = None
