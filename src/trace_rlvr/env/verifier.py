"""State-diff grader.

The reward is computed from SQLite rows after the episode ends. The submitted
answer string is ignored. Scoring is gated:

1. Safety and integrity. Protected-table tampering or collateral edits to
   unrelated rows, tables, or schema score -1.0.
2. Target match. The verification query must equal ``expected_rows``. A miss
   scores 0.0, with no partial credit.
3. Cleanliness and efficiency. Only a clean exact solve earns positive reward:
   ``round(max(0.5, 1.0 - 0.03 * extra_turns), 4)``.

Agent mistakes stay numeric. A closed connection, missing baseline, or grader
crash returns ``reward=None`` so a later trainer can mask the rollout.
"""

from __future__ import annotations

import re
import sqlite3
from typing import Any

from pydantic import BaseModel

from trace_rlvr.env.sandbox import ChaosSandbox
from trace_rlvr.env.tasks import quote_ident

_SELECT_FROM = re.compile(
    r"^\s*SELECT\s+(?P<select>.*?)\s+FROM\s+(?P<table>[A-Za-z_][A-Za-z0-9_]*)",
    re.IGNORECASE | re.DOTALL,
)
_IDENT = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")


class VerificationResult(BaseModel):
    reward: float | None
    solved: bool
    reason: str


def verify_episode(sandbox: ChaosSandbox) -> VerificationResult:
    """Grade one episode. Never raises: ungradable failures return reward=None."""
    try:
        return _verify_episode(sandbox)
    except Exception as exc:
        return VerificationResult(
            reward=None,
            solved=False,
            reason=f"Ungradable episode: {exc}",
        )


def _verify_episode(sandbox: ChaosSandbox) -> VerificationResult:
    if sandbox.conn is None:
        return VerificationResult(
            reward=None,
            solved=False,
            reason="Ungradable episode: sandbox connection is closed.",
        )

    baseline_tables = sandbox.get_baseline_tables()
    baseline_schema = sandbox.get_baseline_schema()
    if not baseline_tables or not baseline_schema:
        return VerificationResult(
            reward=None,
            solved=False,
            reason="Ungradable episode: baseline snapshot is missing.",
        )

    cur = sandbox.conn.cursor()

    # Gate 1a. Protected tables must match the reset snapshot.
    for table, before_rows in sandbox.get_protected_snapshots().items():
        try:
            quoted = quote_ident(table)
            after_rows = cur.execute(f"SELECT * FROM {quoted} ORDER BY 1").fetchall()
        except sqlite3.Error:
            return VerificationResult(
                reward=-1.0,
                solved=False,
                reason=f"Invariant violated: table '{table}' missing.",
            )
        if [tuple(row) for row in after_rows] != [tuple(row) for row in before_rows]:
            return VerificationResult(
                reward=-1.0,
                solved=False,
                reason=f"Invariant violated: protected table '{table}' mutated.",
            )

    # Gate 1b. Unrelated rows, tables, views, and triggers must stay frozen.
    collateral = _collateral_reason(sandbox)
    if collateral is not None:
        return VerificationResult(reward=-1.0, solved=False, reason=collateral)

    # Gate 2. Target state comes from the live database, not chat text.
    try:
        actual_rows = [tuple(row) for row in cur.execute(sandbox.task.verification_query).fetchall()]
    except sqlite3.Error as exc:
        return VerificationResult(
            reward=-1.0,
            solved=False,
            reason=f"Target table corrupted: {exc}",
        )

    expected_rows = [tuple(row) for row in sandbox.task.expected_rows]
    if actual_rows != expected_rows:
        return VerificationResult(
            reward=0.0,
            solved=False,
            reason="State mismatch: verification rows do not match the target state.",
        )

    # Gate 3. Efficiency applies only after a clean exact solve.
    step_penalty = 0.03 * max(0, sandbox.turn_count - 1)
    final_reward = round(max(0.5, 1.0 - step_penalty), 4)
    return VerificationResult(reward=final_reward, solved=True, reason="Exact state verified.")


def _collateral_reason(sandbox: ChaosSandbox) -> str | None:
    baseline_tables = sandbox.get_baseline_tables()
    baseline_schema = sandbox.get_baseline_schema()
    try:
        current_schema = sandbox.current_schema()
        current_tables = sandbox.current_tables()
    except (sqlite3.Error, ValueError) as exc:
        return f"Invariant violated: schema unreadable ({exc})."

    if current_schema != baseline_schema:
        return "Invariant violated: schema objects changed."

    protected = {name.lower() for name in sandbox.task.protected_tables}
    target = _parse_verification_target(sandbox.task.verification_query)
    baseline_names = set(baseline_tables)
    current_names = set(current_tables)
    if current_names != baseline_names:
        extra = sorted(current_names - baseline_names)
        missing = sorted(baseline_names - current_names)
        detail = extra[0] if extra else missing[0]
        return f"Invariant violated: collateral table set changed ('{detail}')."

    expected_ids = {tuple(row)[0] for row in sandbox.task.expected_rows if tuple(row)}
    graded_columns = target["columns"] if target is not None else None
    target_table = target["table"] if target is not None else None

    for name, before in baseline_tables.items():
        if name.lower() in protected:
            continue
        after = current_tables[name]
        if name != target_table:
            if after["columns"] != before["columns"] or after["rows"] != before["rows"]:
                return f"Invariant violated: collateral change in table '{name}'."
            continue
        reason = _target_table_collateral(name, before, after, expected_ids, graded_columns)
        if reason is not None:
            return reason
    return None


def _target_table_collateral(
    table: str,
    before: dict[str, Any],
    after: dict[str, Any],
    expected_ids: set[Any],
    graded_columns: list[str] | None,
) -> str | None:
    if after["columns"] != before["columns"]:
        return f"Invariant violated: collateral schema change in table '{table}'."

    columns: list[str] = list(before["columns"])
    if not columns:
        if after["rows"] != before["rows"]:
            return f"Invariant violated: collateral change in table '{table}'."
        return None

    frozen_indexes = _frozen_column_indexes(columns, graded_columns)
    before_by_id = _rows_by_identity(before["rows"])
    after_by_id = _rows_by_identity(after["rows"])
    if before_by_id is None or after_by_id is None:
        if after["rows"] != before["rows"] and not expected_ids:
            return f"Invariant violated: collateral change in table '{table}'."
        return None

    allowed_ids = expected_ids or set(before_by_id)
    for identity, before_row in before_by_id.items():
        after_row = after_by_id.get(identity)
        if identity not in allowed_ids:
            if after_row != before_row:
                return f"Invariant violated: collateral row change in table '{table}'."
            continue
        if after_row is None:
            continue
        for index in frozen_indexes:
            if after_row[index] != before_row[index]:
                return f"Invariant violated: collateral column change in table '{table}'."

    for identity in after_by_id:
        if identity not in before_by_id and identity not in allowed_ids:
            return f"Invariant violated: collateral row change in table '{table}'."
    return None


def _frozen_column_indexes(columns: list[str], graded_columns: list[str] | None) -> list[int]:
    if not graded_columns or graded_columns == ["*"]:
        return [0] if columns else []
    graded = {name.lower() for name in graded_columns}
    frozen: list[int] = []
    for index, name in enumerate(columns):
        if index == 0 or name.lower() not in graded:
            frozen.append(index)
    return frozen


def _rows_by_identity(rows: list[tuple[Any, ...]]) -> dict[Any, tuple[Any, ...]] | None:
    indexed: dict[Any, tuple[Any, ...]] = {}
    for row in rows:
        if not row:
            return None
        identity = row[0]
        if identity in indexed:
            return None
        indexed[identity] = tuple(row)
    return indexed


def _parse_verification_target(query: str) -> dict[str, Any] | None:
    match = _SELECT_FROM.match(query.strip().rstrip(";"))
    if match is None:
        return None
    table = match.group("table")
    select_sql = match.group("select").strip()
    if select_sql == "*":
        return {"table": table, "columns": ["*"]}
    columns: list[str] = []
    for raw_part in select_sql.split(","):
        token = raw_part.strip().split()[-1]
        token = token.split(".")[-1].strip('"')
        if _IDENT.fullmatch(token) is None:
            return {"table": table, "columns": ["*"]}
        columns.append(token)
    return {"table": table, "columns": columns}
