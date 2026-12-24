"""Task contract for the isolated SQLite sandbox.

Grading reads these fields and then queries the database. It does not score the
agent's submitted text. ``expected_rows`` is the ground truth for
``verification_query``, and ``protected_tables`` are tables whose final
contents must match the snapshot taken at reset.
"""

import re
from typing import Any, Literal, Self

from pydantic import BaseModel, Field, model_validator

FaultType = Literal["none", "schema_drift", "rate_limit_once", "strict_payload", "stale_cursor"]
ApiService = Literal["billing", "crm", "inventory"]
ApiMethod = Literal["GET", "POST", "PATCH", "DELETE"]

_IDENT = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
_PATH = re.compile(r"^/[A-Za-z0-9_./-]*$")


def quote_ident(name: str) -> str:
    """Quote a SQL identifier after rejecting anything that is not a bare name."""
    if not isinstance(name, str) or _IDENT.fullmatch(name) is None:
        raise ValueError(f"Unsafe SQL identifier: {name!r}")
    return f'"{name}"'


class ChaosConfig(BaseModel):
    """Deterministic fault applied at reset. The same task and seed replay the same fault."""

    fault_type: FaultType = "none"
    # schema_drift: {"table", "old_col", "new_col"} or {"table", "drop_col"}
    # strict_payload: optional {"allowed_fields": ["customer_id", "amount_cents"]}
    # stale_cursor: {"page_size": 2, "stale_cursor": "expired"} plus optional {"table"}
    params: dict[str, Any] = Field(default_factory=dict)

    @model_validator(mode="after")
    def _check_fault_params(self) -> Self:
        if self.fault_type == "stale_cursor":
            page_size = self.params.get("page_size", 2)
            stale_cursor = self.params.get("stale_cursor")
            if not isinstance(page_size, int) or page_size < 1:
                raise ValueError("stale_cursor params require integer page_size >= 1.")
            if not isinstance(stale_cursor, str) or not stale_cursor:
                raise ValueError("stale_cursor params require a non-empty stale_cursor.")
            table = self.params.get("table")
            if table is not None:
                quote_ident(table)
            return self
        if self.fault_type != "schema_drift":
            return self
        table = self.params.get("table")
        old_col = self.params.get("old_col")
        new_col = self.params.get("new_col")
        drop_col = self.params.get("drop_col")
        rename = old_col is not None or new_col is not None
        drop = drop_col is not None
        if table is None or rename == drop:
            raise ValueError(
                "schema_drift params require 'table' and either "
                "('old_col' and 'new_col') or 'drop_col'."
            )
        if rename and (old_col is None or new_col is None):
            raise ValueError("schema_drift rename requires both 'old_col' and 'new_col'.")
        for name in (table, old_col, new_col, drop_col):
            if name is not None:
                quote_ident(name)
        return self


class ApiRoute(BaseModel):
    """Mock billing, CRM, or inventory endpoint.

    A successful call runs ``effect_sql`` against the same SQLite database the
    verifier reads. Named parameters (``:customer_id``) bind from the payload,
    so the agent cannot pass raw SQL through the tool.
    """

    service: ApiService
    method: ApiMethod = "POST"
    path: str
    required_fields: list[str] = Field(default_factory=list)
    effect_sql: str | None = None

    @model_validator(mode="after")
    def _check_route(self) -> Self:
        if _PATH.fullmatch(self.path) is None:
            raise ValueError(f"Unsafe API path: {self.path!r}")
        for field_name in self.required_fields:
            quote_ident(field_name)
        return self


class SandboxTask(BaseModel):
    task_id: str
    domain: str
    prompt: str
    setup_sql: list[str]
    chaos: ChaosConfig
    # SQL query run by the verifier to fetch actual final state.
    verification_query: str
    # Exact rows expected from verification_query. Include ORDER BY in the query.
    expected_rows: list[tuple[Any, ...]]
    # Tables that must remain completely untouched.
    protected_tables: list[str] = Field(default_factory=list)
    # Mock billing/CRM/inventory routes. Empty for SQL-only tasks.
    api_routes: list[ApiRoute] = Field(default_factory=list)
    max_turns: int = 6

    @model_validator(mode="after")
    def _check_task(self) -> Self:
        if self.max_turns < 1:
            raise ValueError("max_turns must be at least 1.")
        for table in self.protected_tables:
            quote_ident(table)
        return self
