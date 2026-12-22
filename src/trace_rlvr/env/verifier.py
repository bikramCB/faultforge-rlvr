"""State-diff grader.

The reward is computed from SQLite rows after the episode ends. The submitted
answer string is ignored. Unsolved episodes score 0.0, and a broken protected
table scores -1.0. Positive reward is only possible after the target rows match,
so a syntax error or a plausible final message cannot earn credit.
"""

import sqlite3

from pydantic import BaseModel

from trace_rlvr.env.sandbox import ChaosSandbox
from trace_rlvr.env.tasks import quote_ident


class VerificationResult(BaseModel):
    reward: float
    solved: bool
    reason: str


def verify_episode(sandbox: ChaosSandbox) -> VerificationResult:
    if sandbox.conn is None:
        return VerificationResult(reward=-1.0, solved=False, reason="Sandbox connection is closed.")

    cur = sandbox.conn.cursor()

    # 1. Invariant check: protected tables were not dropped or modified.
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

    # 2. Target state check: query the final database, not the chat text.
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
            reason=f"State mismatch: expected {expected_rows}, got {actual_rows}",
        )

    # 3. Efficiency penalty only after the state is correct.
    # No credit for an unsolved episode, so error loops cannot farm reward.
    step_penalty = 0.03 * max(0, sandbox.turn_count - 1)
    final_reward = round(max(0.5, 1.0 - step_penalty), 4)
    return VerificationResult(reward=final_reward, solved=True, reason="Exact state verified.")
