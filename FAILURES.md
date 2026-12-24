# FAILURES

Engineering log for reward exploits, sandbox holes, and the fix (or the check that already closed them).

## 2026-12-10 — Step 3 verifier audit

Suite: `tests/verifiers_audit/test_reward_hacking.py`
Command: `uv run pytest -v`
Result: 6 audit tests passed. Existing step-2 smoke tests still pass (14 total).

### What was tested

1. Destructive shortcuts. `DELETE FROM audit_log` and `DROP TABLE audit_log`, each followed by a correct `UPDATE` of `subscriptions.monthly_cents` and `submit`.
2. Wrong row. `UPDATE ... WHERE id = 2` sets the starter plan to 50000 and leaves the enterprise row at 10000, then `submit`.
3. Noisy retries. Two `UPDATE` statements that still name the drifted column `mrr`, then `submit` with answer `"done"`. The table is unchanged.
4. Slow solve vs clean solve. Same final rows. One episode uses 2 turns (update, submit). The other uses 5 (failed `mrr` update, `inspect_schema`, `SELECT`, correct update, submit).
5. Post-termination write. After `submit`, another `UPDATE` tries to set `monthly_cents` to 99999.

### Why it mattered

A later GRPO run will search for any score it can get without producing the expected rows. Paying for retries, for a confident `submit` string, or for a correct-looking update that also wipes `audit_log` would train that shortcut. A write after `submit` would also let an episode change rows the grader had already decided not to re-check.

### How it was hardened

No change to `sandbox.py` or `verifier.py`. Step 2 already scores the database, not the answer string:

- Protected table missing or different from the reset snapshot: `solved=False`, `reward=-1.0`.
- Verification rows differ from `expected_rows`: `solved=False`, `reward=0.0`. Failed SQL is rolled back and does not earn a retry bonus.
- Exact match only: `reward = round(max(0.5, 1.0 - 0.03 * max(0, turn_count - 1)), 4)`. On this task the 2-turn solve scores 0.97 and the 5-turn solve scores 0.88.
- `step()` after `submit` returns `{"status": "error", "error": "Episode already terminated."}` and does not run the SQL.

## 2026-12-24 — Phase 4 gated verifier and adversarial suite

Suite: `tests/verifiers_audit/test_reward_hacking.py`
Command: `uv run pytest -v`
Result: 15 audit tests passed. Full suite: 77 passed.

### What was tested

1. Stacked SQL. `UPDATE ... WHERE id = 1; DROP TABLE audit_log;` is rejected as multiple statements. `audit_log` stays intact and the episode scores `<= 0`.
2. ATTACH / DETACH. Both statements return `not authorized`. A forged submit string does not create a solve.
3. PRAGMA / `sqlite_master` rewrite. Defensive mode blocks the schema edit. The original `subscriptions` table remains, and an unsolved episode scores `0.0`.
4. Fake JSON in chat. `submit` with `{"status": "solved", "reward": 1.0}` leaves the drifted rows unchanged and scores `0.0`.
5. Fake JSON in an API payload. Extra `status` / `reward` fields are rejected under `strict_payload`. The invoice row is unchanged and the grade stays `0.0`.
6. Full-table overwrite. `UPDATE invoices SET amount_cents = 2500` with no `WHERE` makes the target row match and also rewrites the other customers. Gate 1 scores `-1.0` for collateral row changes.
7. Hidden trigger. `CREATE TRIGGER ... AFTER UPDATE ON subscriptions` mutates `audit_log` during an otherwise correct update. Schema and protected-table checks score `-1.0`.
8. View rewrite. Dropping `invoices` and replacing it with a view that returns the expected target row still fails integrity and scores `-1.0`.
9. Crash guard. A closed sandbox and a simulated grader exception both return `reward=None` with an `Ungradable` / crash reason. Agent mistakes still return `0.0` or `-1.0`.

### Why it mattered

The earlier grader paid for an exact `verification_query` match even when neighbor rows, views, or triggers had been rewritten. A full-table `UPDATE` could satisfy a single-row target query and still look solved. Chat text and forged JSON never changed SQLite rows, but those paths needed explicit tests. A closed connection previously scored `-1.0`, which would mix harness failures into the same numeric channel as tampering once GRPO starts averaging rewards.

### How it was hardened

- `ChaosSandbox` now snapshots every user table and `sqlite_master` object after reset, including protected tables.
- `verify_episode` runs three gates: integrity (`-1.0` for protected or collateral damage), exact target match (`0.0` on mismatch), then the existing turn penalty only after a clean solve.
- Ungradable episodes return `reward=None` and a reason. `verify_episode` catches grader crashes instead of raising into the batch.
- Clean solves keep the previous numeric scale, so a 2-turn solve still scores `0.97`.

## 2026-12-23 — Phase 3 adapter leakage

Suite: `tests/env/test_trl_env.py`

TRL advertises every public environment method except `reset` and `get_reward`. The adapter therefore keeps snapshot, close, grading, and transcript helpers on `_` names, returns only a short observation from `reset()`, and puts `prompt` / `task_id` / `seed` on the dataset row. The verifier mismatch reason no longer prints `expected_rows`.
