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
