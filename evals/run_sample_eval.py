"""Replay the sample traces and print the auditor label for each one.

Held-out out-of-distribution tasks belong here later. This script only checks
the current fixture pack end to end: import, replay, grade, classify.
"""

from pathlib import Path

from trace_rlvr.auditor.classify import audit_jsonl

TRACES = Path(__file__).resolve().parents[1] / "data" / "sample_traces"


def main() -> None:
    paths = sorted(path for path in TRACES.glob("*.jsonl") if " - Copy" not in path.name)
    if not paths:
        raise SystemExit(f"No JSONL fixtures found in {TRACES}")

    print(f"{'fixture':<28} {'task_id':<18} {'class':<22} {'solved':<8} reward")
    for path in paths:
        for audit in audit_jsonl(path):
            print(
                f"{path.name:<28} {audit.task_id:<18} {audit.failure_class:<22} "
                f"{str(audit.solved):<8} {audit.reward}"
            )


if __name__ == "__main__":
    main()
