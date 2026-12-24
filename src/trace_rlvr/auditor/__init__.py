"""Replay traces, or audit raw logs before training."""

from trace_rlvr.auditor.audit_traces import (
    AuditReport,
    TraceAuditError,
    TraceFinding,
    TraceRecord,
    audit_path,
    build_report,
    classify_trace,
    load_trace_records,
    normalize_record,
)
from trace_rlvr.auditor.classify import TraceAudit, audit_jsonl, audit_record, classify_episode

__all__ = [
    "AuditReport",
    "TraceAudit",
    "TraceAuditError",
    "TraceFinding",
    "TraceRecord",
    "audit_jsonl",
    "audit_path",
    "audit_record",
    "build_report",
    "classify_episode",
    "classify_trace",
    "load_trace_records",
    "normalize_record",
]
