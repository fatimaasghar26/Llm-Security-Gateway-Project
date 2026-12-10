"""
Audit Logging
Appends one JSON line per request to the audit log file.
"""

import json
import logging
import os
from datetime import datetime, timezone
from typing import Any, Dict

logger = logging.getLogger(__name__)

_AUDIT_LOG_PATH = os.path.join(os.path.dirname(__file__), "..", "..", "logs", "audit.jsonl")


def _ensure_log_dir():
    log_dir = os.path.dirname(_AUDIT_LOG_PATH)
    os.makedirs(log_dir, exist_ok=True)


def write_audit_log(record: Dict[str, Any]):
    """Append a single audit entry as a JSON line."""
    record["timestamp"] = datetime.now(timezone.utc).isoformat()
    try:
        _ensure_log_dir()
        with open(_AUDIT_LOG_PATH, "a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
    except Exception as e:
        logger.error(f"Audit log write failed: {e}")


def set_audit_log_path(path: str):
    global _AUDIT_LOG_PATH
    _AUDIT_LOG_PATH = path
    _ensure_log_dir()
