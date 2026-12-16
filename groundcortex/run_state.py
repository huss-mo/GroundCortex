"""Process-wide consolidation state: the single-run lock and the current phase.

Every consolidation (cron, MCP, CLI) goes through consolidator.run_consolidation(),
which takes this lock, so only one runs at a time. The servers read the state to
report progress and to refuse requests that would collide with the pipeline.

`InferenceManager.is_training` is not a substitute: it is only true while the
model is offloaded, so it misses Q&A generation, evaluation, and every run with
offload_during_training=false.

No torch or pipeline imports here, so the servers can import it cheaply.
"""
from __future__ import annotations

import threading
from datetime import datetime, timezone

# Phases in which the pipeline itself drives the inference model: generate_base()
# toggles the adapter off and the evaluator activates a trial adapter. A chat
# request served in these phases could get the wrong adapter, or switch the
# adapter under the pipeline, so the inference server refuses them.
_MODEL_PHASES = frozenset({"generating", "evaluating"})

# Fields of a run's result dict kept for last_result().
_RESULT_KEYS = ("status", "reason", "version", "metrics")

_lock = threading.Lock()
_info: dict | None = None
_last_result: dict | None = None


def try_begin(trigger: str) -> bool:
    """Take the consolidation lock without waiting. Returns False if a run holds it."""
    global _info
    if not _lock.acquire(blocking=False):
        return False
    _info = {
        "trigger": trigger,
        "started_at": datetime.now(timezone.utc).isoformat(),
        "phase": "starting",
    }
    return True


def end(result: dict | None = None) -> None:
    """Release the lock taken by try_begin(). Safe to call when not held.

    Pass the run's result dict to record its outcome for last_result().
    """
    global _info, _last_result
    if _info is not None and result is not None:
        _last_result = {
            "trigger": _info["trigger"],
            "started_at": _info["started_at"],
            "finished_at": datetime.now(timezone.utc).isoformat(),
            **{k: result[k] for k in _RESULT_KEYS if k in result},
        }
    _info = None
    if _lock.locked():
        _lock.release()


def is_running() -> bool:
    return _lock.locked()


def set_phase(phase: str) -> None:
    """Record the pipeline phase. No-op when no run holds the lock."""
    info = _info
    if info is not None:
        info["phase"] = phase


def snapshot() -> dict | None:
    """Copy of the current run's {trigger, started_at, phase}, or None when idle."""
    info = _info
    return dict(info) if info is not None else None


def last_result() -> dict | None:
    """Outcome of the most recent run that finished in this process, or None.

    Unlike the DB, this also covers runs that trained nothing (status="skipped").
    It is held in memory only, so it is None again after a restart.
    """
    result = _last_result
    return dict(result) if result is not None else None


def model_in_use() -> bool:
    """True while the pipeline is generating or evaluating with the inference model."""
    info = _info
    return info is not None and info["phase"] in _MODEL_PHASES
