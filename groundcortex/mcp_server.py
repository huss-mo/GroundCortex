from __future__ import annotations

import asyncio
import logging
from typing import TYPE_CHECKING

from fastmcp import FastMCP

from groundcortex import run_state
from groundcortex.config import GroundCortexConfig

if TYPE_CHECKING:
    from groundcortex.buffer.db import Database
    from groundcortex.consolidator import run_consolidation as _run_consolidation
    from groundcortex.inference.manager import InferenceManager

logger = logging.getLogger(__name__)

# How long trigger_consolidation waits for the run before answering "started".
# Long enough for a run that finds nothing new to report "skipped" directly,
# short enough to stay well inside any MCP client's tool-call timeout.
_TRIGGER_WAIT_SECONDS = 10.0

# The event loop only keeps weak references to tasks, so a background run is
# held here until it finishes or it could be garbage-collected mid-training.
_background_tasks: set[asyncio.Task] = set()


def build_mcp_server(
    config: GroundCortexConfig,
    db: "Database",
    inference_manager: "InferenceManager",
    request_logger=None,
) -> FastMCP:
    """Construct the FastMCP server with tools gated by GROUNDCORTEX_MCP_EXPOSED_TOOLS."""

    mcp = FastMCP("GroundCortex")

    exposed = set(config.mcp_exposed_tools)

    # ── Tool definitions ───────────────────────────────────────────────────────

    async def _trigger_consolidation() -> dict:
        """Call this after new knowledge has been written to source files.

        Reads all configured sources, detects changes via SHA-256 hash comparison,
        trains a new adapter from the current knowledge state if any pending content
        exists, and immediately hot-swaps it into the inference server.

        Returns status="skipped" if nothing has changed since the last run - safe to
        call redundantly. Returns status="already_running" straight away if another
        run (cron, CLI or MCP) is in progress.

        Training takes minutes, so this call does not wait for it. If the run is
        still going after a few seconds it returns status="started" and the run
        continues in the background. Then poll get_status until
        training_in_progress is false and read last_result for the outcome
        (status "complete", "no-pass", "skipped" or "failed").

        Source changes are only detected by this call, so pending_count=0 in
        get_status does not mean there is nothing new to learn.
        """
        from groundcortex.consolidator import run_consolidation

        async def _run() -> dict:
            try:
                return await run_consolidation("mcp", db, config, inference_manager)
            except Exception as exc:
                logger.exception("Consolidation triggered by MCP failed")
                return {"status": "failed", "message": str(exc)}

        # A task of its own, so the run outlives this request: a client that
        # times out or disconnects must not cancel a training run halfway.
        task = asyncio.create_task(_run())
        _background_tasks.add(task)
        task.add_done_callback(_background_tasks.discard)

        done, _ = await asyncio.wait({task}, timeout=_TRIGGER_WAIT_SECONDS)
        if done:
            return task.result()
        return {
            "status": "started",
            "trigger": "mcp",
            "message": (
                "Consolidation is running in the background. Poll get_status until "
                "training_in_progress is false, then read last_result."
            ),
        }

    async def _get_status() -> dict:
        """Returns the current service state: whether training is running and how
        far it is, the active adapter version, and how the last run ended.

        Use this to check whether a training run is already in progress before
        triggering another, to follow a run's progress, to identify the active
        adapter version, or to inspect why a previous run succeeded or failed.

        - training_in_progress / current_run: current_run.phase is one of
          ingesting, generating (building Q&A examples), training, evaluating,
          finalizing. The model does not answer chat requests while generating
          or evaluating, nor while training if it is offloaded.
        - sweep: trial progress of the unfinished sweep. If training_in_progress
          is false and sweep is not null, a run was interrupted and the next
          trigger resumes it.
        - pending_count: chunks ingested but not yet trained. Sources are only
          read when a consolidation runs, so this is normally 0 between runs.
        - last_result: outcome of the most recent consolidation since the server
          started: trigger, started_at, finished_at, status ("complete",
          "no-pass", "skipped" or "failed") and, when trained, version and
          metrics. Read this after trigger_consolidation returned "started".
          It is null after a restart; last_run and last_sweep persist.
        - last_run: the most recent run. status="complete" means it passed the
          quality gate and (see is_active) was swapped in; status="no-pass"
          means it missed the gate and the previous adapter stayed active.
        - last_sweep: status="failed" with a completed_at later than last_run's
          means every trial of the latest run failed and no adapter was made.
        """
        current_run = run_state.snapshot()

        sweep_progress = None
        active_sweep = db.get_active_sweep()
        if active_sweep is not None:
            trials = db.get_sweep_runs(active_sweep.id)
            in_flight = next(
                (t for t in trials if t.status in ("running", "evaluating")), None
            )
            sweep_progress = {
                "id": active_sweep.id,
                "trials_total": active_sweep.total,
                "trials_finished": sum(t.status in ("complete", "failed") for t in trials),
                "trials_failed": sum(t.status == "failed" for t in trials),
                # 1-based number of the trial being trained or evaluated right now
                "current_trial": in_flight.combo_index + 1 if in_flight else None,
            }

        last_run = db.get_latest_run()
        last_sweep = db.get_latest_finished_sweep()
        return {
            "active_version": inference_manager.get_active_version(),
            "model_name": config.model_name,
            "loaded_adapters": inference_manager.list_loaded_adapters(),
            "training_in_progress": current_run is not None,
            "current_run": current_run,
            "sweep": sweep_progress,
            "pending_count": db.count_pending(),
            "last_result": run_state.last_result(),
            "last_run": {
                "id": last_run.id,
                "version": last_run.version,
                "status": last_run.status,
                "is_active": last_run.is_active,
                "trigger": last_run.trigger,
                "metrics": last_run.metrics,
                "completed_at": last_run.completed_at,
            } if last_run else None,
            "last_sweep": {
                "id": last_sweep.id,
                "status": last_sweep.status,
                "trials_total": last_sweep.total,
                "completed_at": last_sweep.completed_at,
            } if last_sweep else None,
        }

    def _complete_runs_asc(include_no_pass: bool = False):
        """Switchable runs for the current base model, sorted oldest-first."""
        return db.list_switchable_runs(include_no_pass=include_no_pass, model_name=config.model_name)

    async def _list_adapters() -> dict:
        """Lists all successfully trained adapters in chronological order (oldest first).

        Call this before switch_adapter to see what versions exist. Each entry
        includes a pre-computed negative index (-1 = most recent, -2 = one before,
        etc.) that can be passed directly to switch_adapter. Failed training runs
        are excluded from the list.
        """
        runs = _complete_runs_asc()
        n = len(runs)
        versions = [
            {
                "version": r.version,
                "is_active": r.is_active,
                "trigger": r.trigger,
                "created_at": r.created_at,
                "completed_at": r.completed_at,
                "index": i - n,
                "model_name": r.model_name,
            }
            for i, r in enumerate(runs)
        ]
        return {
            "versions": versions,
            "total": n,
            "active_version": inference_manager.get_active_version(),
        }

    async def _switch_adapter(version_id: str, force: bool = False) -> dict:
        """Activates a previously trained adapter by version name or negative index.

        version_id can be a version name (e.g. "v3"), a negative index as a
        string ("-1" = most recent, "-2" = one before, etc.), or "base" to
        unload LoRA and revert to the base model. Call list_adapters first to
        see available versions and their indices.

        By default, only adapters with status="complete" (passed quality gate) are
        eligible. Set force=True to also allow loading adapters with status="no-pass".
        Negative indices respect force: without force, -1 is the latest complete
        adapter; with force, -1 is the latest complete or no-pass adapter.

        Use this to roll back if a recent consolidation produced unexpected results,
        or to compare specific knowledge versions. Cannot be called while training
        is in progress.
        """
        if inference_manager.is_training or run_state.is_running():
            return {"status": "error", "message": "Cannot switch adapter: training in progress."}

        if version_id.lower() == "base":
            previous = inference_manager.get_active_version()
            inference_manager.unload_adapter()
            db.unset_active_run()
            return {"status": "ok", "active_version": None, "previous_version": previous}

        # Resolve negative index to a concrete run
        run = None
        try:
            idx = int(version_id)
            if idx < 0:
                switchable = _complete_runs_asc(include_no_pass=force)
                if abs(idx) > len(switchable):
                    return {
                        "status": "error",
                        "message": f"Index {idx} out of range: only {len(switchable)} version(s) exist.",
                    }
                run = switchable[idx]
                version_id = run.version
        except ValueError:
            pass  # not an integer - fall through to version-name lookup

        if run is None:
            run = db.get_run_by_version(version_id)
        if run is None:
            return {"status": "error", "message": f"No training run found for version '{version_id}'."}

        if run.model_name != config.model_name:
            return {
                "status": "error",
                "message": (
                    f"Adapter '{version_id}' was trained on '{run.model_name}', "
                    f"current model is '{config.model_name}'. "
                    "Adapters cannot be loaded across different base models."
                ),
            }

        if run.status == "no-pass" and not force:
            metrics = run.metrics or {}
            recall = metrics.get("recall_pct", 0.0)
            sanity = metrics.get("sanity_pct", 0.0)
            return {
                "status": "error",
                "message": (
                    f"Adapter '{version_id}' did not pass the quality gate "
                    f"(recall: {recall:.0%}, sanity: {sanity:.0%}). "
                    "Use force=True to load it anyway."
                ),
            }
        if run.status not in ("complete", "no-pass"):
            return {"status": "error", "message": f"Version '{version_id}' cannot be loaded (status: {run.status})."}

        from groundcortex.adapter_stack import AdapterStackError, check_depth, load_run_adapter
        try:
            check_depth(run, config)
        except AdapterStackError as exc:
            return {"status": "error", "message": str(exc)}

        current = inference_manager.get_active_version()
        if version_id == current:
            return {"status": "ok", "active_version": version_id, "previous_version": version_id, "noop": True}

        loaded = inference_manager.list_loaded_adapters()
        if version_id not in loaded:
            try:
                load_run_adapter(inference_manager, run, db, config, version_id)
            except AdapterStackError as exc:
                return {"status": "error", "message": str(exc)}

        inference_manager.set_active(version_id)
        db.set_active_run(run.id)

        return {
            "status": "ok",
            "active_version": version_id,
            "previous_version": current,
        }

    # ── Conditional tool registration ─────────────────────────────────────────

    _all_tools = {
        "trigger_consolidation": (_trigger_consolidation, "Ingest sources and train a new LoRA if anything changed."),
        "get_status": (_get_status, "Return active adapter, pending count, and last run info."),
        "list_adapters": (_list_adapters, "List all trained adapters with their version names and negative indices."),
        "switch_adapter": (_switch_adapter, "Activate a trained adapter by version name (e.g. 'v2'), negative index (-1 = latest), or 'base' to unload LoRA."),
    }

    def _wrap_with_logging(name, fn):
        import functools
        from groundcortex.request_logger import log_event

        @functools.wraps(fn)
        async def _logged(*args, **kwargs):
            log_event(request_logger, "TOOL_CALL", {"tool": name, "args": kwargs})
            result = await fn(*args, **kwargs)
            log_event(request_logger, "TOOL_RESULT", {"tool": name, "result": result})
            return result
        return _logged

    for name, (fn, _description) in _all_tools.items():
        if name in exposed:
            mcp.tool(name=name)(_wrap_with_logging(name, fn) if request_logger else fn)
            logger.info("MCP tool registered: %s", name)
        else:
            logger.info("MCP tool excluded by config: %s", name)

    return mcp
