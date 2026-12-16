"""Hyperparameter sweep engine.

Called by run_consolidation() to execute a cartesian-product sweep over
training parameters. A single-value config is a sweep of size 1 — one
consistent code path throughout.
"""
from __future__ import annotations

import asyncio
import itertools
import logging
import shutil
from datetime import datetime, timezone
from pathlib import Path
from typing import TYPE_CHECKING

from groundcortex import run_state
from groundcortex.adapter_stack import (
    anchor_examples,
    check_sweep_depth,
    compute_stack,
    load_run_adapter,
    rehearsal_experience_ids,
    require_supported_backend,
    resolve_stack_paths,
    train_fn,
)
from groundcortex.buffer.db import Database
from groundcortex.config import GroundCortexConfig
from groundcortex.ingestion.file_adapter import FileAdapter
from groundcortex.pipeline.curriculum import CurriculumManager
from groundcortex.pipeline.models import Sweep, SweepRun, TrainingRun
from groundcortex.pipeline.scope import DEFAULT_SCOPE, ScopeStrategy
from groundcortex.training.trainer import create_trainer

if TYPE_CHECKING:
    from groundcortex.inference.manager import InferenceManager

logger = logging.getLogger(__name__)


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _build_grid(config: GroundCortexConfig) -> list[dict]:
    """Return the cartesian product of all sweepable training parameters."""
    keys = [
        "learning_rate", "epochs", "rank", "alpha",
        "batch_size", "gradient_accumulation", "num_lora_layers",
    ]
    return [
        dict(zip(keys, combo))
        for combo in itertools.product(*[getattr(config, k) for k in keys])
    ]


def _ingest_sources(config: GroundCortexConfig, db: Database) -> int:
    """Run every configured ingestion adapter. Returns the number of new experiences.

    Blocking (file reads and HTTP fetches), so run_sweep() calls it in a thread.
    """
    new_from_files = FileAdapter(config, db).ingest()

    remote_new: list = []
    if config.remote_source_urls:
        from groundcortex.ingestion.remote_adapter import RemoteFileAdapter
        remote_new = RemoteFileAdapter(config, db).ingest()

    owui_new: list = []
    if config.openwebui_knowledge_ids:
        from groundcortex.ingestion.openwebui_adapter import OpenWebUIAdapter
        owui_new = OpenWebUIAdapter(config, db).ingest()

    return len(new_from_files) + len(remote_new) + len(owui_new)


def _rehearsal_mask(
    db: Database, stack: list[str], scope_ids: list[str],
    row_experience_ids: list[str | None], n_rows: int,
) -> list[bool] | None:
    """Per dataset row: True when it is a training row of a rehearsal experience.

    Rehearsal experiences come from ``rehearsal_experience_ids``. Regularization
    rows (no experience id) are never rehearsal rows; validation probes are
    never in the dataset. Returns None when no row is a rehearsal row.
    """
    if len(row_experience_ids) != n_rows:
        raise RuntimeError(
            f"Standalone rehearsal: {len(row_experience_ids)} row experience id(s) "
            f"for a dataset of {n_rows} row(s)"
        )
    ids = rehearsal_experience_ids(db, stack, scope_ids)
    mask = [eid is not None and eid in ids for eid in row_experience_ids]
    facts = {eid for eid, m in zip(row_experience_ids, mask) if m}
    logger.info(
        "Standalone rehearsal: %d example(s) from %d fact(s) trained with the frozen stack off",
        sum(mask), len(facts),
    )
    return mask if any(mask) else None


async def run_sweep(
    trigger: str,
    db: Database,
    config: GroundCortexConfig,
    inference_manager: "InferenceManager | None" = None,
    scope_strategy: ScopeStrategy | None = None,
) -> dict:
    """Run (or resume) a hyperparameter sweep and return a status dict.

    scope_strategy chooses the experiences to train on (default: all pending +
    trained). A resumed sweep reuses the scope recorded when it started.
    """
    loop = asyncio.get_running_loop()
    generate_fn = inference_manager.generate_base if inference_manager is not None else None
    strategy = scope_strategy if scope_strategy is not None else DEFAULT_SCOPE
    if config.adapter_stack_depth > 0:
        require_supported_backend(config)
    # Frozen adapters (directories, oldest first) every trial of this sweep is
    # trained, evaluated and served on top of. Empty at stack depth 0.
    stack_paths: list[str] = []

    # ------------------------------------------------------------------
    # A. Resume or start
    # ------------------------------------------------------------------
    active_sweep = db.get_active_sweep()
    is_resume = active_sweep is not None

    if is_resume:
        sweep = active_sweep
        check_sweep_depth(sweep, config)
        if sweep.adapter_stack:
            stack_paths = resolve_stack_paths(sweep.adapter_stack, db, "being trained")
        sweep_runs = db.get_sweep_runs(sweep.id)
        logger.info("Resuming sweep %s (%d/%d trials)", sweep.id[:8], sweep.total, sweep.total)

        # Rebuild dataset (curriculum uses cached training_examples from DB).
        # build() generates Q&A with the model for any pending experience, so it
        # runs in a thread to keep the event loop (both servers) responsive.
        run_state.set_phase("generating")
        curriculum = CurriculumManager(db, generate_fn)
        scope_ids = sweep.scope_ids
        if scope_ids is None:
            dataset, all_rows, val_rows = await loop.run_in_executor(
                None, curriculum.build, sweep.id
            )
        else:
            dataset, all_rows, val_rows = await loop.run_in_executor(
                None, lambda: curriculum.build(sweep.id, train_ids=scope_ids)
            )

        # Handle any experiences that became pending after the sweep started
        scope = db.get_training_scope()
        new_pending_ids = [e.id for e in scope if e.status == "pending"]
        if new_pending_ids:
            new_pending_set = set(new_pending_ids)
            new_training = [r for r in all_rows if r.experience_id in new_pending_set]
            new_val = [r for r in val_rows if r.experience_id in new_pending_set]
            db.save_training_examples(new_training)
            if new_val:
                db.save_training_examples(new_val)
            db.mark_trained(new_pending_ids, sweep.id)
            scope = db.get_training_scope()

        experience_ids = [e.id for e in scope] if scope_ids is None else list(scope_ids)

    else:
        # ------------------------------------------------------------------
        # B. Ingest
        # ------------------------------------------------------------------
        run_state.set_phase("ingesting")
        total_new = await loop.run_in_executor(None, _ingest_sources, config, db)
        logger.info("Ingestion complete. New pending experiences: %d", total_new)

        requeued = db.requeue_failed_sweep_experiences()
        if requeued:
            logger.info(
                "Retrying %d experience(s) from an earlier run in which every trial failed.",
                requeued,
            )

        pending_now = db.count_pending()
        if pending_now == 0 and not strategy.runs_without_pending:
            logger.info("No pending experiences — skipping training.")
            return {
                "status": "skipped",
                "reason": "no_pending",
                "new_experiences": 0,
                "total_pending": 0,
            }

        # ------------------------------------------------------------------
        # C. Build training examples ONCE, shared across all trials
        # ------------------------------------------------------------------
        grid = _build_grid(config)
        sweep = Sweep(param_grid=grid, total=len(grid))
        if config.adapter_stack_depth > 0:
            sweep.stack_depth = config.adapter_stack_depth
            sweep.adapter_stack = compute_stack(
                db.get_active_run(), config.adapter_stack_depth, config.model_name,
            )
            if sweep.adapter_stack:
                stack_paths = resolve_stack_paths(sweep.adapter_stack, db, "being trained")
            logger.info(
                "Adapter stack depth %d: training on top of %d frozen adapter(s)",
                config.adapter_stack_depth, len(sweep.adapter_stack),
            )

        # Scope selection: the default strategy returns None (all pending +
        # trained); another strategy returns an explicit list of experience ids.
        # A custom strategy may score candidates with the inference model (the
        # controller calls generate_base and answer_nll), so chat requests are
        # refused from here, the same as during Q&A generation.
        if strategy is not DEFAULT_SCOPE:
            run_state.set_phase("generating")
        scope_ids = await loop.run_in_executor(None, strategy.select, db, sweep.id)
        skip_reason = None
        if scope_ids is not None and not scope_ids:
            skip_reason = "empty_scope"
        elif pending_now == 0:
            # Only reachable for strategies that run without pending experiences.
            if scope_ids is None:
                skip_reason = "no_pending"
            elif strategy.scope_unchanged(db, scope_ids):
                skip_reason = "scope_unchanged"
        if skip_reason is not None:
            logger.info("Scope strategy '%s': %s — skipping training.", strategy.name, skip_reason)
            # Record the cycle (no trials) so cycle-based policies can count it.
            sweep.scope_ids = list(scope_ids or [])
            sweep.status = "complete"
            sweep.completed_at = _now()
            db.create_sweep(sweep)
            return {
                "status": "skipped",
                "reason": skip_reason,
                "new_experiences": total_new,
                "total_pending": db.count_pending(),
            }
        sweep.scope_ids = scope_ids
        db.create_sweep(sweep)

        sweep_runs = [
            db.create_sweep_run(SweepRun(sweep_id=sweep.id, combo_index=i, params=combo))
            for i, combo in enumerate(grid)
        ]

        # Q&A generation is the long model-bound step before training. Run it in
        # a thread so the event loop (both servers) stays responsive.
        run_state.set_phase("generating")
        curriculum = CurriculumManager(db, generate_fn)
        if scope_ids is None:
            dataset, all_rows, val_rows = await loop.run_in_executor(
                None, curriculum.build, sweep.id
            )
        else:
            dataset, all_rows, val_rows = await loop.run_in_executor(
                None, lambda: curriculum.build(sweep.id, train_ids=scope_ids)
            )

        scope = db.get_training_scope()
        pending_ids = [e.id for e in scope if e.status == "pending"]
        experience_ids = [e.id for e in scope] if scope_ids is None else list(scope_ids)

        db.save_training_examples(all_rows)
        if val_rows:
            db.save_training_examples(val_rows)
        db.mark_trained(pending_ids, sweep.id)

    logger.info("Sweep %s: running %d trial(s)", sweep.id[:8], sweep.total)

    # Stack anchoring (GROUNDCORTEX_STACK_ANCHOR_WEIGHT > 0): anchor examples of
    # the frozen stack's experiences that are not in this run's scope. Only
    # computed when there is a frozen stack; otherwise training is unchanged.
    anchors: list[dict] = []
    if config.stack_anchor_weight > 0:
        if stack_paths:
            anchors = anchor_examples(db, list(sweep.adapter_stack), list(experience_ids))
            logger.info(
                "Stack anchoring (weight %g): %d anchor example(s) from the frozen stack",
                config.stack_anchor_weight, len(anchors),
            )
        else:
            logger.info(
                "Stack anchoring (weight %g) ignored: no frozen adapter stack",
                config.stack_anchor_weight,
            )

    # Standalone rehearsal (GROUNDCORTEX_STACK_REHEARSE_STANDALONE): the dataset
    # rows of in-scope experiences a frozen adapter already holds are trained
    # with the frozen stack off. Only computed when there is a frozen stack;
    # otherwise training is unchanged.
    rehearsal_mask: list[bool] | None = None
    if config.stack_rehearse_standalone:
        if stack_paths:
            rehearsal_mask = _rehearsal_mask(
                db, list(sweep.adapter_stack), list(experience_ids),
                curriculum.dataset_experience_ids, len(dataset),
            )
        else:
            logger.info("Standalone rehearsal ignored: no frozen adapter stack")

    # ------------------------------------------------------------------
    # D. Trial loop
    # ------------------------------------------------------------------
    # Snapshot the currently active adapter so we can restore it on failure.
    prev_run: TrainingRun | None = None
    if inference_manager is not None and config.offload_during_training:
        prev_run = db.get_active_run()

    # Per-probe quality-gate results per trial, logged for the winner.
    trial_probes: dict[str, list[dict]] = {}

    for sweep_run in sweep_runs:
        if sweep_run.status not in ("pending", "evaluating"):
            continue

        combo = sweep_run.params
        trial_config = config.for_trial(combo)
        adapter_version = f"sweep_{sweep.id[:8]}_t{sweep_run.combo_index}"

        try:
            if sweep_run.status == "pending":
                run_state.set_phase("training")
                db.update_sweep_run(sweep_run.id, status="running")

                if inference_manager is not None and config.offload_during_training:
                    inference_manager.offload()

                trainer = create_trainer(trial_config)
                try:
                    adapter_path = await loop.run_in_executor(
                        None, train_fn(trainer, stack_paths, anchors, rehearsal_mask),
                        dataset, adapter_version,
                    )
                except Exception as exc:
                    logger.warning(
                        "Sweep %s trial %d training failed: %s",
                        sweep.id[:8], sweep_run.combo_index, exc,
                    )
                    db.update_sweep_run(sweep_run.id, status="failed", completed_at=_now())
                    if inference_manager is not None and config.offload_during_training:
                        await loop.run_in_executor(None, inference_manager.load_base)
                        if prev_run is not None and prev_run.adapter_path:
                            try:
                                load_run_adapter(inference_manager, prev_run, db, config)
                                inference_manager.set_active(prev_run.version)
                            except Exception:
                                pass
                    continue

                # From here the pipeline drives the inference model (the evaluator
                # activates the trial adapter), so chat requests are refused.
                run_state.set_phase("evaluating")

                if inference_manager is not None and config.offload_during_training:
                    await loop.run_in_executor(None, inference_manager.load_base)

                # Set 'evaluating' before eval so a crash here resumes from eval,
                # not re-training.
                db.update_sweep_run(
                    sweep_run.id, status="evaluating", adapter_path=adapter_path
                )

            else:
                # Resuming from 'evaluating': training already done, adapter on disk.
                run_state.set_phase("evaluating")
                adapter_path = sweep_run.adapter_path  # type: ignore[assignment]

            if not adapter_path or not Path(adapter_path).exists():
                logger.warning(
                    "Sweep %s trial %d: adapter not found at '%s' — marking failed",
                    sweep.id[:8], sweep_run.combo_index, adapter_path,
                )
                db.update_sweep_run(sweep_run.id, status="failed", completed_at=_now())
                continue

            if config.eval_enabled:
                from groundcortex.evaluation.evaluator import evaluate_adapter
                eval_args = (
                    adapter_path, adapter_version, experience_ids,
                    db, inference_manager, config,
                )
                if stack_paths:
                    eval_args += (stack_paths,)
                try:
                    eval_result = await loop.run_in_executor(
                        None, evaluate_adapter, *eval_args,
                    )
                except Exception as exc:
                    logger.warning(
                        "Sweep %s trial %d evaluation failed: %s",
                        sweep.id[:8], sweep_run.combo_index, exc,
                    )
                    db.update_sweep_run(sweep_run.id, status="failed", completed_at=_now())
                    continue

                trial_probes[sweep_run.id] = list(getattr(eval_result, "probes", None) or [])
                db.update_sweep_run(
                    sweep_run.id,
                    status="complete",
                    recall_pct=eval_result.recall_pct,
                    sanity_pct=eval_result.sanity_pct,
                    completed_at=_now(),
                )
                logger.info(
                    "Sweep %s trial %d: recall=%.0f%% sanity=%.0f%%",
                    sweep.id[:8], sweep_run.combo_index,
                    eval_result.recall_pct * 100, eval_result.sanity_pct * 100,
                )
            else:
                db.update_sweep_run(
                    sweep_run.id,
                    status="complete",
                    recall_pct=1.0,
                    sanity_pct=1.0,
                    completed_at=_now(),
                )

        except Exception as exc:
            logger.exception(
                "Sweep %s trial %d unexpected failure: %s",
                sweep.id[:8], sweep_run.combo_index, exc,
            )
            db.update_sweep_run(sweep_run.id, status="failed", completed_at=_now())

    # ------------------------------------------------------------------
    # E. Finalize: pick winner, register in training_runs, activate
    # ------------------------------------------------------------------
    run_state.set_phase("finalizing")
    final_runs = db.get_sweep_runs(sweep.id)
    completed = [r for r in final_runs if r.status == "complete"]

    if not completed:
        db.update_sweep(sweep.id, status="failed", completed_at=_now())
        logger.warning("Sweep %s: all trials failed.", sweep.id[:8])
        return {"status": "failed", "sweep_id": sweep.id}

    winner = max(completed, key=lambda r: (r.recall_pct or 0.0, r.sanity_pct or 0.0))
    passed = (
        (winner.recall_pct or 0.0) >= config.eval_validation_threshold
        and (winner.sanity_pct or 0.0) >= config.eval_sanity_threshold
    ) if config.eval_enabled else True

    version = db.next_version()
    run = TrainingRun(
        version=version,
        trigger=trigger,  # type: ignore[arg-type]
        adapter_path=winner.adapter_path or "",
        experience_ids=experience_ids,
        hyperparams=winner.params,
        model_name=config.model_name,
        metrics={
            "recall_pct": winner.recall_pct or 0.0,
            "sanity_pct": winner.sanity_pct or 0.0,
        },
        status="complete" if passed else "no-pass",
        completed_at=_now(),
        stack_depth=sweep.stack_depth,
        adapter_stack=list(sweep.adapter_stack),
    )
    db.create_training_run(run)

    # Per-experience longitudinal eval log (one row per recall probe of the winner).
    probes = trial_probes.get(winner.id, [])
    if probes:
        ts = _now()
        db.add_experience_evals([
            {**p, "run_id": run.id, "ts": ts} for p in probes if p.get("experience_id")
        ])

    if passed:
        db.set_active_run(run.id)
        if inference_manager is not None:
            loaded = inference_manager.list_loaded_adapters()
            if version not in loaded:
                if stack_paths:
                    inference_manager.load_adapter(
                        winner.adapter_path, version, stack_paths=stack_paths,
                    )
                else:
                    inference_manager.load_adapter(winner.adapter_path, version)
            inference_manager.set_active(version)
            logger.info("Hot-swapped to adapter %s (sweep winner trial %d)", version, winner.combo_index)

    # Delete non-winning trial adapters to reclaim disk space
    for r in completed:
        if r.id != winner.id and r.adapter_path:
            shutil.rmtree(r.adapter_path, ignore_errors=True)

    db.update_sweep(sweep.id, status="complete", completed_at=_now())

    if strategy is not DEFAULT_SCOPE:
        try:
            strategy.after_run(db, run_id=run.id, scope_ids=sweep.scope_ids, passed=passed)
        except Exception:
            logger.exception("Scope strategy '%s' after_run failed", strategy.name)

    metrics = {
        "recall_pct": winner.recall_pct or 0.0,
        "sanity_pct": winner.sanity_pct or 0.0,
    }
    logger.info(
        "Sweep %s complete. Winner: trial %d → %s  recall=%.0f%%  sanity=%.0f%%",
        sweep.id[:8], winner.combo_index, version,
        (winner.recall_pct or 0.0) * 100, (winner.sanity_pct or 0.0) * 100,
    )
    result = {
        "status": "complete" if passed else "no-pass",
        "version": version,
        "run_id": run.id,
        "metrics": metrics,
        "adapter_path": winner.adapter_path,
        "sweep_id": sweep.id,
        "trials_total": sweep.total,
        "trials_completed": len(completed),
        "winner_trial": winner.combo_index,
        "winner_params": winner.params,
    }
    if sweep.scope_ids is not None:
        result["scope"] = {"strategy": strategy.name, "experiences": len(sweep.scope_ids)}
    return result
