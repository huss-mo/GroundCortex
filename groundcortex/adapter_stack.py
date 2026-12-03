"""Adapter stacking bookkeeping (GROUNDCORTEX_ADAPTER_STACK_DEPTH).

With depth 0 (the default) every adapter is trained and served over the base
model only, and nothing in this module changes how an adapter is loaded.

With depth d >= 1 a new adapter is trained on top of up to the last d previous
adapters, which stay frozen. Its stack is the active adapter's recorded stack
plus the active adapter itself, keeping the last d entries:

    depth 2:  A1 []   A2 [A1]   A3 [A1, A2]   A4 [A2, A3]

Serving A4 loads base + A2 + A3 + A4, exactly what A4 was trained on. An
adapter is always loaded with exactly its recorded stack, and only while the
current depth setting equals the depth it was trained with.
"""
from __future__ import annotations

import functools
import logging
import platform
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from groundcortex.buffer.db import Database
    from groundcortex.config import GroundCortexConfig
    from groundcortex.pipeline.models import Sweep, TrainingRun

logger = logging.getLogger(__name__)

ENV_VAR = "GROUNDCORTEX_ADAPTER_STACK_DEPTH"


class AdapterStackError(RuntimeError):
    """An adapter cannot be loaded or removed because of its adapter stack."""


def stacking_supported(config: "GroundCortexConfig") -> bool:
    """Adapter stacking is implemented on the MLX backend only."""
    return bool(config.use_qlora and platform.system() == "Darwin")


def require_supported_backend(config: "GroundCortexConfig") -> None:
    """Raise when stacking is configured on a backend that does not support it."""
    if config.adapter_stack_depth > 0 and not stacking_supported(config):
        raise AdapterStackError(
            f"{ENV_VAR}={config.adapter_stack_depth} is only supported on the MLX "
            "backend (macOS with GROUNDCORTEX_USE_QLORA=true). "
            f"Set {ENV_VAR}=0 on this backend."
        )


def compute_stack(
    active_run: "TrainingRun | None", depth: int, model_name: str | None = None,
) -> list[str]:
    """Run ids (oldest first) a new adapter is trained on top of.

    Returns [] for depth 0, when no adapter is active, or when the active
    adapter belongs to a different base model.
    """
    if depth <= 0 or active_run is None:
        return []
    if model_name is not None and active_run.model_name != model_name:
        return []
    return (list(active_run.adapter_stack) + [active_run.id])[-depth:]


def mismatch_message(version: str, trained_depth: int, current_depth: int) -> str:
    return (
        f"Adapter {version} was trained with {ENV_VAR}={trained_depth}, "
        f"but the current setting is {current_depth}. "
        f"Set it back to {trained_depth}, or activate an adapter trained with "
        f"depth {current_depth}."
    )


def check_depth(run: "TrainingRun", config: "GroundCortexConfig") -> None:
    """Raise AdapterStackError when run was trained with a different depth."""
    if run.stack_depth != config.adapter_stack_depth:
        raise AdapterStackError(
            mismatch_message(run.version, run.stack_depth, config.adapter_stack_depth)
        )


def check_sweep_depth(sweep: "Sweep", config: "GroundCortexConfig") -> None:
    """Raise when an unfinished sweep was started with a different depth."""
    if sweep.stack_depth != config.adapter_stack_depth:
        raise AdapterStackError(
            f"The unfinished consolidation {sweep.id[:8]} was started with "
            f"{ENV_VAR}={sweep.stack_depth}, but the current setting is "
            f"{config.adapter_stack_depth}. Set it back to {sweep.stack_depth} to "
            "resume it, or run `groundcortex --clean` (server stopped) to discard it."
        )


def _has_weights(path: str) -> bool:
    p = Path(path) if path else None
    return bool(p and p.is_dir() and any(p.glob("*.safetensors")))


def resolve_stack_paths(stack: list[str], db: "Database", owner: str) -> list[str]:
    """Adapter directories of the stack members (oldest first).

    Raises AdapterStackError naming the member when its training run is
    missing or deleted, or when its files are gone.
    """
    paths: list[str] = []
    for run_id in stack:
        member = db.get_run_by_id(run_id)
        if member is None:
            raise AdapterStackError(
                f"Adapter {owner} is stacked on adapter run {run_id}, which no longer "
                "exists in the database. It cannot be loaded."
            )
        if member.status == "deleted":
            raise AdapterStackError(
                f"Adapter {owner} is stacked on adapter {member.version}, which was "
                "deleted. It cannot be loaded."
            )
        if not _has_weights(member.adapter_path):
            raise AdapterStackError(
                f"Adapter {owner} is stacked on adapter {member.version}, whose files "
                f"are missing at '{member.adapter_path}'. It cannot be loaded."
            )
        paths.append(member.adapter_path)
    return paths


def load_run_adapter(
    manager, run: "TrainingRun", db: "Database", config: "GroundCortexConfig",
    version: str | None = None,
) -> None:
    """Load a trained adapter into the inference manager with its recorded stack.

    Checks the depth first. An adapter with an empty stack is loaded exactly
    as without stacking: manager.load_adapter(path, version).
    """
    version = version or run.version
    check_depth(run, config)
    if not run.adapter_stack:
        manager.load_adapter(run.adapter_path, version)
        return
    paths = resolve_stack_paths(run.adapter_stack, db, version)
    manager.load_adapter(run.adapter_path, version, stack_paths=paths)


def train_fn(trainer, stack_paths: list[str], anchor_examples: list[dict] | None = None,
             rehearsal_mask: list[bool] | None = None):
    """trainer.train, with the frozen stack (and stack anchors) bound when there are any.

    Without anchors and a rehearsal mask this is exactly the call used before
    either existed; both are only passed together with a non-empty stack. The
    rehearsal mask (GROUNDCORTEX_STACK_REHEARSE_STANDALONE) is passed only
    when it marks at least one dataset row.
    """
    if not stack_paths:
        return trainer.train
    kwargs: dict = {"stack_paths": list(stack_paths)}
    if anchor_examples:
        kwargs["anchor_examples"] = list(anchor_examples)
    if rehearsal_mask and any(rehearsal_mask):
        kwargs["rehearsal_mask"] = [bool(m) for m in rehearsal_mask]
    return functools.partial(trainer.train, **kwargs)


def anchor_examples(db: "Database", stack: list[str], scope_ids: list[str]) -> list[dict]:
    """Stack-anchor examples (GROUNDCORTEX_STACK_ANCHOR_WEIGHT): one per old fact.

    Facts are matched by ``chunk_uid`` (the hash of the chunk text), not by
    experience id, because re-ingesting a changed file gives every chunk of it
    a new experience id. A fact held by a frozen stack member (an experience in
    its lineage, ``experience_ids``) is anchored only when

    * its chunk_uid is still carried by a current (pending or trained)
      experience - the fact still exists unchanged; an edited or deleted fact
      is never anchored, and
    * no experience in the current training scope carries that chunk_uid -
      a fact being retrained this cycle (under any experience id) is not
      anchored.

    Each chunk_uid is anchored once across all stack members. The anchor is
    the frozen experience's own primary training Q&A: the first training row of
    the most recent run that trained it (``Database.get_cached_examples``,
    which never returns a validation probe); when several frozen experiences
    carry the chunk_uid, the first one with stored training rows is used.
    Facts without stored training rows are skipped.
    Returns ``[{"messages": [...]}, ...]``, oldest stack member first.
    """
    scope_uids = {e.chunk_uid for e in db.get_experiences(list(scope_ids))}
    by_uid: dict[str, list[str]] = {}  # chunk_uid -> frozen experience ids, in stack order
    for run_id in stack:
        member = db.get_run_by_id(run_id)
        if member is None:
            continue
        for exp in db.get_experiences(list(member.experience_ids)):
            uid = exp.chunk_uid
            if uid is None or uid in scope_uids:
                continue
            ids = by_uid.setdefault(uid, [])
            if exp.id not in ids:
                ids.append(exp.id)
    current = db.current_chunk_uids(list(by_uid))
    held = {uid: ids for uid, ids in by_uid.items() if uid in current}
    first: dict[str, list[dict]] = {}
    for row in db.get_cached_examples([eid for ids in held.values() for eid in ids]):
        if row.variant != "validation" and row.experience_id not in first:
            first[row.experience_id] = row.messages
    anchors: list[dict] = []
    for ids in held.values():
        eid = next((e for e in ids if e in first), None)
        if eid is not None:
            anchors.append({"messages": first[eid]})
    return anchors


def rehearsal_experience_ids(db: "Database", stack: list[str], scope_ids: list[str]) -> set[str]:
    """In-scope experiences a frozen stack member already holds (standalone rehearsal).

    The complement of ``anchor_examples``' rule: an experience in the current
    training scope is a rehearsal experience when its ``chunk_uid`` is carried
    by an experience in the lineage (``experience_ids``) of some frozen stack
    member and is still current (pending or trained). Facts are matched by
    chunk_uid, not by experience id, so a fact re-ingested unchanged under a
    new id is still a rehearsal experience; an edited fact (new chunk_uid) is
    not. Used by GROUNDCORTEX_STACK_REHEARSE_STANDALONE.
    """
    scope = db.get_experiences(list(scope_ids))
    scope_uids = {e.chunk_uid for e in scope if e.chunk_uid is not None}
    frozen_uids: set[str] = set()
    for run_id in stack:
        member = db.get_run_by_id(run_id)
        if member is None:
            continue
        for exp in db.get_experiences(list(member.experience_ids)):
            if exp.chunk_uid in scope_uids:
                frozen_uids.add(exp.chunk_uid)
    current = db.current_chunk_uids(sorted(frozen_uids))
    return {e.id for e in scope if e.chunk_uid in current}


def deletion_blockers(db: "Database", run: "TrainingRun") -> list[str]:
    """Human-readable list of what still needs run as a stack member."""
    blockers = [r.version for r in db.find_stack_dependents(run.id) if r.id != run.id]
    blockers += [
        f"unfinished consolidation {s.id[:8]}"
        for s in db.find_running_sweeps_stacked_on(run.id)
    ]
    return blockers


def deletion_refusal(run: "TrainingRun", blockers: list[str]) -> str:
    return (
        f"Adapter {run.version} is part of the adapter stack of: {', '.join(blockers)}. "
        "Delete those adapters first."
    )
