from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field
from datetime import datetime, timezone
import uuid


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _uuid() -> str:
    return str(uuid.uuid4())


class Experience(BaseModel):
    id: str = Field(default_factory=_uuid)
    source: str                                   # e.g. "file:/path/to/file.md" or "http://..."
    raw_content: str
    entities: list[str] = Field(default_factory=list)
    content_hash: str                             # SHA-256 of raw_content
    status: Literal["pending", "trained", "superseded"] = "pending"
    run_id: str | None = None                     # FK → TrainingRun.id
    created_at: str = Field(default_factory=_now)
    # Stable text identity: groundcortex.identity.chunk_uid of the experience BODY
    # (the split chunk without the prepended heading chain). Same text => same uid
    # across ingestion snapshots, line endings and Unicode forms.
    chunk_uid: str | None = None


class TrainingExample(BaseModel):
    id: str = Field(default_factory=_uuid)
    run_id: str
    experience_id: str | None = None              # None for regularization rows
    variant: Literal[
        "direct", "negative", "scenario", "comparative", "reasoning", "regularization",
        "generated", "validation",
    ]
    messages: list[dict]                          # [{role, content}, ...]


class TrainingRun(BaseModel):
    id: str = Field(default_factory=_uuid)
    version: str                                  # "v1", "v2", ...
    trigger: Literal["mcp", "cron", "manual", "cli"]
    adapter_path: str
    experience_ids: list[str] = Field(default_factory=list)
    hyperparams: dict = Field(default_factory=dict)
    model_name: str                               # base model this adapter was trained on
    metrics: dict | None = None                   # {recall_pct, reasoning_pct, sanity_score}
    status: Literal["training", "evaluating", "complete", "failed", "deleted", "no-pass"] = "training"
    is_active: bool = False
    created_at: str = Field(default_factory=_now)
    completed_at: str | None = None
    # Adapter stacking: GROUNDCORTEX_ADAPTER_STACK_DEPTH used to train this
    # adapter, and the run ids of the frozen adapters it was trained on top of
    # (oldest first). The adapter is always loaded with exactly this stack.
    stack_depth: int = 0
    adapter_stack: list[str] = Field(default_factory=list)


class Sweep(BaseModel):
    id: str = Field(default_factory=_uuid)
    status: Literal["running", "complete", "failed"] = "running"
    param_grid: list[dict] = Field(default_factory=list)  # all combos
    total: int = 0
    created_at: str = Field(default_factory=_now)
    completed_at: str | None = None
    # Explicit training scope chosen by a scope strategy (experience ids), or
    # None for the default scope (all pending + trained experiences).
    scope_ids: list[str] | None = None
    # Adapter stacking: every trial of this sweep is trained on the same frozen
    # stack (run ids, oldest first), chosen when the sweep starts. The winning
    # training run records the same depth and stack.
    stack_depth: int = 0
    adapter_stack: list[str] = Field(default_factory=list)


class SweepRun(BaseModel):
    id: str = Field(default_factory=_uuid)
    sweep_id: str
    combo_index: int
    params: dict = Field(default_factory=dict)    # the specific combo for this trial
    status: Literal["pending", "running", "evaluating", "complete", "failed"] = "pending"
    recall_pct: float | None = None
    sanity_pct: float | None = None
    adapter_path: str | None = None
    created_at: str = Field(default_factory=_now)
    completed_at: str | None = None
