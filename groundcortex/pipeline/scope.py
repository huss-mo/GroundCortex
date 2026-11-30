"""Training scope strategies: which experiences a consolidation run trains on.

The default strategy keeps the standard behaviour - every ``pending`` and
``trained`` experience. Another strategy can return an explicit list of
experience ids; the run then trains only on those (plus the standard
regularization examples).

Each adapter trains from the base model on its scope, so an experience that is
left out of a run's scope is simply absent from the new adapter.
"""
from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from groundcortex.buffer.db import Database


class ScopeStrategy:
    """Default scope: all current knowledge (pending + trained)."""

    name = "all-current"
    # False: a run with no pending experiences exits early (standard behaviour).
    # True: select() is called on every run; scope_unchanged() then decides
    # whether a run without pending experiences trains.
    runs_without_pending = False

    def scope_unchanged(self, db: "Database", scope_ids: list[str]) -> bool:
        """Only consulted when runs_without_pending is True and nothing is pending."""
        return False

    def select(self, db: "Database", run_id: str) -> list[str] | None:
        """Return the experience ids to train on, or None for the default scope.

        Called once per new consolidation run, after ingestion and before the
        training dataset is built. run_id is the sweep id of the run.
        """
        return None

    def after_run(
        self,
        db: "Database",
        *,
        run_id: str,
        scope_ids: list[str] | None,
        passed: bool,
    ) -> None:
        """Hook called after the run's adapter is registered (run_id = training run id)."""
        return None


class SubsetScope(ScopeStrategy):
    """Explicit scope: train only on the given experiences that are still current."""

    name = "subset"

    def __init__(self, experience_ids: list[str]) -> None:
        self._ids = list(dict.fromkeys(experience_ids))

    def select(self, db: "Database", run_id: str) -> list[str] | None:
        return [
            exp.id for exp in db.get_experiences(self._ids)
            if exp.status in ("pending", "trained")
        ]


DEFAULT_SCOPE = ScopeStrategy()
