"""Tests for Database (buffer/db.py) - SQLite CRUD layer."""
from __future__ import annotations

import pytest

from groundcortex.buffer.db import Database
from groundcortex.pipeline.models import Experience, Sweep, SweepRun, TrainingExample, TrainingRun


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _exp(source="file:MEMORY.md", content="hello world", status="pending") -> Experience:
    return Experience(
        source=source,
        raw_content=content,
        content_hash=f"sha_{content[:12].replace(' ', '_')}",
        status=status,
    )


def _run(version="v1", status="complete", trigger="mcp", model_name="test-model") -> TrainingRun:
    return TrainingRun(
        version=version,
        trigger=trigger,
        adapter_path=f"/adapters/{version}",
        status=status,
        model_name=model_name,
    )


def _example(run_id: str, exp_id: str | None, variant="direct") -> TrainingExample:
    return TrainingExample(
        run_id=run_id,
        experience_id=exp_id,
        variant=variant,
        messages=[
            {"role": "user", "content": "Q?"},
            {"role": "assistant", "content": "A."},
        ],
    )


# ---------------------------------------------------------------------------
# source_files
# ---------------------------------------------------------------------------

class TestSourceFiles:
    def test_get_file_hash_unknown_returns_none(self, db):
        assert db.get_file_hash("file:missing.md") is None

    def test_upsert_then_get_returns_hash(self, db):
        db.upsert_file("file:A.md", "file", "abc123", "2026-01-01T00:00:00+00:00")
        assert db.get_file_hash("file:A.md") == "abc123"

    def test_upsert_updates_existing_hash(self, db):
        db.upsert_file("file:A.md", "file", "old_hash", "2026-01-01T00:00:00+00:00")
        db.upsert_file("file:A.md", "file", "new_hash", "2026-01-02T00:00:00+00:00")
        assert db.get_file_hash("file:A.md") == "new_hash"

    def test_different_paths_stored_independently(self, db):
        db.upsert_file("file:A.md", "file", "hash_a", "2026-01-01T00:00:00+00:00")
        db.upsert_file("file:B.md", "file", "hash_b", "2026-01-01T00:00:00+00:00")
        assert db.get_file_hash("file:A.md") == "hash_a"
        assert db.get_file_hash("file:B.md") == "hash_b"


# ---------------------------------------------------------------------------
# experiences
# ---------------------------------------------------------------------------

class TestExperiences:
    def test_count_pending_empty_db(self, db):
        assert db.count_pending() == 0

    def test_add_and_count_pending(self, db):
        db.add_experience(_exp())
        assert db.count_pending() == 1

    def test_count_pending_ignores_trained(self, db):
        db.add_experience(_exp(content="trained one", status="trained"))
        assert db.count_pending() == 0

    def test_count_pending_ignores_superseded(self, db):
        db.add_experience(_exp(content="superseded one", status="superseded"))
        assert db.count_pending() == 0

    def test_get_training_scope_includes_pending_and_trained(self, db):
        db.add_experience(_exp(content="p", status="pending"))
        db.add_experience(_exp(content="t", status="trained"))
        db.add_experience(_exp(content="s", status="superseded"))
        scope = db.get_training_scope()
        statuses = {e.status for e in scope}
        assert "pending" in statuses
        assert "trained" in statuses
        assert "superseded" not in statuses

    def test_get_pending_returns_only_pending(self, db):
        db.add_experience(_exp(content="p", status="pending"))
        db.add_experience(_exp(content="t", status="trained"))
        pending = db.get_pending()
        assert len(pending) == 1
        assert pending[0].status == "pending"

    def test_supersede_source_marks_all_from_that_source(self, db):
        db.add_experience(_exp(source="file:A.md", content="first"))
        db.add_experience(_exp(source="file:A.md", content="second"))
        db.add_experience(_exp(source="file:B.md", content="other"))
        db.supersede_source("file:A.md")
        scope = db.get_training_scope()
        sources = {e.source for e in scope}
        assert "file:A.md" not in sources
        assert "file:B.md" in sources

    def test_supersede_source_leaves_other_sources_intact(self, db):
        db.add_experience(_exp(source="file:A.md", content="a"))
        db.add_experience(_exp(source="file:B.md", content="b"))
        db.supersede_source("file:A.md")
        assert db.count_pending() == 1

    def test_mark_trained_updates_status(self, db):
        exp = _exp()
        db.add_experience(exp)
        run = _run()
        db.create_training_run(run)
        db.mark_trained([exp.id], run.id)
        assert db.count_pending() == 0
        scope = db.get_training_scope()
        assert scope[0].status == "trained"

    def test_mark_trained_sets_run_id(self, db):
        exp = _exp()
        db.add_experience(exp)
        run = _run()
        db.create_training_run(run)
        db.mark_trained([exp.id], run.id)
        scope = db.get_training_scope()
        assert scope[0].run_id == run.id

    def test_mark_trained_empty_ids_is_noop(self, db):
        db.mark_trained([], "any-run-id")  # must not raise

    def test_mark_trained_multiple_ids(self, db):
        e1 = _exp(content="first")
        e2 = _exp(content="second")
        db.add_experience(e1)
        db.add_experience(e2)
        run = _run()
        db.create_training_run(run)
        db.mark_trained([e1.id, e2.id], run.id)
        assert db.count_pending() == 0


# ---------------------------------------------------------------------------
# training_runs
# ---------------------------------------------------------------------------

class TestTrainingRuns:
    def test_next_version_starts_at_v1(self, db):
        assert db.next_version() == "v1"

    def test_next_version_increments(self, db):
        db.create_training_run(_run(version="v1"))
        assert db.next_version() == "v2"
        db.create_training_run(_run(version="v2"))
        assert db.next_version() == "v3"

    def test_get_active_run_empty_db_returns_none(self, db):
        assert db.get_active_run() is None

    def test_set_active_and_get_active_run(self, db):
        run = _run(version="v1")
        db.create_training_run(run)
        db.set_active_run(run.id)
        active = db.get_active_run()
        assert active is not None
        assert active.version == "v1"

    def test_set_active_run_deactivates_previous(self, db):
        r1 = _run(version="v1")
        r2 = _run(version="v2")
        db.create_training_run(r1)
        db.create_training_run(r2)
        db.set_active_run(r1.id)
        db.set_active_run(r2.id)
        assert db.get_active_run().version == "v2"

    def test_update_training_run_status(self, db):
        run = _run(version="v1", status="training")
        db.create_training_run(run)
        db.update_training_run(run.id, status="complete")
        assert db.get_run_by_id(run.id).status == "complete"

    def test_update_training_run_adapter_path(self, db):
        run = _run(version="v1")
        db.create_training_run(run)
        db.update_training_run(run.id, adapter_path="/new/path")
        assert db.get_run_by_id(run.id).adapter_path == "/new/path"

    def test_get_run_by_version(self, db):
        run = _run(version="v1")
        db.create_training_run(run)
        found = db.get_run_by_version("v1")
        assert found is not None
        assert found.id == run.id

    def test_get_run_by_version_missing_returns_none(self, db):
        assert db.get_run_by_version("v99") is None

    def test_get_run_by_id_missing_returns_none(self, db):
        assert db.get_run_by_id("nonexistent-id") is None

    def test_list_runs_empty(self, db):
        assert db.list_runs() == []

    def test_list_runs_ordered_most_recent_first(self, db):
        db.create_training_run(_run(version="v1"))
        db.create_training_run(_run(version="v2"))
        runs = db.list_runs()
        assert runs[0].version == "v2"
        assert runs[1].version == "v1"

    def test_unset_active_run_clears_active(self, db):
        run = _run(version="v1")
        db.create_training_run(run)
        db.set_active_run(run.id)
        assert db.get_active_run() is not None
        db.unset_active_run()
        assert db.get_active_run() is None

    def test_unset_active_run_on_empty_db_is_safe(self, db):
        db.unset_active_run()  # must not raise

    def test_mark_deleted_sets_status(self, db):
        run = _run(version="v1")
        db.create_training_run(run)
        db.mark_deleted(run.id)
        loaded = db.get_run_by_id(run.id)
        assert loaded.status == "deleted"

    def test_mark_deleted_clears_is_active(self, db):
        run = _run(version="v1")
        db.create_training_run(run)
        db.set_active_run(run.id)
        db.mark_deleted(run.id)
        assert db.get_active_run() is None

    def test_mark_deleted_run_excluded_from_complete_runs(self, db):
        r1 = _run(version="v1")
        r2 = _run(version="v2")
        db.create_training_run(r1)
        db.create_training_run(r2)
        db.mark_deleted(r1.id)
        runs = [r for r in reversed(db.list_runs()) if r.status == "complete"]
        assert all(r.version != "v1" for r in runs)

    def test_run_round_trips_trigger_field(self, db):
        run = _run(version="v1", trigger="cron")
        db.create_training_run(run)
        loaded = db.get_run_by_id(run.id)
        assert loaded.trigger == "cron"

    def test_run_metrics_stored_and_retrieved(self, db):
        run = _run(version="v1")
        db.create_training_run(run)
        db.update_training_run(run.id, metrics={"recall_pct": 95.0})
        loaded = db.get_run_by_id(run.id)
        assert loaded.metrics["recall_pct"] == pytest.approx(95.0)


# ---------------------------------------------------------------------------
# training_examples
# ---------------------------------------------------------------------------

class TestTrainingExamples:
    def test_save_and_retrieve_cached_example(self, db):
        exp = _exp(status="trained")
        db.add_experience(exp)
        run = _run(version="v1")
        db.create_training_run(run)
        ex = _example(run.id, exp.id, variant="direct")
        db.save_training_examples([ex])
        cached = db.get_cached_examples([exp.id])
        assert len(cached) == 1
        assert cached[0].experience_id == exp.id
        assert cached[0].variant == "direct"

    def test_get_cached_examples_empty_ids_returns_empty(self, db):
        assert db.get_cached_examples([]) == []

    def test_get_cached_examples_returns_latest_run_per_experience(self, db):
        exp = _exp(status="trained")
        db.add_experience(exp)
        r1 = _run(version="v1")
        r1.created_at = "2026-01-01T00:00:00+00:00"
        r2 = _run(version="v2")
        r2.created_at = "2026-01-02T00:00:00+00:00"
        db.create_training_run(r1)
        db.create_training_run(r2)
        ex1 = _example(r1.id, exp.id, variant="direct")
        ex2 = _example(r2.id, exp.id, variant="negative")
        db.save_training_examples([ex1, ex2])
        cached = db.get_cached_examples([exp.id])
        assert len(cached) == 1
        assert cached[0].variant == "negative"  # latest run wins

    def test_get_cached_examples_returns_every_row_of_latest_run(self, db):
        exp = _exp(status="trained")
        db.add_experience(exp)
        old = _run(version="v1")
        old.created_at = "2026-01-01T00:00:00+00:00"
        new = _run(version="v2")
        new.created_at = "2026-01-02T00:00:00+00:00"
        db.create_training_run(old)
        db.create_training_run(new)
        db.save_training_examples([_example(old.id, exp.id, "direct") for _ in range(5)])
        new_rows = [_example(new.id, exp.id, "generated") for _ in range(5)]
        db.save_training_examples(new_rows)
        cached = db.get_cached_examples([exp.id])
        assert [c.id for c in cached] == [r.id for r in new_rows]

    def test_get_cached_examples_never_returns_validation_rows(self, db):
        exp = _exp(status="trained")
        db.add_experience(exp)
        run = _run(version="v1")
        db.create_training_run(run)
        training = [_example(run.id, exp.id, "generated") for _ in range(5)]
        db.save_training_examples(training)
        # Validation rows are saved after the training rows, so they carry the highest rowid.
        db.save_training_examples([_example(run.id, exp.id, "validation")])
        cached = db.get_cached_examples([exp.id])
        assert len(cached) == 5
        assert all(c.variant != "validation" for c in cached)

    def test_get_cached_examples_ignores_runs_with_only_validation_rows(self, db):
        exp = _exp(status="trained")
        db.add_experience(exp)
        r1 = _run(version="v1")
        r1.created_at = "2026-01-01T00:00:00+00:00"
        r2 = _run(version="v2")
        r2.created_at = "2026-01-02T00:00:00+00:00"
        db.create_training_run(r1)
        db.create_training_run(r2)
        training = [_example(r1.id, exp.id, "generated") for _ in range(5)]
        db.save_training_examples(training)
        db.save_training_examples([_example(r2.id, exp.id, "validation")])
        cached = db.get_cached_examples([exp.id])
        assert [c.id for c in cached] == [r.id for r in training]

    def test_get_cached_examples_orders_runs_by_creation_time_not_rowid(self, db):
        exp = _exp(status="trained")
        db.add_experience(exp)
        older = _run(version="v1")
        older.created_at = "2026-01-01T00:00:00+00:00"
        db.create_training_run(older)
        newer = Sweep(param_grid=[{}], total=1, created_at="2026-02-01T00:00:00+00:00")
        db.create_sweep(newer)
        newer_rows = [_example(newer.id, exp.id, "generated") for _ in range(3)]
        # Insert the newer run's rows first so rowid order disagrees with run order.
        db.save_training_examples(newer_rows)
        db.save_training_examples([_example(older.id, exp.id, "direct") for _ in range(5)])
        cached = db.get_cached_examples([exp.id])
        assert [c.id for c in cached] == [r.id for r in newer_rows]

    def test_get_cached_examples_falls_back_to_insertion_order_for_unknown_runs(self, db):
        exp = _exp(status="trained")
        db.add_experience(exp)
        db.save_training_examples([_example("unknown-1", exp.id, "direct") for _ in range(5)])
        later = [_example("unknown-2", exp.id, "generated") for _ in range(2)]
        db.save_training_examples(later)
        cached = db.get_cached_examples([exp.id])
        assert [c.id for c in cached] == [r.id for r in later]

    def test_get_cached_examples_selects_latest_run_per_experience_independently(self, db):
        a = _exp(content="fact a", status="trained")
        b = _exp(content="fact b", status="trained")
        db.add_experience(a)
        db.add_experience(b)
        r1 = _run(version="v1")
        r1.created_at = "2026-01-01T00:00:00+00:00"
        r2 = _run(version="v2")
        r2.created_at = "2026-01-02T00:00:00+00:00"
        db.create_training_run(r1)
        db.create_training_run(r2)
        a_rows = [_example(r1.id, a.id, "generated") for _ in range(5)]
        db.save_training_examples(a_rows)
        db.save_training_examples([_example(r1.id, b.id, "generated") for _ in range(5)])
        b_rows = [_example(r2.id, b.id, "generated") for _ in range(5)]
        db.save_training_examples(b_rows)
        cached = db.get_cached_examples([a.id, b.id])
        assert {c.id for c in cached} == {r.id for r in a_rows + b_rows}

    def test_save_regularization_rows_with_no_experience_id(self, db):
        run = _run(version="v1")
        db.create_training_run(run)
        reg = _example(run.id, None, variant="regularization")
        db.save_training_examples([reg])  # must not raise

    def test_messages_round_trip_correctly(self, db):
        exp = _exp(status="trained")
        db.add_experience(exp)
        run = _run(version="v1")
        db.create_training_run(run)
        msgs = [
            {"role": "user", "content": "Describe Acme Corp."},
            {"role": "assistant", "content": "Acme Corp is a tech company."},
        ]
        ex = TrainingExample(run_id=run.id, experience_id=exp.id, variant="direct", messages=msgs)
        db.save_training_examples([ex])
        cached = db.get_cached_examples([exp.id])
        assert cached[0].messages == msgs

    def test_save_multiple_examples_at_once(self, db):
        exp = _exp(status="trained")
        db.add_experience(exp)
        run = _run(version="v1")
        db.create_training_run(run)
        examples = [_example(run.id, exp.id, v) for v in ["direct", "negative", "scenario"]]
        db.save_training_examples(examples)
        # All three belong to the same run, so all three are returned in insertion order
        cached = db.get_cached_examples([exp.id])
        assert [c.variant for c in cached] == ["direct", "negative", "scenario"]


# ---------------------------------------------------------------------------
# model_name tracking
# ---------------------------------------------------------------------------

class TestModelTracking:
    def test_create_run_stores_model_name(self, db):
        run = _run(version="v1", model_name="my-model")
        db.create_training_run(run)
        loaded = db.get_run_by_id(run.id)
        assert loaded.model_name == "my-model"

    def test_backfill_sets_empty_model_name_rows(self, db):
        run = _run(version="v1", model_name="test-model")
        db.create_training_run(run)
        # Simulate a legacy row by patching model_name to ''
        import sqlite3
        con = sqlite3.connect(db._path)
        con.execute("UPDATE training_runs SET model_name = '' WHERE version = 'v1'")
        con.commit()
        con.close()
        assert db.get_run_by_version("v1").model_name == ""
        db.backfill_model_name("new-model")
        assert db.get_run_by_version("v1").model_name == "new-model"

    def test_backfill_leaves_populated_rows_unchanged(self, db):
        run = _run(version="v1", model_name="existing-model")
        db.create_training_run(run)
        db.backfill_model_name("other-model")
        assert db.get_run_by_version("v1").model_name == "existing-model"

    def test_list_switchable_runs_filters_by_model_name(self, db):
        db.create_training_run(_run(version="v1", model_name="model-a"))
        db.create_training_run(_run(version="v2", model_name="model-b"))
        result = db.list_switchable_runs(model_name="model-a")
        assert len(result) == 1
        assert result[0].version == "v1"

    def test_list_switchable_runs_no_filter_returns_all(self, db):
        db.create_training_run(_run(version="v1", model_name="model-a"))
        db.create_training_run(_run(version="v2", model_name="model-b"))
        result = db.list_switchable_runs()
        assert len(result) == 2

    def test_list_switchable_runs_excludes_wrong_model(self, db):
        db.create_training_run(_run(version="v1", model_name="model-a"))
        result = db.list_switchable_runs(model_name="model-b")
        assert result == []


# ---------------------------------------------------------------------------
# get_evaluating_run
# ---------------------------------------------------------------------------

class TestGetEvaluatingRun:
    def test_returns_none_when_db_empty(self, db):
        assert db.get_evaluating_run() is None

    def test_returns_none_when_no_evaluating_runs(self, db):
        db.create_training_run(_run(version="v1", status="complete"))
        db.create_training_run(_run(version="v2", status="failed"))
        assert db.get_evaluating_run() is None

    def test_returns_evaluating_run(self, db):
        db.create_training_run(_run(version="v1", status="evaluating"))
        result = db.get_evaluating_run()
        assert result is not None
        assert result.version == "v1"
        assert result.status == "evaluating"

    def test_returns_most_recent_when_multiple(self, db):
        db.create_training_run(_run(version="v1", status="evaluating"))
        db.create_training_run(_run(version="v2", status="evaluating"))
        result = db.get_evaluating_run()
        assert result.version == "v2"

    def test_ignores_other_statuses(self, db):
        db.create_training_run(_run(version="v1", status="training"))
        db.create_training_run(_run(version="v2", status="complete"))
        db.create_training_run(_run(version="v3", status="failed"))
        assert db.get_evaluating_run() is None


# ---------------------------------------------------------------------------
# cleanup_interrupted_runs - evaluating status must be preserved
# ---------------------------------------------------------------------------

class TestCleanupInterruptedRuns:
    def test_marks_training_runs_as_failed(self, db):
        db.create_training_run(_run(version="v1", status="training"))
        db.cleanup_interrupted_runs()
        assert db.get_run_by_version("v1").status == "failed"

    def test_does_not_touch_evaluating_runs(self, db):
        db.create_training_run(_run(version="v1", status="evaluating"))
        db.cleanup_interrupted_runs()
        assert db.get_run_by_version("v1").status == "evaluating"

    def test_does_not_touch_complete_runs(self, db):
        db.create_training_run(_run(version="v1", status="complete"))
        db.cleanup_interrupted_runs()
        assert db.get_run_by_version("v1").status == "complete"

    def test_returns_adapter_paths_of_failed_runs(self, db):
        db.create_training_run(_run(version="v1", status="training"))
        paths = db.cleanup_interrupted_runs()
        assert "/adapters/v1" in paths

    def test_returns_empty_when_no_training_runs(self, db):
        db.create_training_run(_run(version="v1", status="evaluating"))
        db.create_training_run(_run(version="v2", status="complete"))
        paths = db.cleanup_interrupted_runs()
        assert paths == []


# ---------------------------------------------------------------------------
# sweeps + sweep_runs
# ---------------------------------------------------------------------------

def _sweep(**kwargs) -> Sweep:
    return Sweep(**kwargs)


def _sweep_run(sweep_id: str, combo_index: int = 0, status: str = "pending", **kwargs) -> SweepRun:
    return SweepRun(sweep_id=sweep_id, combo_index=combo_index, status=status, params={}, **kwargs)


class TestSweeps:
    def test_create_and_get_active_sweep(self, db):
        sweep = _sweep(param_grid=[{"lr": 1e-5}], total=1)
        db.create_sweep(sweep)
        active = db.get_active_sweep()
        assert active is not None
        assert active.id == sweep.id
        assert active.status == "running"

    def test_get_active_sweep_returns_none_when_complete(self, db):
        sweep = _sweep(param_grid=[], total=0)
        db.create_sweep(sweep)
        db.update_sweep(sweep.id, status="complete")
        assert db.get_active_sweep() is None

    def test_get_active_sweep_returns_none_when_empty(self, db):
        assert db.get_active_sweep() is None

    def test_update_sweep_status(self, db):
        sweep = _sweep(param_grid=[], total=0)
        db.create_sweep(sweep)
        db.update_sweep(sweep.id, status="failed")
        active = db.get_active_sweep()
        assert active is None

    def test_get_active_sweep_returns_most_recent(self, db):
        s1 = _sweep(param_grid=[], total=0)
        s2 = _sweep(param_grid=[], total=0)
        db.create_sweep(s1)
        db.create_sweep(s2)
        active = db.get_active_sweep()
        assert active.id == s2.id

    def test_param_grid_round_trips(self, db):
        grid = [{"lr": 1e-5, "epochs": 10}, {"lr": 5e-6, "epochs": 20}]
        sweep = _sweep(param_grid=grid, total=2)
        db.create_sweep(sweep)
        loaded = db.get_active_sweep()
        assert loaded.param_grid == grid


class TestSweepRuns:
    def test_create_and_list_sweep_runs(self, db):
        sweep = _sweep(param_grid=[], total=2)
        db.create_sweep(sweep)
        r0 = _sweep_run(sweep.id, combo_index=0)
        r1 = _sweep_run(sweep.id, combo_index=1)
        db.create_sweep_run(r0)
        db.create_sweep_run(r1)
        runs = db.get_sweep_runs(sweep.id)
        assert len(runs) == 2
        assert runs[0].combo_index == 0
        assert runs[1].combo_index == 1

    def test_get_sweep_runs_empty(self, db):
        sweep = _sweep(param_grid=[], total=0)
        db.create_sweep(sweep)
        assert db.get_sweep_runs(sweep.id) == []

    def test_update_sweep_run_status(self, db):
        sweep = _sweep(param_grid=[], total=1)
        db.create_sweep(sweep)
        sr = _sweep_run(sweep.id)
        db.create_sweep_run(sr)
        db.update_sweep_run(sr.id, status="complete", recall_pct=0.8, sanity_pct=0.9)
        runs = db.get_sweep_runs(sweep.id)
        assert runs[0].status == "complete"
        assert runs[0].recall_pct == pytest.approx(0.8)
        assert runs[0].sanity_pct == pytest.approx(0.9)

    def test_update_sweep_run_adapter_path(self, db):
        sweep = _sweep(param_grid=[], total=1)
        db.create_sweep(sweep)
        sr = _sweep_run(sweep.id)
        db.create_sweep_run(sr)
        db.update_sweep_run(sr.id, adapter_path="/tmp/trial_0")
        runs = db.get_sweep_runs(sweep.id)
        assert runs[0].adapter_path == "/tmp/trial_0"

    def test_cleanup_interrupted_runs_marks_running_sweep_runs_failed(self, db):
        sweep = _sweep(param_grid=[], total=1)
        db.create_sweep(sweep)
        sr = _sweep_run(sweep.id, status="running")
        db.create_sweep_run(sr)
        db.cleanup_interrupted_runs()
        runs = db.get_sweep_runs(sweep.id)
        assert runs[0].status == "failed"

    def test_cleanup_leaves_evaluating_sweep_runs_intact(self, db):
        sweep = _sweep(param_grid=[], total=1)
        db.create_sweep(sweep)
        sr = _sweep_run(sweep.id, status="evaluating")
        db.create_sweep_run(sr)
        db.cleanup_interrupted_runs()
        runs = db.get_sweep_runs(sweep.id)
        assert runs[0].status == "evaluating"


# ---------------------------------------------------------------------------
# requeue_failed_sweep_experiences
# ---------------------------------------------------------------------------

class TestRequeueFailedSweepExperiences:
    @staticmethod
    def _finished_sweep(db, status: str) -> Sweep:
        sweep = _sweep(param_grid=[], total=1)
        db.create_sweep(sweep)
        db.update_sweep(sweep.id, status=status)
        return sweep

    @staticmethod
    def _marked_by(db, sweep: Sweep, content: str) -> Experience:
        """An experience the sweep marked 'trained' before its trials ran."""
        exp = _exp(content=content)
        db.add_experience(exp)
        db.mark_trained([exp.id], sweep.id)
        return exp

    @staticmethod
    def _register_run(db, experience_ids: list[str], status: str = "complete") -> None:
        run = _run(status=status)
        run.experience_ids = experience_ids
        db.create_training_run(run)

    @staticmethod
    def _by_id(db) -> dict[str, Experience]:
        return {e.id: e for e in db.get_training_scope()}

    def test_requeues_experience_no_adapter_was_trained_on(self, db):
        failed = self._finished_sweep(db, "failed")
        exp = self._marked_by(db, failed, "lost")

        assert db.requeue_failed_sweep_experiences() == 1

        requeued = self._by_id(db)[exp.id]
        assert requeued.status == "pending"
        assert requeued.run_id is None

    def test_leaves_experience_a_later_run_trained(self, db):
        # run_id still names the failed sweep that first marked the experience,
        # but a later sweep trained it as part of the full scope.
        failed = self._finished_sweep(db, "failed")
        exp = self._marked_by(db, failed, "recovered")
        self._register_run(db, [exp.id])

        assert db.requeue_failed_sweep_experiences() == 0

        kept = self._by_id(db)[exp.id]
        assert kept.status == "trained"
        assert kept.run_id == failed.id

    def test_only_requeues_the_uncovered_experience(self, db):
        old_failure = self._finished_sweep(db, "failed")
        recovered = self._marked_by(db, old_failure, "recovered")
        success = self._finished_sweep(db, "complete")
        trained = self._marked_by(db, success, "trained normally")
        self._register_run(db, [recovered.id, trained.id])
        new_failure = self._finished_sweep(db, "failed")
        lost = self._marked_by(db, new_failure, "lost")

        assert db.requeue_failed_sweep_experiences() == 1

        by_id = self._by_id(db)
        assert by_id[recovered.id].status == "trained"
        assert by_id[trained.id].status == "trained"
        assert by_id[lost.id].status == "pending"

    def test_leaves_experience_of_a_successful_sweep(self, db):
        success = self._finished_sweep(db, "complete")
        self._marked_by(db, success, "fine")
        assert db.requeue_failed_sweep_experiences() == 0
        assert db.count_pending() == 0

    @pytest.mark.parametrize("run_status", ["no-pass", "deleted"])
    def test_no_pass_and_deleted_runs_count_as_trained(self, db, run_status):
        failed = self._finished_sweep(db, "failed")
        exp = self._marked_by(db, failed, "covered")
        self._register_run(db, [exp.id], status=run_status)
        assert db.requeue_failed_sweep_experiences() == 0

    def test_failed_training_run_does_not_count_as_trained(self, db):
        failed = self._finished_sweep(db, "failed")
        exp = self._marked_by(db, failed, "still lost")
        self._register_run(db, [exp.id], status="failed")
        assert db.requeue_failed_sweep_experiences() == 1

    def test_second_call_requeues_nothing(self, db):
        failed = self._finished_sweep(db, "failed")
        self._marked_by(db, failed, "lost")
        assert db.requeue_failed_sweep_experiences() == 1
        assert db.requeue_failed_sweep_experiences() == 0
