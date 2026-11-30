"""Tests for CurriculumManager (pipeline/curriculum.py)."""
from __future__ import annotations

import pytest

from groundcortex.pipeline.curriculum import CurriculumManager
from groundcortex.pipeline.models import Experience, Sweep, TrainingExample, TrainingRun

_REG_COUNT = 19  # number of pairs in static/regularization.json


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _add_exp(db, content, status="pending") -> Experience:
    exp = Experience(
        source="file:test.md",
        raw_content=content,
        content_hash=f"hash_{content[:8].replace(' ', '_')}",
        status=status,
    )
    db.add_experience(exp)
    return exp


def _seed_cached_example(db, exp: Experience, version="v1") -> TrainingRun:
    """Save one TrainingExample for a trained experience so get_cached_examples finds it."""
    run = TrainingRun(version=version, trigger="mcp", adapter_path="/p", status="complete", model_name="test-model")
    db.create_training_run(run)
    ex = TrainingExample(
        run_id=run.id,
        experience_id=exp.id,
        variant="direct",
        messages=[
            {"role": "user", "content": "Q?"},
            {"role": "assistant", "content": "A."},
        ],
    )
    db.save_training_examples([ex])
    return run


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

class TestCurriculumManager:
    def test_all_pending_generates_five_examples_per_experience(self, db):
        _add_exp(db, "Fact one.")
        _add_exp(db, "Fact two.")
        cm = CurriculumManager(db)
        dataset, _, _val = cm.build("run-1")
        # 2 pending × 5 variants + 19 regularization
        assert len(dataset) == 2 * 5 + _REG_COUNT

    def test_regularization_always_included(self, db):
        _add_exp(db, "Some fact.")
        cm = CurriculumManager(db)
        _, all_rows, _val = cm.build("run-1")
        reg_rows = [r for r in all_rows if r.variant == "regularization"]
        assert len(reg_rows) == _REG_COUNT

    def test_regularization_has_no_experience_id(self, db):
        _add_exp(db, "Some fact.")
        cm = CurriculumManager(db)
        _, all_rows, _val = cm.build("run-1")
        for row in all_rows:
            if row.variant == "regularization":
                assert row.experience_id is None

    def test_trained_experiences_use_cached_example(self, db):
        exp = _add_exp(db, "Trained fact.", status="trained")
        _seed_cached_example(db, exp)
        cm = CurriculumManager(db)
        _, all_rows, _val = cm.build("run-2")
        # 1 cached + 0 new (no pending) + 19 reg
        non_reg = [r for r in all_rows if r.variant != "regularization"]
        assert len(non_reg) == 1
        assert non_reg[0].experience_id == exp.id

    def test_trained_experience_cached_dataset_row_count(self, db):
        exp = _add_exp(db, "Trained fact.", status="trained")
        _seed_cached_example(db, exp)
        cm = CurriculumManager(db)
        dataset, _, _val = cm.build("run-2")
        # 1 cached + 19 reg
        assert len(dataset) == 1 + _REG_COUNT

    def test_mixed_scope_dataset_row_count(self, db):
        trained_exp = _add_exp(db, "Trained fact.", status="trained")
        _seed_cached_example(db, trained_exp)
        _add_exp(db, "New pending fact.", status="pending")
        cm = CurriculumManager(db)
        dataset, _, _val = cm.build("run-2")
        # 1 cached + 5 new + 19 reg
        assert len(dataset) == 1 + 5 + _REG_COUNT

    def test_stamped_cached_rows_get_new_run_id(self, db):
        exp = _add_exp(db, "Trained fact.", status="trained")
        _seed_cached_example(db, exp, version="v1")
        cm = CurriculumManager(db)
        _, all_rows, _val = cm.build("run-2")
        non_reg = [r for r in all_rows if r.variant != "regularization"]
        assert all(r.run_id == "run-2" for r in non_reg)

    def test_new_examples_get_run_id(self, db):
        _add_exp(db, "Pending fact.", status="pending")
        cm = CurriculumManager(db)
        _, all_rows, _val = cm.build("my-run")
        new_rows = [r for r in all_rows if r.variant != "regularization"]
        assert all(r.run_id == "my-run" for r in new_rows)

    def test_regularization_rows_get_current_run_id(self, db):
        _add_exp(db, "A fact.")
        cm = CurriculumManager(db)
        _, all_rows, _val = cm.build("my-run-id")
        reg_rows = [r for r in all_rows if r.variant == "regularization"]
        assert all(r.run_id == "my-run-id" for r in reg_rows)

    def test_dataset_rows_have_messages_key(self, db):
        _add_exp(db, "Test fact.")
        cm = CurriculumManager(db)
        dataset, _, _val = cm.build("run-1")
        for row in dataset:
            assert "messages" in row

    def test_dataset_messages_are_two_turn_dicts(self, db):
        _add_exp(db, "Test fact.")
        cm = CurriculumManager(db)
        dataset, _, _val = cm.build("run-1")
        for row in dataset:
            msgs = row["messages"]
            assert isinstance(msgs, list)
            assert len(msgs) == 2
            assert msgs[0]["role"] == "user"
            assert msgs[1]["role"] == "assistant"

    def test_superseded_experiences_not_included(self, db):
        _add_exp(db, "Superseded fact.", status="superseded")
        cm = CurriculumManager(db)
        dataset, _, _val = cm.build("run-1")
        # Only regularization rows - no pending, no trained
        assert len(dataset) == _REG_COUNT

    def test_no_scope_only_regularization(self, db):
        cm = CurriculumManager(db)
        dataset, _, _val = cm.build("run-1")
        assert len(dataset) == _REG_COUNT

    def test_val_examples_returned_not_saved(self, db):
        exp = _add_exp(db, "New fact.")
        cm = CurriculumManager(db)
        _, _, val = cm.build("placeholder")
        assert len(val) == 1
        assert val[0].variant == "validation"
        assert val[0].run_id == "placeholder"
        # not persisted yet - caller is responsible
        assert db.get_validation_examples([exp.id]) == []

    def test_existing_val_examples_not_duplicated(self, db):
        exp = _add_exp(db, "Fact.", status="pending")
        from groundcortex.pipeline.models import TrainingExample
        existing = TrainingExample(run_id="old-run", experience_id=exp.id,
                                   variant="validation", messages=[])
        db.save_training_examples([existing])
        cm = CurriculumManager(db)
        _, _, val = cm.build("new-run")
        assert val == []

    def test_stamped_cached_rows_have_fresh_ids(self, db):
        exp = _add_exp(db, "Trained fact.", status="trained")
        old_run = _seed_cached_example(db, exp, version="v1")
        cm = CurriculumManager(db)
        _, all_rows, _val = cm.build("run-2")
        non_reg = [r for r in all_rows if r.variant != "regularization"]
        # The stamped row has a new uuid - not the original row's id
        original_cached = db.get_cached_examples([exp.id])
        assert non_reg[0].id != original_cached[0].id


# ---------------------------------------------------------------------------
# Regression: default-scope rebuild of already-trained experiences
# ---------------------------------------------------------------------------

def _consolidate(db, created_at: str | None = None):
    """Simulate one consolidation run the way sweep.run_sweep persists it.

    Builds the dataset under a new sweep id, saves the training rows, then the
    new validation rows, then marks the pending experiences trained.
    """
    sweep = Sweep(param_grid=[{}], total=1)
    if created_at is not None:
        sweep.created_at = created_at
    db.create_sweep(sweep)
    dataset, all_rows, val_rows = CurriculumManager(db).build(sweep.id)
    pending_ids = [e.id for e in db.get_training_scope() if e.status == "pending"]
    db.save_training_examples(all_rows)
    if val_rows:
        db.save_training_examples(val_rows)
    db.mark_trained(pending_ids, sweep.id)
    return dataset, all_rows


def _experience_messages(rows, exp_id):
    return [r.messages for r in rows if r.experience_id == exp_id]


class TestTrainedExperienceRebuild:
    def test_second_run_includes_all_training_variants_of_trained_experience(self, db):
        old = _add_exp(db, "Old fact about the warehouse.")
        _, first_rows = _consolidate(db)
        first_old = _experience_messages(first_rows, old.id)
        assert len(first_old) == 5

        new = _add_exp(db, "New fact about the office.")
        dataset, second_rows = _consolidate(db)

        assert _experience_messages(second_rows, old.id) == first_old
        assert len(_experience_messages(second_rows, new.id)) == 5
        assert len(dataset) == 5 + 5 + _REG_COUNT

    def test_validation_probe_never_in_training_set(self, db):
        a = _add_exp(db, "Fact A about the fleet.")
        b = _add_exp(db, "Fact B about the depot.")
        datasets = []
        for _ in range(3):
            dataset, rows = _consolidate(db)
            datasets.append(dataset)
            assert all(r.variant != "validation" for r in rows)

        probes = [ex.messages for ex in db.get_validation_examples([a.id, b.id])]
        assert len(probes) == 2
        for dataset in datasets:
            trained_on = [row["messages"] for row in dataset]
            for probe in probes:
                assert probe not in trained_on

    def test_validation_probe_not_duplicated_by_later_runs(self, db):
        exp = _add_exp(db, "Fact about the harbour.")
        for _ in range(3):
            _consolidate(db)
        assert len(db.get_validation_examples([exp.id])) == 1

    def test_training_set_stable_across_runs_for_unchanged_experiences(self, db):
        a = _add_exp(db, "Stable fact A.")
        b = _add_exp(db, "Stable fact B.")
        first_ds, first_rows = _consolidate(db)
        second_ds, second_rows = _consolidate(db)
        third_ds, third_rows = _consolidate(db)

        for exp in (a, b):
            first = _experience_messages(first_rows, exp.id)
            assert len(first) == 5
            assert _experience_messages(second_rows, exp.id) == first
            assert _experience_messages(third_rows, exp.id) == first
        assert list(second_ds) == list(first_ds)
        assert list(third_ds) == list(first_ds)

    def test_existing_db_with_buggy_past_runs_recovers_full_training_set(self, db):
        """A DB written by the old single-row cache: later runs re-saved the probe
        as their only row for the experience. The rebuild must skip those and
        return the full training set of the last run that trained it."""
        exp = _add_exp(db, "Fact trained before the fix.", status="trained")
        s1 = Sweep(param_grid=[{}], total=1, created_at="2026-01-01T00:00:00+00:00")
        s2 = Sweep(param_grid=[{}], total=1, created_at="2026-01-02T00:00:00+00:00")
        db.create_sweep(s1)
        db.create_sweep(s2)
        training = [
            TrainingExample(run_id=s1.id, experience_id=exp.id, variant="generated",
                            messages=[{"role": "user", "content": f"Q{i}?"},
                                      {"role": "assistant", "content": f"A{i}."}])
            for i in range(5)
        ]
        probe = [{"role": "user", "content": "Probe?"}, {"role": "assistant", "content": "Probe."}]
        db.save_training_examples(training)
        db.save_training_examples([TrainingExample(run_id=s1.id, experience_id=exp.id,
                                                   variant="validation", messages=probe)])
        db.save_training_examples([TrainingExample(run_id=s2.id, experience_id=exp.id,
                                                   variant="validation", messages=probe)])

        dataset, rows, _val = CurriculumManager(db).build("run-3")
        assert _experience_messages(rows, exp.id) == [t.messages for t in training]
        assert probe not in [row["messages"] for row in dataset]

    def test_multiple_past_runs_pick_latest_runs_rows(self, db):
        exp = _add_exp(db, "Fact trained several times.", status="trained")
        runs = [
            Sweep(param_grid=[{}], total=1, created_at=f"2026-01-0{d}T00:00:00+00:00")
            for d in (1, 2, 3)
        ]
        for i, run in enumerate(runs):
            db.create_sweep(run)
            db.save_training_examples([
                TrainingExample(run_id=run.id, experience_id=exp.id, variant="generated",
                                messages=[{"role": "user", "content": f"run{i} Q{j}?"},
                                          {"role": "assistant", "content": f"run{i} A{j}."}])
                for j in range(5)
            ])
        _, rows, _val = CurriculumManager(db).build("run-4")
        contents = [r.messages[0]["content"] for r in rows if r.experience_id == exp.id]
        assert contents == [f"run2 Q{j}?" for j in range(5)]
