"""Standalone rehearsal (GROUNDCORTEX_STACK_REHEARSE_STANDALONE): config, rehearsal
selection, dataset row tagging, sweep wiring.

The MLX training side is tested in test_mlx_rehearse.py.
"""
from __future__ import annotations

import asyncio
from unittest.mock import MagicMock, patch

from groundcortex.adapter_stack import rehearsal_experience_ids, train_fn
from groundcortex.config import GroundCortexConfig
from groundcortex.pipeline.curriculum import CurriculumManager
from groundcortex.pipeline.models import Experience, TrainingExample, TrainingRun
from groundcortex.pipeline.scope import ScopeStrategy


def _cfg(tmp_path, **kwargs) -> GroundCortexConfig:
    kwargs.setdefault("root_dir", tmp_path)
    kwargs.setdefault("eval_enabled", False)
    kwargs.setdefault("model_name", "test-model")
    kwargs.setdefault("source_paths", [])
    kwargs.setdefault("remote_source_urls", [])
    kwargs.setdefault("offload_during_training", False)
    return GroundCortexConfig(_env_file=None, **kwargs)


def _qa(q, a):
    return [{"role": "user", "content": q}, {"role": "assistant", "content": a}]


# ──────────────────────────────────────────────────────────────────────────────
# Config
# ──────────────────────────────────────────────────────────────────────────────

class TestConfig:
    def test_default_is_off(self, config):
        assert config.stack_rehearse_standalone is False

    def test_env_var(self, tmp_path, monkeypatch):
        monkeypatch.setenv("GROUNDCORTEX_STACK_REHEARSE_STANDALONE", "true")
        assert _cfg(tmp_path).stack_rehearse_standalone is True
        monkeypatch.setenv("GROUNDCORTEX_STACK_REHEARSE_STANDALONE", "false")
        assert _cfg(tmp_path).stack_rehearse_standalone is False

    def test_carried_into_trial_config(self, tmp_path):
        cfg = _cfg(tmp_path, stack_rehearse_standalone=True)
        assert cfg.for_trial({"learning_rate": 1e-4}).stack_rehearse_standalone is True


# ──────────────────────────────────────────────────────────────────────────────
# Rehearsal selection
# ──────────────────────────────────────────────────────────────────────────────

def _exp(db, eid, text=None, status="trained", source=None):
    """An experience with a fixed id; its chunk_uid is derived from its text."""
    text = text if text is not None else f"Fact {eid}."
    db.add_experience(Experience(id=eid, source=source or f"file:{eid}.md", raw_content=text,
                                 content_hash=f"sha_{eid}", status=status))
    return db.get_experiences([eid])[0]


def _member(db, tmp_path, version, experience_ids):
    for eid in experience_ids:
        if not db.get_experiences([eid]):
            _exp(db, eid)
    run = TrainingRun(version=version, trigger="manual", adapter_path=str(tmp_path / version),
                      model_name="test-model", status="complete",
                      experience_ids=list(experience_ids))
    db.create_training_run(run)
    return run


class TestRehearsalSelection:
    def test_in_scope_and_frozen_is_rehearsal(self, db, tmp_path):
        m = _member(db, tmp_path, "v1", ["e1", "e3"])
        _exp(db, "e2", status="pending")
        # e1: frozen + in scope -> rehearsal; e2: in scope, not frozen -> new;
        # e3: frozen, not in scope -> neither (that is an anchor).
        assert rehearsal_experience_ids(db, [m.id], ["e1", "e2"]) == {"e1"}

    def test_empty_stack_or_scope(self, db, tmp_path):
        m = _member(db, tmp_path, "v1", ["e1"])
        assert rehearsal_experience_ids(db, [], ["e1"]) == set()
        assert rehearsal_experience_ids(db, [m.id], []) == set()
        assert rehearsal_experience_ids(db, ["missing-run"], ["e1"]) == set()

    def test_any_stack_member_counts(self, db, tmp_path):
        m1 = _member(db, tmp_path, "v1", ["e1"])
        m2 = _member(db, tmp_path, "v2", ["e2"])
        _exp(db, "e3", status="pending")
        assert rehearsal_experience_ids(db, [m1.id, m2.id], ["e1", "e2", "e3"]) == {"e1", "e2"}

    def test_reingested_unchanged_fact_is_rehearsal(self, db, tmp_path):
        """Same text under a new experience id (re-ingestion): matched by chunk_uid."""
        _exp(db, "old", text="Fact number 1.", source="file:f1.md")
        m = _member(db, tmp_path, "v1", ["old"])
        db.supersede_source("file:f1.md")
        _exp(db, "new", text="Fact number 1.", status="pending", source="file:f1.md")
        assert rehearsal_experience_ids(db, [m.id], ["new"]) == {"new"}

    def test_edited_fact_is_not_rehearsal(self, db, tmp_path):
        _exp(db, "old", text="Fact number 1.", source="file:f1.md")
        m = _member(db, tmp_path, "v1", ["old"])
        db.supersede_source("file:f1.md")
        _exp(db, "new", text="Fact number 1, edited.", status="pending", source="file:f1.md")
        assert rehearsal_experience_ids(db, [m.id], ["new"]) == set()

    def test_deleted_fact_is_not_rehearsal(self, db, tmp_path):
        """A fact no longer carried by any current experience is never rehearsal."""
        _exp(db, "old", text="Fact number 1.", source="file:f1.md")
        m = _member(db, tmp_path, "v1", ["old"])
        db.supersede_source("file:f1.md")
        assert rehearsal_experience_ids(db, [m.id], ["old"]) == set()


# ──────────────────────────────────────────────────────────────────────────────
# Dataset row tagging (curriculum)
# ──────────────────────────────────────────────────────────────────────────────

class TestDatasetRowIds:
    def test_default_scope_rows_aligned(self, db, tmp_path):
        _exp(db, "p1", status="pending")
        _exp(db, "t1", status="trained")
        run = _member(db, tmp_path, "v1", ["t1"])
        db.save_training_examples([TrainingExample(run_id=run.id, experience_id="t1",
                                                   variant="direct", messages=_qa("Q?", "A."))])
        cm = CurriculumManager(db)
        dataset, _, val = cm.build("run-1")
        ids = cm.dataset_experience_ids
        assert len(ids) == len(dataset)
        assert ids.count("t1") == 1 and ids.count("p1") > 0
        # Regularization rows have no experience; validation probes are not in the dataset.
        assert None in ids
        assert val and all(v.messages not in dataset["messages"] for v in val)
        for eid, row in zip(ids, dataset):
            if eid == "t1":
                assert row["messages"] == _qa("Q?", "A.")

    def test_subset_scope_rows_aligned(self, db):
        _exp(db, "p1", status="pending")
        _exp(db, "p2", status="pending")
        cm = CurriculumManager(db)
        dataset, all_rows, _ = cm.build("run-1", train_ids=["p2"])
        ids = cm.dataset_experience_ids
        assert len(ids) == len(dataset) < len(all_rows)
        assert "p1" not in ids and ids.count("p2") > 0

    def test_build_return_unchanged(self, db):
        """The tagging is an attribute only: build() returns the same dataset as before."""
        _exp(db, "p1", status="pending")
        cm = CurriculumManager(db)
        dataset, all_rows, _ = cm.build("run-1")
        assert dataset.column_names == ["messages"]


# ──────────────────────────────────────────────────────────────────────────────
# train_fn
# ──────────────────────────────────────────────────────────────────────────────

class TestTrainFn:
    def test_no_stack_is_bound_method_even_with_mask(self):
        trainer = MagicMock()
        assert train_fn(trainer, [], None, [True]) is trainer.train

    def test_no_mask_or_all_false_unchanged(self):
        for mask in (None, [], [False, False]):
            assert train_fn(MagicMock(), ["/a/v1"], [], mask).keywords == {"stack_paths": ["/a/v1"]}

    def test_mask_passed_with_stack(self):
        fn = train_fn(MagicMock(), ["/a/v1"], None, [True, False])
        assert fn.keywords == {"stack_paths": ["/a/v1"], "rehearsal_mask": [True, False]}
        anchors = [{"messages": _qa("q", "a")}]
        fn = train_fn(MagicMock(), ["/a/v1"], anchors, [False, True])
        assert fn.keywords == {"stack_paths": ["/a/v1"], "anchor_examples": anchors,
                               "rehearsal_mask": [False, True]}


# ──────────────────────────────────────────────────────────────────────────────
# Sweep wiring (mocked trainer)
# ──────────────────────────────────────────────────────────────────────────────

def _adapter_dir(tmp_path, name) -> str:
    p = tmp_path / "adapters" / name
    p.mkdir(parents=True, exist_ok=True)
    (p / "adapters.safetensors").write_bytes(b"x")
    return str(p)


class _OnlyFact(ScopeStrategy):
    """Scope: the current experiences of the given facts only (edited text included)."""
    name = "only-fact"

    def __init__(self, *facts):
        self._prefixes = tuple(f"Fact number {k}" for k in facts)

    def select(self, db, run_id):
        return [e.id for e in db.get_training_scope()
                if any(e.raw_content in (p + ".", p + ", edited.") for p in self._prefixes)]


def _cycle(db, cfg, tmp_path, n, supersede=(), reingest=(), edit=(), scope=None):
    from groundcortex.sweep import run_sweep
    for k in (*supersede, *reingest, *edit):
        db.supersede_source(f"file:fact{k}.md")
    for k in reingest:
        db.add_experience(Experience(source=f"file:fact{k}.md", raw_content=f"Fact number {k}.",
                                     content_hash=f"sha_{k}", status="pending"))
    for k in edit:
        db.add_experience(Experience(source=f"file:fact{k}.md", raw_content=f"Fact number {k}, edited.",
                                     content_hash=f"sha_{k}e", status="pending"))
    db.add_experience(Experience(source=f"file:fact{n}.md", raw_content=f"Fact number {n}.",
                                 content_hash=f"sha_{n}", status="pending"))
    trainer = MagicMock()
    trainer.train.return_value = _adapter_dir(tmp_path, f"trial_{n}")
    with patch("groundcortex.sweep.FileAdapter.ingest", return_value=[]), \
         patch("groundcortex.sweep.create_trainer", return_value=trainer):
        result = asyncio.run(run_sweep("manual", db, cfg, None, scope_strategy=scope))
    return result, trainer


def _rows_by_mask(trainer):
    """(rehearsal answers, new answers) of the dataset passed to trainer.train."""
    (dataset, _), kwargs = trainer.train.call_args
    mask = kwargs["rehearsal_mask"]
    assert len(mask) == len(dataset)
    reh = [r["messages"][-1]["content"] for r, m in zip(dataset, mask) if m]
    new = [r["messages"][-1]["content"] for r, m in zip(dataset, mask) if not m]
    return reh, new


class TestSweep:
    def test_flag_off_stacked_call_unchanged(self, db, tmp_path):
        cfg = _cfg(tmp_path, adapter_stack_depth=1, use_qlora=True)
        with patch("platform.system", return_value="Darwin"):
            r1, _ = _cycle(db, cfg, tmp_path, 1)
            _, t2 = _cycle(db, cfg, tmp_path, 2)
        a1 = db.get_run_by_id(r1["run_id"])
        args, kwargs = t2.train.call_args
        assert len(args) == 2 and kwargs == {"stack_paths": [a1.adapter_path]}

    def test_old_fact_in_scope_is_rehearsed(self, db, tmp_path):
        """Default scope: fact 1 (held by v1) is rehearsal, fact 2 and regularization are new."""
        cfg = _cfg(tmp_path, adapter_stack_depth=1, use_qlora=True, stack_rehearse_standalone=True)
        with patch("platform.system", return_value="Darwin"):
            r1, t1 = _cycle(db, cfg, tmp_path, 1)
            _, t2 = _cycle(db, cfg, tmp_path, 2)
        assert t1.train.call_args.kwargs == {}            # no stack yet: unchanged
        a1 = db.get_run_by_id(r1["run_id"])
        assert t2.train.call_args.kwargs["stack_paths"] == [a1.adapter_path]
        assert "anchor_examples" not in t2.train.call_args.kwargs
        reh, new = _rows_by_mask(t2)
        # Exactly fact 1's full cached training set (never its validation probe).
        cached = db.get_cached_examples(a1.experience_ids)
        assert len(reh) == len(cached) > 0
        assert all("Fact number 1." in a for a in reh)
        assert any("Fact number 2." in a for a in new)
        assert not any("Fact number 1." in a for a in new)

    def test_with_anchoring_both_passed(self, db, tmp_path):
        """Fact 1 rehearsed, fact 2 anchored (out of scope), fact 3 new."""
        cfg = _cfg(tmp_path, adapter_stack_depth=1, use_qlora=True,
                   stack_rehearse_standalone=True, stack_anchor_weight=1.0)
        with patch("platform.system", return_value="Darwin"):
            _cycle(db, cfg, tmp_path, 1)
            _cycle(db, cfg, tmp_path, 2)
            _, t3 = _cycle(db, cfg, tmp_path, 3, scope=_OnlyFact(1, 3))
        kwargs = t3.train.call_args.kwargs
        answers = [a["messages"][-1]["content"] for a in kwargs["anchor_examples"]]
        assert len(answers) == 1 and "Fact number 2." in answers[0]
        reh, new = _rows_by_mask(t3)
        assert reh and all("Fact number 1." in a for a in reh)
        assert any("Fact number 3." in a for a in new)

    def test_reingested_unchanged_fact_is_rehearsed(self, db, tmp_path):
        cfg = _cfg(tmp_path, adapter_stack_depth=1, use_qlora=True, stack_rehearse_standalone=True)
        with patch("platform.system", return_value="Darwin"):
            _cycle(db, cfg, tmp_path, 1)
            _, t2 = _cycle(db, cfg, tmp_path, 2, reingest=[1], scope=_OnlyFact(1, 2))
        reh, new = _rows_by_mask(t2)
        assert reh and all("Fact number 1." in a for a in reh)
        assert not any("Fact number 1." in a for a in new)

    def test_edited_fact_is_new(self, db, tmp_path):
        """Only fact 1 was held, and it was edited: no rehearsal rows, call unchanged."""
        cfg = _cfg(tmp_path, adapter_stack_depth=1, use_qlora=True, stack_rehearse_standalone=True)
        with patch("platform.system", return_value="Darwin"):
            r1, _ = _cycle(db, cfg, tmp_path, 1)
            _, t2 = _cycle(db, cfg, tmp_path, 2, edit=[1], scope=_OnlyFact(1, 2))
        a1 = db.get_run_by_id(r1["run_id"])
        assert t2.train.call_args.kwargs == {"stack_paths": [a1.adapter_path]}

    def test_depth_zero_ignores_flag(self, db, tmp_path):
        cfg = _cfg(tmp_path, stack_rehearse_standalone=True)
        _cycle(db, cfg, tmp_path, 1)
        _, t2 = _cycle(db, cfg, tmp_path, 2)
        args, kwargs = t2.train.call_args
        assert len(args) == 2 and kwargs == {}

    def test_logs_counts(self, db, tmp_path, caplog):
        import logging
        cfg = _cfg(tmp_path, adapter_stack_depth=1, use_qlora=True, stack_rehearse_standalone=True)
        with patch("platform.system", return_value="Darwin"), \
             caplog.at_level(logging.INFO, logger="groundcortex.sweep"):
            _cycle(db, cfg, tmp_path, 1)
            assert "Standalone rehearsal ignored: no frozen adapter stack" in caplog.text
            caplog.clear()
            _, t2 = _cycle(db, cfg, tmp_path, 2)
        reh, _ = _rows_by_mask(t2)
        assert (f"Standalone rehearsal: {len(reh)} example(s) from 1 fact(s) "
                "trained with the frozen stack off") in caplog.text
