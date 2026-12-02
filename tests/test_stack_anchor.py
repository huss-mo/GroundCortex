"""Stack anchoring (GROUNDCORTEX_STACK_ANCHOR_WEIGHT): config, anchor selection, sweep wiring.

The MLX training side is tested in test_mlx_anchor.py.
"""
from __future__ import annotations

import asyncio
from unittest.mock import MagicMock, patch

import pytest
from pydantic import ValidationError

from groundcortex.adapter_stack import anchor_examples, train_fn
from groundcortex.config import GroundCortexConfig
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
        assert config.stack_anchor_weight == 0

    def test_env_var(self, tmp_path, monkeypatch):
        monkeypatch.setenv("GROUNDCORTEX_STACK_ANCHOR_WEIGHT", "2.5")
        assert _cfg(tmp_path).stack_anchor_weight == 2.5

    def test_negative_rejected(self, tmp_path):
        with pytest.raises(ValidationError):
            _cfg(tmp_path, stack_anchor_weight=-1)

    def test_carried_into_trial_config(self, tmp_path):
        cfg = _cfg(tmp_path, stack_anchor_weight=3.0)
        assert cfg.for_trial({"learning_rate": 1e-4}).stack_anchor_weight == 3.0


# ──────────────────────────────────────────────────────────────────────────────
# Anchor selection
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


def _rows(db, run_id, eid, *pairs, variant="direct"):
    db.save_training_examples([
        TrainingExample(run_id=run_id, experience_id=eid, variant=variant, messages=_qa(q, a))
        for q, a in pairs
    ])


class TestAnchorSelection:
    def test_one_primary_row_per_old_experience(self, db, tmp_path):
        m = _member(db, tmp_path, "v1", ["e1", "e2"])
        # The validation probe is stored first; it must never be the anchor.
        _rows(db, "s1", "e1", ("held-out?", "secret"), variant="validation")
        _rows(db, "s1", "e1", ("q1a", "a1"), ("q1b", "a1"))
        _rows(db, "s1", "e2", ("q2a", "a2"), ("q2b", "a2"))
        assert anchor_examples(db, [m.id], scope_ids=[]) == [
            {"messages": _qa("q1a", "a1")}, {"messages": _qa("q2a", "a2")},
        ]

    def test_excludes_current_scope(self, db, tmp_path):
        m = _member(db, tmp_path, "v1", ["e1", "e2"])
        _rows(db, "s1", "e1", ("q1", "a1"))
        _rows(db, "s1", "e2", ("q2", "a2"))
        assert anchor_examples(db, [m.id], scope_ids=["e2", "e3"]) == [{"messages": _qa("q1", "a1")}]

    def test_all_in_scope_gives_none(self, db, tmp_path):
        m = _member(db, tmp_path, "v1", ["e1"])
        _rows(db, "s1", "e1", ("q1", "a1"))
        assert anchor_examples(db, [m.id], scope_ids=["e1"]) == []

    def test_validation_only_experience_skipped(self, db, tmp_path):
        m = _member(db, tmp_path, "v1", ["e1", "e2"])
        _rows(db, "s1", "e1", ("held-out?", "secret"), variant="validation")
        _rows(db, "s1", "e2", ("q2", "a2"))
        anchors = anchor_examples(db, [m.id], scope_ids=[])
        assert anchors == [{"messages": _qa("q2", "a2")}]
        assert all("held-out?" not in str(a) for a in anchors)

    def test_regularization_rows_never_anchors(self, db, tmp_path):
        m = _member(db, tmp_path, "v1", ["e1"])
        db.save_training_examples([TrainingExample(run_id="s1", experience_id=None,
                                                   variant="regularization", messages=_qa("r", "r"))])
        _rows(db, "s1", "e1", ("q1", "a1"))
        assert anchor_examples(db, [m.id], scope_ids=[]) == [{"messages": _qa("q1", "a1")}]

    def test_members_deduplicated_oldest_first(self, db, tmp_path):
        m1 = _member(db, tmp_path, "v1", ["e1"])
        m2 = _member(db, tmp_path, "v2", ["e1", "e2"])
        _rows(db, "s1", "e1", ("q1", "a1"))
        _rows(db, "s2", "e2", ("q2", "a2"))
        assert anchor_examples(db, [m1.id, m2.id], scope_ids=[]) == [
            {"messages": _qa("q1", "a1")}, {"messages": _qa("q2", "a2")},
        ]

    def test_unknown_member_ignored(self, db):
        assert anchor_examples(db, ["missing"], scope_ids=[]) == []


class TestAnchorByChunkUid:
    """Facts are matched by chunk_uid: re-ingestion gives unchanged facts new experience ids."""

    def _frozen(self, db, tmp_path):
        """v1 trained e1 ("Fact one.") and e2 ("Fact two."); their files were then re-ingested."""
        _exp(db, "e1", "Fact one.")
        _exp(db, "e2", "Fact two.")
        m = _member(db, tmp_path, "v1", ["e1", "e2"])
        _rows(db, "s1", "e1", ("q1", "a1"))
        _rows(db, "s1", "e2", ("q2", "a2"))
        db.supersede_source("file:e1.md")
        db.supersede_source("file:e2.md")
        return m

    def test_unchanged_fact_out_of_scope_anchored_with_old_row(self, db, tmp_path):
        m = self._frozen(db, tmp_path)
        _exp(db, "n1", "Fact one.", status="pending")       # e1 unchanged, new id
        _exp(db, "n2", "Fact two.", status="pending")       # e2 unchanged, new id
        _exp(db, "n3", "Fact three.", status="pending")
        assert anchor_examples(db, [m.id], scope_ids=["n3"]) == [
            {"messages": _qa("q1", "a1")}, {"messages": _qa("q2", "a2")},
        ]

    def test_unchanged_fact_in_scope_under_new_id_not_anchored(self, db, tmp_path):
        m = self._frozen(db, tmp_path)
        _exp(db, "n1", "Fact one.", status="pending")
        _exp(db, "n2", "Fact two.", status="pending")
        assert anchor_examples(db, [m.id], scope_ids=["n1"]) == [{"messages": _qa("q2", "a2")}]
        assert anchor_examples(db, [m.id], scope_ids=["n1", "n2"]) == []

    def test_edited_fact_not_anchored(self, db, tmp_path):
        m = self._frozen(db, tmp_path)
        _exp(db, "n1", "Fact one, edited.", status="pending")   # e1's chunk_uid is gone
        _exp(db, "n2", "Fact two.", status="pending")
        assert anchor_examples(db, [m.id], scope_ids=[]) == [{"messages": _qa("q2", "a2")}]

    def test_deleted_fact_not_anchored(self, db, tmp_path):
        m = self._frozen(db, tmp_path)
        _exp(db, "n2", "Fact two.", status="pending")           # e1 removed from the file
        assert anchor_examples(db, [m.id], scope_ids=[]) == [{"messages": _qa("q2", "a2")}]

    def test_all_deleted_gives_none(self, db, tmp_path):
        m = self._frozen(db, tmp_path)
        assert anchor_examples(db, [m.id], scope_ids=[]) == []

    def test_unchanged_untouched_experience_anchored(self, db, tmp_path):
        """The frozen experience itself is still current (its file did not change)."""
        _exp(db, "e1", "Fact one.")
        m = _member(db, tmp_path, "v1", ["e1"])
        _rows(db, "s1", "e1", ("q1", "a1"))
        assert anchor_examples(db, [m.id], scope_ids=[]) == [{"messages": _qa("q1", "a1")}]

    def test_dedup_by_chunk_uid_across_members(self, db, tmp_path):
        _exp(db, "e1", "Fact one.", status="superseded")
        m1 = _member(db, tmp_path, "v1", ["e1"])
        _exp(db, "e1b", "Fact one.")                            # same fact, re-ingested
        _exp(db, "e2", "Fact two.")
        m2 = _member(db, tmp_path, "v2", ["e1b", "e2"])
        _rows(db, "s1", "e1", ("q1", "a1"))
        _rows(db, "s2", "e1b", ("q1b", "a1"))
        _rows(db, "s2", "e2", ("q2", "a2"))
        assert anchor_examples(db, [m1.id, m2.id], scope_ids=[]) == [
            {"messages": _qa("q1", "a1")}, {"messages": _qa("q2", "a2")},
        ]

    def test_dedup_falls_back_to_member_with_rows(self, db, tmp_path):
        _exp(db, "e1", "Fact one.", status="superseded")
        m1 = _member(db, tmp_path, "v1", ["e1"])                # no stored rows for e1
        _exp(db, "e1b", "Fact one.")
        m2 = _member(db, tmp_path, "v2", ["e1b"])
        _rows(db, "s2", "e1b", ("q1b", "a1"))
        assert anchor_examples(db, [m1.id, m2.id], scope_ids=[]) == [{"messages": _qa("q1b", "a1")}]

    def test_never_uses_validation_rows(self, db, tmp_path):
        _exp(db, "e1", "Fact one.", status="superseded")
        m = _member(db, tmp_path, "v1", ["e1"])
        _rows(db, "s1", "e1", ("held-out?", "secret"), variant="validation")
        _exp(db, "n1", "Fact one.", status="pending")
        db.save_training_examples([TrainingExample(run_id="s2", experience_id="n1", variant="validation",
                                                   messages=_qa("held-out-2?", "secret"))])
        assert anchor_examples(db, [m.id], scope_ids=[]) == []


# ──────────────────────────────────────────────────────────────────────────────
# train_fn
# ──────────────────────────────────────────────────────────────────────────────

class TestTrainFn:
    def test_no_stack_is_bound_method_even_with_anchors(self):
        trainer = MagicMock()
        assert train_fn(trainer, [], [{"messages": []}]) is trainer.train

    def test_stack_without_anchors_unchanged(self):
        fn = train_fn(MagicMock(), ["/a/v1"], [])
        assert fn.keywords == {"stack_paths": ["/a/v1"]}
        assert train_fn(MagicMock(), ["/a/v1"]).keywords == {"stack_paths": ["/a/v1"]}

    def test_stack_with_anchors(self):
        fn = train_fn(MagicMock(), ["/a/v1"], [{"messages": _qa("q", "a")}])
        assert fn.keywords == {"stack_paths": ["/a/v1"],
                               "anchor_examples": [{"messages": _qa("q", "a")}]}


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
    """Supersede the given facts' sources; re-add the `reingest` facts unchanged and the
    `edit` facts with new text (pending, under new ids, as file ingestion does); add
    fact n as pending; run one sweep with the optional scope strategy."""
    from groundcortex.sweep import run_sweep
    for k in (*supersede, *reingest, *edit):
        db.supersede_source(f"file:fact{k}.md")
    for k in reingest:
        db.add_experience(Experience(source=f"file:fact{k}.md", raw_content=f"Fact number {k}.",
                                     content_hash=f"sha_{k}", status="pending"))
    for k in edit:
        db.add_experience(Experience(source=f"file:fact{k}.md", raw_content=f"Fact number {k}, edited.",
                                     content_hash=f"sha_{k}e", status="pending"))
    content = f"Fact number {n}."
    db.add_experience(Experience(source=f"file:fact{n}.md", raw_content=content,
                                 content_hash=f"sha_{n}", status="pending"))
    trainer = MagicMock()
    trainer.train.return_value = _adapter_dir(tmp_path, f"trial_{n}")
    with patch("groundcortex.sweep.FileAdapter.ingest", return_value=[]), \
         patch("groundcortex.sweep.create_trainer", return_value=trainer):
        result = asyncio.run(run_sweep("manual", db, cfg, None, scope_strategy=scope))
    return result, trainer


class TestSweep:
    def test_weight_zero_stacked_call_unchanged(self, db, tmp_path):
        """Flag off: the trainer call is exactly the pre-anchoring stacked call."""
        cfg = _cfg(tmp_path, adapter_stack_depth=1, use_qlora=True)
        with patch("platform.system", return_value="Darwin"):
            r1, t1 = _cycle(db, cfg, tmp_path, 1)
            _, t2 = _cycle(db, cfg, tmp_path, 2, supersede=[1])
        a1 = db.get_run_by_id(r1["run_id"])
        assert t1.train.call_args.kwargs == {}
        args, kwargs = t2.train.call_args
        assert len(args) == 2 and kwargs == {"stack_paths": [a1.adapter_path]}

    def test_anchors_old_fact_out_of_scope(self, db, tmp_path):
        """Fact 1 re-ingested unchanged under a new id, scope = fact 2 only: fact 1 is anchored."""
        cfg = _cfg(tmp_path, adapter_stack_depth=1, use_qlora=True, stack_anchor_weight=1.0)
        with patch("platform.system", return_value="Darwin"):
            r1, t1 = _cycle(db, cfg, tmp_path, 1)
            _, t2 = _cycle(db, cfg, tmp_path, 2, reingest=[1], scope=_OnlyFact(2))
        a1 = db.get_run_by_id(r1["run_id"])
        assert t1.train.call_args.kwargs == {}     # no stack yet: unchanged
        kwargs = t2.train.call_args.kwargs
        assert kwargs["stack_paths"] == [a1.adapter_path]
        anchors = kwargs["anchor_examples"]
        assert len(anchors) == 1
        # The primary (first) training row of fact 1, never its validation probe.
        first = db.get_cached_examples(a1.experience_ids)[0]
        assert first.variant != "validation"
        assert anchors == [{"messages": first.messages}]
        assert "Fact number 1." in anchors[0]["messages"][-1]["content"]

    def test_old_fact_still_in_scope_gives_no_anchors(self, db, tmp_path):
        cfg = _cfg(tmp_path, adapter_stack_depth=1, use_qlora=True, stack_anchor_weight=1.0)
        with patch("platform.system", return_value="Darwin"):
            r1, _ = _cycle(db, cfg, tmp_path, 1)
            _, t2 = _cycle(db, cfg, tmp_path, 2)      # fact 1 retrained (default scope)
        a1 = db.get_run_by_id(r1["run_id"])
        assert t2.train.call_args.kwargs == {"stack_paths": [a1.adapter_path]}

    def test_reingested_fact_back_in_scope_gives_no_anchors(self, db, tmp_path):
        cfg = _cfg(tmp_path, adapter_stack_depth=1, use_qlora=True, stack_anchor_weight=1.0)
        with patch("platform.system", return_value="Darwin"):
            r1, _ = _cycle(db, cfg, tmp_path, 1)
            _, t2 = _cycle(db, cfg, tmp_path, 2, reingest=[1], scope=_OnlyFact(1, 2))
        a1 = db.get_run_by_id(r1["run_id"])
        assert t2.train.call_args.kwargs == {"stack_paths": [a1.adapter_path]}

    def test_edited_or_deleted_fact_not_anchored(self, db, tmp_path):
        cfg = _cfg(tmp_path, adapter_stack_depth=1, use_qlora=True, stack_anchor_weight=1.0)
        with patch("platform.system", return_value="Darwin"):
            _cycle(db, cfg, tmp_path, 1)
            _, t2 = _cycle(db, cfg, tmp_path, 2, edit=[1], scope=_OnlyFact(2))
            r3, _ = _cycle(db, cfg, tmp_path, 3)                # v3 holds 1 (edited), 2, 3
            _, t4 = _cycle(db, cfg, tmp_path, 4, supersede=[2], scope=_OnlyFact(4))
        # Cycle 2: fact 1 was edited, so its old answer is not anchored (nothing else is held).
        assert "anchor_examples" not in t2.train.call_args.kwargs
        # Cycle 4: fact 2 was deleted; facts 1 (edited version) and 3 are anchored.
        a3 = db.get_run_by_id(r3["run_id"])
        kwargs = t4.train.call_args.kwargs
        assert kwargs["stack_paths"] == [a3.adapter_path]
        answers = [a["messages"][-1]["content"] for a in kwargs["anchor_examples"]]
        assert len(answers) == 2
        assert any("Fact number 1, edited." in x for x in answers)
        assert any("Fact number 3." in x for x in answers)
        assert not any("Fact number 2." in x for x in answers)

    def test_depth_zero_ignores_weight(self, db, tmp_path):
        cfg = _cfg(tmp_path, stack_anchor_weight=5.0)
        _cycle(db, cfg, tmp_path, 1)
        _, t2 = _cycle(db, cfg, tmp_path, 2, supersede=[1])
        args, kwargs = t2.train.call_args
        assert len(args) == 2 and kwargs == {}
