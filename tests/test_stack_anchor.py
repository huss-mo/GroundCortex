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

def _member(db, tmp_path, version, experience_ids):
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


def _cycle(db, cfg, tmp_path, n, supersede=()):
    """Supersede the given facts' sources, add fact n as pending, run one sweep."""
    from groundcortex.sweep import run_sweep
    for k in supersede:
        db.supersede_source(f"file:fact{k}.md")
    content = f"Fact number {n}."
    db.add_experience(Experience(source=f"file:fact{n}.md", raw_content=content,
                                 content_hash=f"sha_{n}", status="pending"))
    trainer = MagicMock()
    trainer.train.return_value = _adapter_dir(tmp_path, f"trial_{n}")
    with patch("groundcortex.sweep.FileAdapter.ingest", return_value=[]), \
         patch("groundcortex.sweep.create_trainer", return_value=trainer):
        result = asyncio.run(run_sweep("manual", db, cfg, None))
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
        cfg = _cfg(tmp_path, adapter_stack_depth=1, use_qlora=True, stack_anchor_weight=1.0)
        with patch("platform.system", return_value="Darwin"):
            r1, t1 = _cycle(db, cfg, tmp_path, 1)
            _, t2 = _cycle(db, cfg, tmp_path, 2, supersede=[1])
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

    def test_depth_zero_ignores_weight(self, db, tmp_path):
        cfg = _cfg(tmp_path, stack_anchor_weight=5.0)
        _cycle(db, cfg, tmp_path, 1)
        _, t2 = _cycle(db, cfg, tmp_path, 2, supersede=[1])
        args, kwargs = t2.train.call_args
        assert len(args) == 2 and kwargs == {}
