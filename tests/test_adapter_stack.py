"""Adapter stacking (GROUNDCORTEX_ADAPTER_STACK_DEPTH): bookkeeping, DB, CLI, sweep.

The MLX layer math lives in tests/test_mlx_stack.py.
"""
from __future__ import annotations

import asyncio
import json
import sqlite3
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest
from pydantic import ValidationError

from groundcortex.adapter_stack import (
    AdapterStackError,
    check_depth,
    check_sweep_depth,
    compute_stack,
    deletion_blockers,
    load_run_adapter,
    mismatch_message,
    resolve_stack_paths,
    train_fn,
)
from groundcortex.buffer.db import Database
from groundcortex.config import GroundCortexConfig
from groundcortex.pipeline.models import Experience, Sweep, TrainingRun


def _cfg(tmp_path, **kwargs) -> GroundCortexConfig:
    kwargs.setdefault("root_dir", tmp_path)
    kwargs.setdefault("eval_enabled", False)
    kwargs.setdefault("model_name", "test-model")
    kwargs.setdefault("source_paths", [])
    kwargs.setdefault("remote_source_urls", [])
    kwargs.setdefault("offload_during_training", False)
    return GroundCortexConfig(_env_file=None, **kwargs)


def _adapter_dir(tmp_path, name) -> str:
    p = tmp_path / "adapters" / name
    p.mkdir(parents=True, exist_ok=True)
    (p / "adapters.safetensors").write_bytes(b"x")
    return str(p)


def _run_row(tmp_path, version, stack=(), depth=0, status="complete", **kw) -> TrainingRun:
    return TrainingRun(
        version=version, trigger="manual", adapter_path=_adapter_dir(tmp_path, version),
        model_name="test-model", status=status, stack_depth=depth,
        adapter_stack=list(stack), **kw,
    )


# ──────────────────────────────────────────────────────────────────────────────
# Config
# ──────────────────────────────────────────────────────────────────────────────

class TestConfig:
    def test_default_is_zero(self, config):
        assert config.adapter_stack_depth == 0

    def test_env_var(self, tmp_path, monkeypatch):
        monkeypatch.setenv("GROUNDCORTEX_ADAPTER_STACK_DEPTH", "2")
        assert _cfg(tmp_path).adapter_stack_depth == 2

    def test_negative_rejected(self, tmp_path):
        with pytest.raises(ValidationError):
            _cfg(tmp_path, adapter_stack_depth=-1)


# ──────────────────────────────────────────────────────────────────────────────
# Stack computation
# ──────────────────────────────────────────────────────────────────────────────

def _fake_run(rid, stack):
    return TrainingRun(id=rid, version=rid, trigger="manual", adapter_path="",
                       model_name="m", adapter_stack=list(stack))


class TestComputeStack:
    def test_depth_two_sequence(self):
        """A1 [] -> A2 [A1] -> A3 [A1, A2] -> A4 [A2, A3]."""
        s1 = compute_stack(None, 2)
        a1 = _fake_run("A1", s1)
        s2 = compute_stack(a1, 2)
        a2 = _fake_run("A2", s2)
        s3 = compute_stack(a2, 2)
        a3 = _fake_run("A3", s3)
        s4 = compute_stack(a3, 2)
        assert (s1, s2, s3, s4) == ([], ["A1"], ["A1", "A2"], ["A2", "A3"])

    def test_depth_one(self):
        assert compute_stack(_fake_run("A2", ["A1"]), 1) == ["A2"]

    def test_depth_zero_is_empty(self):
        assert compute_stack(_fake_run("A2", ["A1"]), 0) == []

    def test_no_active_is_empty(self):
        assert compute_stack(None, 3) == []

    def test_other_base_model_is_empty(self):
        assert compute_stack(_fake_run("A1", []), 2, model_name="other") == []


# ──────────────────────────────────────────────────────────────────────────────
# DB migration and round trip
# ──────────────────────────────────────────────────────────────────────────────

_OLD_SCHEMA = """
CREATE TABLE training_runs (
    id TEXT PRIMARY KEY, version TEXT NOT NULL, trigger TEXT NOT NULL,
    adapter_path TEXT NOT NULL, experience_ids TEXT NOT NULL, hyperparams TEXT NOT NULL,
    metrics TEXT, status TEXT NOT NULL DEFAULT 'training',
    is_active INTEGER NOT NULL DEFAULT 0, created_at TEXT NOT NULL, completed_at TEXT
);
CREATE TABLE sweeps (
    id TEXT PRIMARY KEY, status TEXT NOT NULL DEFAULT 'running', param_grid TEXT NOT NULL,
    total INTEGER NOT NULL, created_at TEXT NOT NULL, completed_at TEXT
);
INSERT INTO training_runs VALUES
    ('r1', 'v1', 'cli', '/a/v1', '[]', '{}', NULL, 'complete', 1, '2026-01-01', NULL);
INSERT INTO sweeps VALUES ('s1', 'complete', '[]', 1, '2026-01-01', NULL);
"""


class TestMigration:
    def test_existing_db_gets_defaults_and_is_idempotent(self, tmp_path):
        path = tmp_path / "old.db"
        con = sqlite3.connect(path)
        con.executescript(_OLD_SCHEMA)
        con.commit()
        con.close()

        Database(path)
        db = Database(path)          # second open: migration must be a no-op
        run = db.get_run_by_id("r1")
        assert run.stack_depth == 0
        assert run.adapter_stack == []
        con = sqlite3.connect(path)
        cols = [r[1] for r in con.execute("PRAGMA table_info(training_runs)")]
        scols = [r[1] for r in con.execute("PRAGMA table_info(sweeps)")]
        con.close()
        assert cols.count("stack_depth") == 1 and cols.count("adapter_stack") == 1
        assert scols.count("stack_depth") == 1 and scols.count("adapter_stack") == 1

    def test_training_run_round_trip(self, db, tmp_path):
        run = _run_row(tmp_path, "v3", stack=["a", "b"], depth=2)
        db.create_training_run(run)
        back = db.get_run_by_id(run.id)
        assert back.stack_depth == 2
        assert back.adapter_stack == ["a", "b"]

    def test_default_run_has_depth_zero(self, db, tmp_path):
        run = TrainingRun(version="v1", trigger="cli", adapter_path="/x", model_name="m")
        db.create_training_run(run)
        back = db.get_run_by_id(run.id)
        assert (back.stack_depth, back.adapter_stack) == (0, [])

    def test_sweep_round_trip(self, db):
        sweep = Sweep(param_grid=[{}], total=1, stack_depth=1, adapter_stack=["r9"])
        db.create_sweep(sweep)
        back = db.get_active_sweep()
        assert (back.stack_depth, back.adapter_stack) == (1, ["r9"])

    def test_find_stack_dependents(self, db, tmp_path):
        a1 = _run_row(tmp_path, "v1")
        a2 = _run_row(tmp_path, "v2", stack=[a1.id], depth=1)
        gone = _run_row(tmp_path, "v3", stack=[a1.id], depth=1, status="deleted")
        for r in (a1, a2, gone):
            db.create_training_run(r)
        assert [r.version for r in db.find_stack_dependents(a1.id)] == ["v2"]
        assert db.find_stack_dependents(a2.id) == []
        assert db.stack_member_paths() == {a1.adapter_path}


# ──────────────────────────────────────────────────────────────────────────────
# Depth mismatch, missing members, loading
# ──────────────────────────────────────────────────────────────────────────────

class TestLoadChecks:
    def test_mismatch_message(self, tmp_path):
        run = _run_row(tmp_path, "v4", depth=2)
        with pytest.raises(AdapterStackError) as exc:
            check_depth(run, _cfg(tmp_path, adapter_stack_depth=0))
        assert str(exc.value) == (
            "Adapter v4 was trained with GROUNDCORTEX_ADAPTER_STACK_DEPTH=2, but the "
            "current setting is 0. Set it back to 2, or activate an adapter trained "
            "with depth 0."
        )
        assert str(exc.value) == mismatch_message("v4", 2, 0)

    def test_mismatch_uses_recorded_depth_not_stack_length(self, tmp_path):
        # The first adapter at depth 2 has an empty stack but still depth 2.
        run = _run_row(tmp_path, "v1", depth=2)
        check_depth(run, _cfg(tmp_path, adapter_stack_depth=2))
        with pytest.raises(AdapterStackError):
            check_depth(run, _cfg(tmp_path, adapter_stack_depth=0))

    def test_sweep_resume_mismatch(self, tmp_path):
        sweep = Sweep(stack_depth=1)
        with pytest.raises(AdapterStackError, match="was started with"):
            check_sweep_depth(sweep, _cfg(tmp_path))

    def test_missing_member_files_named(self, db, tmp_path):
        a1 = _run_row(tmp_path, "v1")
        db.create_training_run(a1)
        (Path(a1.adapter_path) / "adapters.safetensors").unlink()
        with pytest.raises(AdapterStackError, match="stacked on adapter v1, whose files are missing"):
            resolve_stack_paths([a1.id], db, "v2")

    def test_deleted_member_named(self, db, tmp_path):
        a1 = _run_row(tmp_path, "v1", status="deleted")
        db.create_training_run(a1)
        with pytest.raises(AdapterStackError, match="stacked on adapter v1, which was deleted"):
            resolve_stack_paths([a1.id], db, "v2")

    def test_unknown_member(self, db):
        with pytest.raises(AdapterStackError, match="no longer exists"):
            resolve_stack_paths(["nope"], db, "v2")

    def test_unstacked_load_is_plain_call(self, db, tmp_path):
        """Depth 0: the manager sees exactly load_adapter(path, version)."""
        run = _run_row(tmp_path, "v1")
        mgr = MagicMock()
        load_run_adapter(mgr, run, db, _cfg(tmp_path))
        mgr.load_adapter.assert_called_once_with(run.adapter_path, "v1")

    def test_stacked_load_passes_member_paths(self, db, tmp_path):
        a1 = _run_row(tmp_path, "v1", depth=1)
        a2 = _run_row(tmp_path, "v2", stack=[a1.id], depth=1)
        db.create_training_run(a1)
        db.create_training_run(a2)
        mgr = MagicMock()
        load_run_adapter(mgr, a2, db, _cfg(tmp_path, adapter_stack_depth=1))
        mgr.load_adapter.assert_called_once_with(
            a2.adapter_path, "v2", stack_paths=[a1.adapter_path])

    def test_load_mismatch_never_touches_manager(self, db, tmp_path):
        a2 = _run_row(tmp_path, "v2", depth=2)
        mgr = MagicMock()
        with pytest.raises(AdapterStackError):
            load_run_adapter(mgr, a2, db, _cfg(tmp_path, adapter_stack_depth=0))
        mgr.load_adapter.assert_not_called()

    def test_train_fn_unstacked_is_bound_method(self):
        trainer = MagicMock()
        assert train_fn(trainer, []) is trainer.train


# ──────────────────────────────────────────────────────────────────────────────
# Backend support
# ──────────────────────────────────────────────────────────────────────────────

class TestBackend:
    def test_peft_manager_rejects_depth(self, tmp_path):
        from groundcortex.inference.manager import create_manager
        cfg = _cfg(tmp_path, adapter_stack_depth=1, use_qlora=False)
        with pytest.raises(AdapterStackError, match="only supported on the MLX backend"):
            create_manager(cfg)

    def test_peft_trainer_rejects_depth(self, tmp_path):
        from groundcortex.training.trainer import create_trainer
        cfg = _cfg(tmp_path, adapter_stack_depth=1, use_qlora=True)
        with patch("platform.system", return_value="Linux"):
            with pytest.raises(AdapterStackError):
                create_trainer(cfg)

    def test_depth_zero_peft_unaffected(self, tmp_path):
        from groundcortex.inference.manager import InferenceManager, create_manager
        assert isinstance(create_manager(_cfg(tmp_path)), InferenceManager)


# ──────────────────────────────────────────────────────────────────────────────
# Delete protection
# ──────────────────────────────────────────────────────────────────────────────

class TestDeleteProtection:
    def _setup(self, tmp_path):
        cfg = _cfg(tmp_path, adapter_stack_depth=1)
        db = Database(cfg.buffer_db)
        a1 = _run_row(tmp_path, "v1", depth=1)
        a2 = _run_row(tmp_path, "v2", stack=[a1.id], depth=1, is_active=True)
        db.create_training_run(a1)
        db.create_training_run(a2)
        db.set_active_run(a2.id)
        return cfg, db, a1, a2

    def test_blockers_listed(self, tmp_path):
        _, db, a1, _ = self._setup(tmp_path)
        assert deletion_blockers(db, a1) == ["v2"]

    def test_running_sweep_blocks(self, tmp_path):
        _, db, a1, a2 = self._setup(tmp_path)
        db.create_sweep(Sweep(stack_depth=1, adapter_stack=[a2.id]))
        assert deletion_blockers(db, a2)[0].startswith("unfinished consolidation")

    def test_cli_delete_refuses_stack_member(self, tmp_path, capsys):
        from groundcortex.__main__ import _cli_delete
        cfg, db, a1, _ = self._setup(tmp_path)
        with pytest.raises(SystemExit):
            _cli_delete(cfg, "v1")
        err = capsys.readouterr().err
        assert "Adapter v1 is part of the adapter stack of: v2" in err
        assert db.get_run_by_id(a1.id).status == "complete"
        assert Path(a1.adapter_path).exists()

    def test_cli_delete_allows_after_dependent_deleted(self, tmp_path):
        from groundcortex.__main__ import _cli_delete
        cfg, db, a1, a2 = self._setup(tmp_path)
        db.unset_active_run()
        _cli_delete(cfg, "v2")
        _cli_delete(cfg, "v1")
        assert db.get_run_by_id(a1.id).status == "deleted"

    def test_cli_clean_keeps_stack_member(self, tmp_path, capsys):
        from groundcortex.__main__ import _cli_clean
        cfg, db, a1, _ = self._setup(tmp_path)
        # A member marked deleted by some other route must still be kept on disk.
        db.update_training_run(a1.id, status="deleted")
        with patch("groundcortex.__main__._port_open", return_value=False):
            _cli_clean(cfg)
        assert Path(a1.adapter_path).exists()
        assert "Kept (stack members of other adapters): 1" in capsys.readouterr().out


# ──────────────────────────────────────────────────────────────────────────────
# Sweep integration (mocked trainer)
# ──────────────────────────────────────────────────────────────────────────────

def _add_pending(db, content):
    db.add_experience(Experience(
        source="file:test.md", raw_content=content,
        content_hash=f"sha_{abs(hash(content))}", status="pending",
    ))


def _cycle(db, cfg, tmp_path, n, inference_manager=None):
    from groundcortex.sweep import run_sweep
    _add_pending(db, f"Fact number {n}.")
    path = _adapter_dir(tmp_path, f"trial_{n}")
    trainer = MagicMock()
    trainer.train.return_value = path
    with patch("groundcortex.sweep.FileAdapter.ingest", return_value=[]), \
         patch("groundcortex.sweep.create_trainer", return_value=trainer):
        result = asyncio.run(run_sweep("manual", db, cfg, inference_manager))
    return result, trainer


class TestSweep:
    def test_depth_zero_trains_unstacked(self, db, tmp_path):
        cfg = _cfg(tmp_path)
        _cycle(db, cfg, tmp_path, 1)
        result, trainer = _cycle(db, cfg, tmp_path, 2)
        # Exactly the pre-stacking call: positional (dataset, version), no kwargs.
        args, kwargs = trainer.train.call_args
        assert len(args) == 2 and kwargs == {}
        run = db.get_run_by_id(result["run_id"])
        assert (run.stack_depth, run.adapter_stack) == (0, [])

    def test_depth_zero_eval_call_unchanged(self, db, tmp_path):
        from groundcortex.evaluation.evaluator import EvaluationResult
        cfg = _cfg(tmp_path, eval_enabled=True)
        res = EvaluationResult(passed=True, recall_pct=1.0, sanity_pct=1.0,
                               probe_count=1, sanity_count=1)
        with patch("groundcortex.evaluation.evaluator.evaluate_adapter",
                   return_value=res) as ev:
            _cycle(db, cfg, tmp_path, 1, inference_manager=MagicMock(generate_base=None))
            _cycle(db, cfg, tmp_path, 2, inference_manager=MagicMock(generate_base=None))
        assert all(len(c.args) == 6 and not c.kwargs for c in ev.call_args_list)

    def test_depth_one_stacks_previous_adapter(self, db, tmp_path):
        cfg = _cfg(tmp_path, adapter_stack_depth=1, use_qlora=True)
        with patch("platform.system", return_value="Darwin"):
            r1, t1 = _cycle(db, cfg, tmp_path, 1)
            r2, t2 = _cycle(db, cfg, tmp_path, 2)
            r3, t3 = _cycle(db, cfg, tmp_path, 3)
        runs = [db.get_run_by_id(r["run_id"]) for r in (r1, r2, r3)]
        assert [r.adapter_stack for r in runs] == [[], [runs[0].id], [runs[1].id]]
        assert all(r.stack_depth == 1 for r in runs)
        assert t1.train.call_args.kwargs == {}
        assert t2.train.call_args.kwargs == {"stack_paths": [runs[0].adapter_path]}
        assert t3.train.call_args.kwargs == {"stack_paths": [runs[1].adapter_path]}

    def test_stacked_winner_served_with_stack(self, db, tmp_path):
        cfg = _cfg(tmp_path, adapter_stack_depth=1, use_qlora=True)
        mgr = MagicMock(generate_base=None)
        mgr.list_loaded_adapters.return_value = []
        with patch("platform.system", return_value="Darwin"):
            r1, _ = _cycle(db, cfg, tmp_path, 1, inference_manager=mgr)
            mgr.load_adapter.reset_mock()
            r2, _ = _cycle(db, cfg, tmp_path, 2, inference_manager=mgr)
        a1 = db.get_run_by_id(r1["run_id"])
        mgr.load_adapter.assert_called_once_with(
            r2["adapter_path"], r2["version"], stack_paths=[a1.adapter_path])

    def test_resume_with_other_depth_fails(self, db, tmp_path):
        from groundcortex.sweep import run_sweep
        db.create_sweep(Sweep(param_grid=[{}], total=1, stack_depth=2))
        with pytest.raises(AdapterStackError, match="was started with GROUNDCORTEX_ADAPTER_STACK_DEPTH=2"):
            asyncio.run(run_sweep("manual", db, _cfg(tmp_path)))

    def test_depth_on_peft_fails_before_training(self, db, tmp_path):
        from groundcortex.sweep import run_sweep
        cfg = _cfg(tmp_path, adapter_stack_depth=1, use_qlora=False)
        with pytest.raises(AdapterStackError):
            asyncio.run(run_sweep("manual", db, cfg))
