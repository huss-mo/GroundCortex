"""Training-scope seam, controller-off guarantees, controller config, and the
chunk_uid / control / eval-log schema."""
from __future__ import annotations

import asyncio
import json
import sqlite3
import sys
import uuid
from unittest.mock import MagicMock, patch

import pytest

from groundcortex.buffer.db import Database, _legacy_body
from groundcortex.config import ControllerConfig, GroundCortexConfig
from groundcortex.identity import chunk_uid
from groundcortex.pipeline.models import Experience, TrainingExample


def _run(coro):
    return asyncio.run(coro)


def _cfg(tmp_path, **kwargs) -> GroundCortexConfig:
    kwargs.setdefault("root_dir", tmp_path)
    kwargs.setdefault("eval_enabled", False)
    kwargs.setdefault("model_name", "test-model")
    kwargs.setdefault("source_paths", [])
    kwargs.setdefault("remote_source_urls", [])
    kwargs.setdefault("offload_during_training", False)
    return GroundCortexConfig(_env_file=None, **kwargs)


def _patch_trainer(adapter_path):
    from pathlib import Path
    Path(adapter_path).mkdir(parents=True, exist_ok=True)
    instance = MagicMock()
    instance.train.return_value = adapter_path
    return patch("groundcortex.sweep.create_trainer", return_value=instance), instance


def _add(db, content, status="pending", run_id=None) -> Experience:
    exp = Experience(source="file:k.md", raw_content=content,
                     content_hash=f"h-{uuid.uuid4()}", status=status, run_id=run_id)
    db.add_experience(exp)
    return exp


def _rows(run_id, exp_id, n, variant="direct", tag="cached"):
    return [
        TrainingExample(run_id=run_id, experience_id=exp_id, variant=variant, messages=[
            {"role": "user", "content": f"{tag} q{i} {exp_id[:4]}"},
            {"role": "assistant", "content": f"{tag} a{i}"},
        ])
        for i in range(n)
    ]


def _seed_history(db):
    """One trained experience with a previous run's rows (5 training + 1 validation,
    saved in the order sweep.py saves them), and one new pending experience."""
    old = _add(db, "## Old\nAn old fact that was trained before.", status="trained", run_id="s0")
    db.save_training_examples(_rows("s0", old.id, 5))
    db.save_training_examples(_rows("s0", old.id, 1, variant="validation", tag="val"))
    new = _add(db, "## New\nA new fact that is still pending.")
    return old, new


def _legacy_expected_dataset(db) -> list[dict]:
    """Training set exactly as the pre-controller curriculum built it (master e41a5f9):
    cached rows of trained experiences (get_cached_examples) + generated rows of
    pending experiences (template fallback, no model) + regularization."""
    from groundcortex.pipeline.curriculum import _load_regularization
    from groundcortex.pipeline.generator import ExampleGenerator

    scope = db.get_training_scope()
    trained = [e.id for e in scope if e.status == "trained"]
    cached = db.get_cached_examples(trained)
    gen = ExampleGenerator(None)
    new = [ex for e in scope if e.status == "pending" for ex in gen.generate(e, "x")]
    reg = _load_regularization("x")
    return [{"messages": ex.messages} for ex in cached + new + reg]


# ---------------------------------------------------------------------------
# Controller OFF (default): unchanged behaviour
# ---------------------------------------------------------------------------

class TestControllerOff:
    def test_disabled_by_default(self, tmp_path):
        assert _cfg(tmp_path).controller.enabled is False
        assert ControllerConfig().enabled is False

    def test_off_training_set_identical_to_legacy(self, tmp_path, db):
        from groundcortex.consolidator import run_consolidation
        _seed_history(db)
        expected = _legacy_expected_dataset(db)
        expected_ids = sorted(e.id for e in db.get_training_scope())
        ctx, trainer = _patch_trainer(str(tmp_path / "a" / "t0"))
        with ctx:
            result = _run(run_consolidation("mcp", db, _cfg(tmp_path)))
        assert result["status"] == "complete"
        assert "scope" not in result
        dataset = trainer.train.call_args.args[0]
        assert list(dataset) == expected
        run = db.get_run_by_version(result["version"])
        assert sorted(run.experience_ids) == expected_ids
        assert db.count_pending() == 0

    def test_off_never_imports_or_enters_controller(self, tmp_path, db, monkeypatch):
        from groundcortex.consolidator import run_consolidation
        # Make any import of the controller module fail loudly.
        monkeypatch.setitem(sys.modules, "groundcortex.controller", None)
        _seed_history(db)
        ctx, trainer = _patch_trainer(str(tmp_path / "a" / "t0"))
        with ctx, patch("httpx.get") as http_get:
            result = _run(run_consolidation("mcp", db, _cfg(tmp_path)))
        assert result["status"] == "complete"
        trainer.train.assert_called_once()
        http_get.assert_not_called()                 # no feed fetch
        con = sqlite3.connect(str(tmp_path / "test.db"))
        try:
            assert con.execute("SELECT COUNT(*) FROM experience_control").fetchone()[0] == 0
            assert con.execute("SELECT scope_ids FROM sweeps").fetchone()[0] is None
        finally:
            con.close()

    def test_off_with_controller_settings_still_inert(self, tmp_path, db, monkeypatch):
        from groundcortex.consolidator import run_consolidation
        monkeypatch.setitem(sys.modules, "groundcortex.controller", None)
        _seed_history(db)
        expected = _legacy_expected_dataset(db)
        cfg = _cfg(tmp_path, controller=ControllerConfig(
            enabled=False, feed_base_url="http://x", budget_k=1, maturation_cycles=9))
        ctx, trainer = _patch_trainer(str(tmp_path / "a" / "t0"))
        with ctx:
            _run(run_consolidation("mcp", db, cfg))
        assert list(trainer.train.call_args.args[0]) == expected

    def test_on_routes_through_controller_scope(self, tmp_path, db):
        from groundcortex.consolidator import run_consolidation
        _seed_history(db)
        cfg = _cfg(tmp_path, controller=ControllerConfig(enabled=True))
        ctx, _ = _patch_trainer(str(tmp_path / "a" / "t0"))
        with ctx, patch("groundcortex.controller.ControllerScope.select",
                        return_value=None) as sel:
            result = _run(run_consolidation("mcp", db, cfg))
        sel.assert_called_once()
        assert result["status"] == "complete"


# ---------------------------------------------------------------------------
# Explicit scope (subset strategy)
# ---------------------------------------------------------------------------

class TestSubsetScope:
    def test_trains_only_requested_plus_regularization(self, tmp_path, db):
        from groundcortex.pipeline.scope import SubsetScope
        from groundcortex.sweep import run_sweep
        a = _add(db, "## A\nFirst fact for the subset test, long enough.")
        b = _add(db, "## B\nSecond fact for the subset test, long enough.")
        ctx, trainer = _patch_trainer(str(tmp_path / "a" / "t0"))
        with ctx:
            result = _run(run_sweep("mcp", db, _cfg(tmp_path), None,
                                    scope_strategy=SubsetScope([a.id])))
        dataset = list(trainer.train.call_args.args[0])
        assert len(dataset) == 5 + 19
        text = json.dumps(dataset)
        assert "First fact" in text and "Second fact" not in text
        assert db.get_run_by_version(result["version"]).experience_ids == [a.id]
        assert result["scope"] == {"strategy": "subset", "experiences": 1}
        # B was processed (examples generated & cached), just not trained on
        assert db.count_pending() == 0
        assert len(db.get_latest_training_examples([b.id])) == 5

    def test_selected_trained_experience_reuses_all_rows_never_validation(self, tmp_path, db):
        from groundcortex.pipeline.scope import SubsetScope
        from groundcortex.sweep import run_sweep
        old, new = _seed_history(db)
        ctx, trainer = _patch_trainer(str(tmp_path / "a" / "t0"))
        with ctx:
            _run(run_sweep("mcp", db, _cfg(tmp_path), None,
                           scope_strategy=SubsetScope([old.id])))
        dataset = list(trainer.train.call_args.args[0])
        text = json.dumps(dataset)
        assert len(dataset) == 5 + 19
        assert "cached q4" in text and "val q0" not in text and "still pending" not in text

    def test_unknown_or_superseded_ids_ignored(self, db):
        from groundcortex.pipeline.scope import SubsetScope
        a = _add(db, "## A\nA current fact that stays in scope.")
        s = _add(db, "## S\nA superseded fact.", status="superseded")
        assert SubsetScope([a.id, s.id, "nope", a.id]).select(db, "r") == [a.id]

    def test_resume_reuses_recorded_scope(self, tmp_path, db):
        from groundcortex.pipeline.models import Sweep, SweepRun
        from groundcortex.sweep import run_sweep
        a = _add(db, "## A\nFirst fact for the resume test, long enough.", status="trained", run_id="s0")
        b = _add(db, "## B\nSecond fact for the resume test, long enough.", status="trained", run_id="s0")
        db.save_training_examples(_rows("s0", a.id, 5) + _rows("s0", b.id, 5))
        sweep = db.create_sweep(Sweep(param_grid=[{}], total=1, scope_ids=[b.id]))
        cfg = _cfg(tmp_path)
        db.create_sweep_run(SweepRun(sweep_id=sweep.id, combo_index=0,
                                     params={"learning_rate": 5e-4, "epochs": 25, "rank": 32,
                                             "alpha": 64, "batch_size": 2,
                                             "gradient_accumulation": 2,
                                             "num_lora_layers": 0}))
        ctx, trainer = _patch_trainer(str(tmp_path / "a" / "t0"))
        with ctx:
            result = _run(run_sweep("mcp", db, cfg, None))
        assert db.get_run_by_version(result["version"]).experience_ids == [b.id]
        assert len(trainer.train.call_args.args[0]) == 5 + 19


# ---------------------------------------------------------------------------
# Config: GROUNDCORTEX_CONTROLLER__* group, flat variables unchanged
# ---------------------------------------------------------------------------

class TestControllerConfig:
    def test_env_vars(self, tmp_path, monkeypatch):
        monkeypatch.setenv("GROUNDCORTEX_CONTROLLER__ENABLED", "true")
        monkeypatch.setenv("GROUNDCORTEX_CONTROLLER__FEED_BASE_URL", "http://gm:4292")
        monkeypatch.setenv("GROUNDCORTEX_CONTROLLER__FEED_WORKSPACE", "cls")
        monkeypatch.setenv("GROUNDCORTEX_CONTROLLER__BUDGET_K", "7")
        monkeypatch.setenv("GROUNDCORTEX_CONTROLLER__ALPHA_SURPRISE", "0.5")
        monkeypatch.setenv("GROUNDCORTEX_CONTROLLER__CHUNK_TOKENIZER", "TikToken")
        monkeypatch.setenv("GROUNDCORTEX_MODEL_NAME", "flat-model")
        monkeypatch.setenv("GROUNDCORTEX_RANK", "16")
        cfg = GroundCortexConfig(_env_file=None, root_dir=tmp_path)
        cc = cfg.controller
        assert (cc.enabled, cc.feed_base_url, cc.feed_workspace, cc.budget_k) == (
            True, "http://gm:4292", "cls", 7)
        assert cc.alpha_surprise == 0.5 and cc.chunk_tokenizer == "tiktoken"
        assert cc.chunk_tokens == 400 and cc.chunk_overlap == 80   # defaults kept
        assert cfg.model_name == "flat-model" and cfg.rank == [16]

    def test_env_file(self, tmp_path):
        env = tmp_path / "gc.env"
        env.write_text(
            "GROUNDCORTEX_CONTROLLER__ENABLED=true\n"
            "GROUNDCORTEX_CONTROLLER__FEED_TOKEN=tok\n"
            "GROUNDCORTEX_CONTROLLER__SR_EASE=2.0\n"
            'GROUNDCORTEX_SOURCE_PATHS=["/a.md","/b.md"]\n'
            "GROUNDCORTEX_LEARNING_RATE=[1e-5, 5e-6]\n",
            encoding="utf-8",
        )
        cfg = GroundCortexConfig(_env_file=str(env), root_dir=tmp_path)
        assert cfg.controller.enabled and cfg.controller.feed_token == "tok"
        assert cfg.controller.sr_ease == 2.0
        assert [p.name for p in cfg.source_paths] == ["a.md", "b.md"]
        assert cfg.learning_rate == [1e-5, 5e-6]

    def test_bad_tokenizer_rejected(self):
        with pytest.raises(ValueError):
            ControllerConfig(chunk_tokenizer="bpe")

    def test_training_defaults_unchanged(self, tmp_path):
        cfg = _cfg(tmp_path)
        assert (cfg.rank, cfg.alpha, cfg.learning_rate, cfg.epochs,
                cfg.batch_size, cfg.gradient_accumulation) == (
            [32], [64], [5e-4], [25], [2], [2])


# ---------------------------------------------------------------------------
# Schema: chunk_uid, experience_control, experience_evals, sweeps.scope_ids
# ---------------------------------------------------------------------------

_LEGACY_SCHEMA = """
CREATE TABLE source_files (path TEXT PRIMARY KEY, adapter_name TEXT NOT NULL,
    file_hash TEXT NOT NULL, last_seen TEXT NOT NULL);
CREATE TABLE experiences (id TEXT PRIMARY KEY, source TEXT NOT NULL, raw_content TEXT NOT NULL,
    entities TEXT NOT NULL, content_hash TEXT NOT NULL, status TEXT NOT NULL DEFAULT 'pending',
    run_id TEXT, created_at TEXT NOT NULL);
CREATE TABLE sweeps (id TEXT PRIMARY KEY, status TEXT NOT NULL DEFAULT 'running',
    param_grid TEXT NOT NULL, total INTEGER NOT NULL, created_at TEXT NOT NULL, completed_at TEXT);
"""


class TestSchema:
    def test_migration_backfills_chunk_uid_and_is_idempotent(self, tmp_path):
        path = tmp_path / "legacy.db"
        con = sqlite3.connect(str(path))
        con.executescript(_LEGACY_SCHEMA)
        rows = [
            ("e1", "# Title\n## Section\nThe fact body text.", "trained"),
            ("e2", "A headingless fact body.", "pending"),
            ("e3", "## A\n#### Deep heading kept as body", "pending"),
        ]
        for i, raw, st in rows:
            con.execute("INSERT INTO experiences VALUES (?,?,?,?,?,?,?,?)",
                        (i, "file:x", raw, "[]", "h", st, None, "2026-01-01T00:00:00+00:00"))
        con.execute("INSERT INTO sweeps VALUES ('s','complete','[]',1,'t',NULL)")
        con.commit()
        con.close()

        db = Database(path)
        Database(path)  # second open: no error, no change
        by_id = {e.id: e for e in db.get_training_scope()}
        assert by_id["e1"].chunk_uid == chunk_uid("The fact body text.")
        assert by_id["e2"].chunk_uid == chunk_uid("A headingless fact body.")
        assert by_id["e3"].chunk_uid == chunk_uid("#### Deep heading kept as body")
        assert by_id["e1"].status == "trained"   # data preserved
        con = sqlite3.connect(str(path))
        tables = {r[0] for r in con.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        assert {"experience_control", "experience_evals"} <= tables
        assert con.execute("SELECT scope_ids FROM sweeps").fetchone()[0] is None
        con.close()

    def test_legacy_body(self):
        assert _legacy_body("# T\n## S\nbody\nmore") == "body\nmore"
        assert _legacy_body("only one line") == "only one line"
        assert _legacy_body("## S") == "## S"
        assert _legacy_body("## B\n# A\nx") == "# A\nx"   # levels must increase

    def test_ingestion_sets_chunk_uid_from_body(self, tmp_path, db):
        from groundcortex.ingestion.file_adapter import FileAdapter
        crlf = tmp_path / "crlf.md"
        crlf.write_bytes("# Top\r\n## Sub\r\n\r\nCafé opens at seven every weekday morning.\r\n"
                         .encode("utf-8"))
        nfd = tmp_path / "nfd.md"
        nfd.write_bytes("Café opens at seven every weekday morning.\n".encode("utf-8"))
        cfg = _cfg(tmp_path, source_paths=[crlf, nfd])
        FileAdapter(cfg, db).ingest()
        e1, e2 = sorted(db.get_training_scope(), key=lambda e: e.source)
        assert e1.raw_content.startswith("# Top")       # heading chain kept in raw_content
        assert e1.chunk_uid == e2.chunk_uid == chunk_uid("Café opens at seven every weekday morning.")

    def test_split_sections_unchanged(self, tmp_path):
        from groundcortex.ingestion.file_adapter import _split_sections, split_sections_with_body
        cfg = _cfg(tmp_path)
        text = "# A\n\nPara one is long enough here.\n\n## B\n\n" + " ".join(["w"] * 60)
        pairs = split_sections_with_body(text, cfg)
        assert _split_sections(text, cfg) == [raw for raw, _ in pairs]
        assert pairs[0] == ("# A\nPara one is long enough here.", "Para one is long enough here.")
        assert all(raw.endswith(body) for raw, body in pairs)

    def test_control_upsert_and_unknown_field(self, db):
        e = _add(db, "fact one is here")
        db.upsert_control(e.id, route="weights", surprise=1.5)
        db.upsert_control(e.id, importance=2.0)
        row = db.get_control([e.id])[e.id]
        assert (row["route"], row["surprise"], row["importance"],
                row["consolidation_strength"]) == ("weights", 1.5, 2.0, 0)
        with pytest.raises(ValueError):
            db.upsert_control(e.id, bogus=1)

    def test_experience_evals_roundtrip(self, db):
        db.add_experience_evals([
            {"run_id": "r", "experience_id": "e", "probe_variant": "validation",
             "passed": True, "score": 0.75, "ts": "t"},
        ])
        rows = db.get_experience_evals(run_id="r")
        assert rows[0]["passed"] == 1 and rows[0]["score"] == 0.75
        assert db.get_experience_evals(experience_ids=[]) == []


class TestEvaluatorProbes:
    def test_probes_returned_per_recall_probe(self, tmp_path):
        from groundcortex.evaluation.evaluator import evaluate_adapter
        empty_reg = tmp_path / "reg.json"
        empty_reg.write_text("[]", encoding="utf-8")
        ex = TrainingExample(run_id="r", experience_id="exp-1", variant="validation", messages=[
            {"role": "user", "content": "Where is the lab?"},
            {"role": "assistant", "content": "basement lab"},
        ])
        db = MagicMock()
        db.get_validation_examples.return_value = [ex]
        mgr = MagicMock()
        mgr.generate.return_value = "It is the basement lab."
        mgr.generate_base.return_value = "4"
        cfg = MagicMock(eval_validation_threshold=0.6, eval_sanity_threshold=0.6, eval_max_probes=20)
        with patch("groundcortex.evaluation.evaluator._REGULARIZATION_PATH", empty_reg):
            res = evaluate_adapter("p", "v1", ["exp-1"], db, mgr, cfg)
        assert res.probes == [{"experience_id": "exp-1", "probe_variant": "validation",
                               "passed": True, "score": 1.0}]
        assert res.recall_pct == 1.0
