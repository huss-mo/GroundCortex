"""Shared fixtures for the GroundCortex test suite."""
from __future__ import annotations

import pytest

from groundcortex.buffer.db import Database
from groundcortex.config import GroundCortexConfig


@pytest.fixture(autouse=True)
def _reset_run_state():
    """The consolidation lock is process-wide; never let one test leak it into the next."""
    from groundcortex import run_state
    run_state.end()
    run_state._last_result = None
    yield
    run_state.end()
    run_state._last_result = None


@pytest.fixture()
def db(tmp_path):
    """Fresh isolated SQLite database for each test."""
    return Database(tmp_path / "test.db")


@pytest.fixture()
def config(tmp_path):
    """Minimal GroundCortexConfig that does not load .env and uses tmp dirs."""
    return GroundCortexConfig(
        _env_file=None,
        output_dir=tmp_path / "data" / "adapters",
        buffer_db=tmp_path / "test.db",
        source_paths=[],
        remote_source_urls=[],
        eval_enabled=False,
        model_name="test-model",
    )
