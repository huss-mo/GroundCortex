from __future__ import annotations

import json
import re
import sqlite3
from contextlib import contextmanager
from pathlib import Path

from groundcortex.identity import chunk_uid
from groundcortex.pipeline.models import Experience, Sweep, SweepRun, TrainingExample, TrainingRun

_HEADING_LINE = re.compile(r"^(#{1,6})\s+\S")

# Statuses of experiences that belong to the current knowledge state.
_CURRENT = ("pending", "trained")


def _legacy_body(raw_content: str) -> str:
    """Best-effort experience body for rows ingested before chunk_uid existed.

    New rows get their chunk_uid from the exact body at ingestion time. Legacy
    rows only kept raw_content = heading chain + "\\n" + body, so the leading
    heading-chain lines (Markdown headings with strictly increasing level) are
    stripped here. At least one line is always kept as the body.
    """
    lines = raw_content.split("\n")
    k, last_level = 0, 0
    while k < len(lines) - 1:
        m = _HEADING_LINE.match(lines[k])
        if not m or len(m.group(1)) <= last_level:
            break
        last_level = len(m.group(1))
        k += 1
    return "\n".join(lines[k:])


class Database:
    def __init__(self, db_path: Path) -> None:
        self._path = str(db_path)
        self._init_schema()

    @contextmanager
    def _conn(self):
        con = sqlite3.connect(self._path)
        con.row_factory = sqlite3.Row
        con.execute("PRAGMA journal_mode=WAL")
        con.execute("PRAGMA foreign_keys=ON")
        try:
            yield con
            con.commit()
        except Exception:
            con.rollback()
            raise
        finally:
            con.close()

    # ------------------------------------------------------------------
    # Schema
    # ------------------------------------------------------------------

    def _init_schema(self) -> None:
        with self._conn() as con:
            con.executescript("""
                CREATE TABLE IF NOT EXISTS source_files (
                    path         TEXT PRIMARY KEY,
                    adapter_name TEXT NOT NULL,
                    file_hash    TEXT NOT NULL,
                    last_seen    TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS experiences (
                    id           TEXT PRIMARY KEY,
                    source       TEXT NOT NULL,
                    raw_content  TEXT NOT NULL,
                    entities     TEXT NOT NULL,
                    content_hash TEXT NOT NULL,
                    status       TEXT NOT NULL DEFAULT 'pending',
                    run_id       TEXT,
                    created_at   TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS training_runs (
                    id             TEXT PRIMARY KEY,
                    version        TEXT NOT NULL,
                    trigger        TEXT NOT NULL,
                    adapter_path   TEXT NOT NULL,
                    experience_ids TEXT NOT NULL,
                    hyperparams    TEXT NOT NULL,
                    metrics        TEXT,
                    status         TEXT NOT NULL DEFAULT 'training',
                    is_active      INTEGER NOT NULL DEFAULT 0,
                    created_at     TEXT NOT NULL,
                    completed_at   TEXT
                );

                CREATE TABLE IF NOT EXISTS training_examples (
                    id            TEXT PRIMARY KEY,
                    run_id        TEXT NOT NULL,
                    experience_id TEXT,
                    variant       TEXT NOT NULL,
                    messages      TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS sweeps (
                    id           TEXT PRIMARY KEY,
                    status       TEXT NOT NULL DEFAULT 'running',
                    param_grid   TEXT NOT NULL,
                    total        INTEGER NOT NULL,
                    created_at   TEXT NOT NULL,
                    completed_at TEXT
                );

                CREATE TABLE IF NOT EXISTS sweep_runs (
                    id            TEXT PRIMARY KEY,
                    sweep_id      TEXT NOT NULL REFERENCES sweeps(id),
                    combo_index   INTEGER NOT NULL,
                    params        TEXT NOT NULL,
                    status        TEXT NOT NULL DEFAULT 'pending',
                    recall_pct    REAL,
                    sanity_pct    REAL,
                    adapter_path  TEXT,
                    created_at    TEXT NOT NULL,
                    completed_at  TEXT
                );
            """)
            # Migration: add model_name column if not present (idempotent)
            try:
                con.execute(
                    "ALTER TABLE training_runs ADD COLUMN model_name TEXT NOT NULL DEFAULT ''"
                )
            except sqlite3.OperationalError:
                pass  # column already exists

            # Migration: experience text identity (idempotent) + backfill
            try:
                con.execute("ALTER TABLE experiences ADD COLUMN chunk_uid TEXT")
            except sqlite3.OperationalError:
                pass  # column already exists
            legacy = con.execute(
                "SELECT id, raw_content FROM experiences WHERE chunk_uid IS NULL"
            ).fetchall()
            if legacy:
                con.executemany(
                    "UPDATE experiences SET chunk_uid = ? WHERE id = ?",
                    [(chunk_uid(_legacy_body(r["raw_content"])), r["id"]) for r in legacy],
                )
            con.execute(
                "CREATE INDEX IF NOT EXISTS idx_experiences_chunk_uid ON experiences(chunk_uid)"
            )

            # Migration: explicit training scope recorded on a sweep (idempotent)
            try:
                con.execute("ALTER TABLE sweeps ADD COLUMN scope_ids TEXT")
            except sqlite3.OperationalError:
                pass  # column already exists

            # Migration: adapter stacking (idempotent). Existing rows get
            # depth 0 and an empty stack, i.e. trained over the base model.
            for table in ("training_runs", "sweeps"):
                for ddl in (
                    "stack_depth INTEGER NOT NULL DEFAULT 0",
                    "adapter_stack TEXT NOT NULL DEFAULT '[]'",
                ):
                    try:
                        con.execute(f"ALTER TABLE {table} ADD COLUMN {ddl}")
                    except sqlite3.OperationalError:
                        pass  # column already exists

            # Controller decisions (sidecar, keyed by experience id) and
            # per-probe quality-gate results (longitudinal eval log).
            con.executescript("""
                CREATE TABLE IF NOT EXISTS experience_control (
                    experience_id          TEXT PRIMARY KEY,
                    route                  TEXT,
                    importance             REAL NOT NULL DEFAULT 0,
                    surprise               REAL,
                    consolidation_strength REAL NOT NULL DEFAULT 0,
                    last_consolidated_at   TEXT,
                    next_review_at         TEXT
                );

                CREATE TABLE IF NOT EXISTS experience_evals (
                    id            INTEGER PRIMARY KEY AUTOINCREMENT,
                    run_id        TEXT NOT NULL,
                    experience_id TEXT NOT NULL,
                    probe_variant TEXT NOT NULL,
                    passed        INTEGER NOT NULL,
                    score         REAL,
                    ts            TEXT NOT NULL
                );

                CREATE INDEX IF NOT EXISTS idx_experience_evals_exp
                    ON experience_evals(experience_id);
            """)

    # ------------------------------------------------------------------
    # source_files
    # ------------------------------------------------------------------

    def get_file_hash(self, path: str) -> str | None:
        with self._conn() as con:
            row = con.execute(
                "SELECT file_hash FROM source_files WHERE path = ?", (path,)
            ).fetchone()
            return row["file_hash"] if row else None

    def upsert_file(self, path: str, adapter_name: str, file_hash: str, last_seen: str) -> None:
        with self._conn() as con:
            con.execute(
                """
                INSERT INTO source_files (path, adapter_name, file_hash, last_seen)
                VALUES (?, ?, ?, ?)
                ON CONFLICT(path) DO UPDATE SET
                    file_hash  = excluded.file_hash,
                    last_seen  = excluded.last_seen
                """,
                (path, adapter_name, file_hash, last_seen),
            )

    # ------------------------------------------------------------------
    # experiences
    # ------------------------------------------------------------------

    def supersede_source(self, source: str) -> None:
        with self._conn() as con:
            con.execute(
                "UPDATE experiences SET status = 'superseded' WHERE source = ?", (source,)
            )

    def add_experience(self, exp: Experience) -> None:
        with self._conn() as con:
            con.execute(
                """
                INSERT INTO experiences
                    (id, source, raw_content, entities, content_hash, status, run_id, created_at,
                     chunk_uid)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    exp.id, exp.source, exp.raw_content,
                    json.dumps(exp.entities), exp.content_hash,
                    exp.status, exp.run_id, exp.created_at,
                    exp.chunk_uid if exp.chunk_uid is not None
                    else chunk_uid(_legacy_body(exp.raw_content)),
                ),
            )

    def count_pending(self) -> int:
        with self._conn() as con:
            row = con.execute(
                "SELECT COUNT(*) AS n FROM experiences WHERE status = 'pending'"
            ).fetchone()
            return row["n"]

    def get_pending(self) -> list[Experience]:
        with self._conn() as con:
            rows = con.execute(
                "SELECT * FROM experiences WHERE status = 'pending'"
            ).fetchall()
            return [self._row_to_experience(r) for r in rows]

    def get_training_scope(self) -> list[Experience]:
        """All experiences eligible for training: pending + trained (excludes superseded)."""
        with self._conn() as con:
            rows = con.execute(
                "SELECT * FROM experiences WHERE status IN ('pending', 'trained')"
            ).fetchall()
            return [self._row_to_experience(r) for r in rows]

    def mark_trained(self, ids: list[str], run_id: str) -> None:
        if not ids:
            return
        placeholders = ",".join("?" * len(ids))
        with self._conn() as con:
            con.execute(
                f"UPDATE experiences SET status = 'trained', run_id = ? WHERE id IN ({placeholders})",
                [run_id, *ids],
            )

    def requeue_failed_sweep_experiences(self) -> int:
        """Set experiences back to 'pending' if the sweep that first trained them failed.

        A sweep marks its new experiences 'trained' before the trials run. When
        every trial fails no adapter holds that knowledge, so without this the
        next run would find nothing pending and skip. Returns the number requeued.

        An experience keeps the run_id of the first sweep that marked it, even
        after a later sweep trains it successfully as part of the full scope. So
        an experience listed in any registered training run is left alone: an
        adapter was trained on it. A sweep whose trials all fail registers none.
        """
        with self._conn() as con:
            cur = con.execute(
                """
                UPDATE experiences SET status = 'pending', run_id = NULL
                WHERE status = 'trained'
                  AND run_id IN (SELECT id FROM sweeps WHERE status = 'failed')
                  AND NOT EXISTS (
                      SELECT 1 FROM training_runs tr, json_each(tr.experience_ids) j
                      WHERE tr.status IN ('complete', 'no-pass', 'deleted')
                        AND j.value = experiences.id
                  )
                """
            )
            return cur.rowcount

    @staticmethod
    def _row_to_experience(row: sqlite3.Row) -> Experience:
        return Experience(
            id=row["id"],
            source=row["source"],
            raw_content=row["raw_content"],
            entities=json.loads(row["entities"]),
            content_hash=row["content_hash"],
            status=row["status"],
            run_id=row["run_id"],
            created_at=row["created_at"],
            chunk_uid=row["chunk_uid"],
        )

    def get_experiences(self, ids: list[str]) -> list[Experience]:
        """Experiences by id, in the order given (unknown ids are skipped)."""
        if not ids:
            return []
        placeholders = ",".join("?" * len(ids))
        with self._conn() as con:
            rows = con.execute(
                f"SELECT * FROM experiences WHERE id IN ({placeholders})", ids
            ).fetchall()
        by_id = {r["id"]: self._row_to_experience(r) for r in rows}
        return [by_id[i] for i in ids if i in by_id]

    def current_chunk_uids(self, uids: list[str]) -> set[str]:
        """The given chunk_uids carried by at least one current (pending or trained) experience."""
        if not uids:
            return set()
        placeholders = ",".join("?" * len(uids))
        with self._conn() as con:
            rows = con.execute(
                f"""
                SELECT DISTINCT chunk_uid FROM experiences
                WHERE chunk_uid IN ({placeholders}) AND status IN ('pending', 'trained')
                """,
                uids,
            ).fetchall()
        return {r["chunk_uid"] for r in rows}

    def first_seen_by_chunk_uid(self, uids: list[str]) -> dict[str, str]:
        """Earliest created_at of any experience (any status) carrying each chunk_uid."""
        if not uids:
            return {}
        placeholders = ",".join("?" * len(uids))
        with self._conn() as con:
            rows = con.execute(
                f"""
                SELECT chunk_uid, MIN(created_at) AS first_seen FROM experiences
                WHERE chunk_uid IN ({placeholders}) GROUP BY chunk_uid
                """,
                uids,
            ).fetchall()
        return {r["chunk_uid"]: r["first_seen"] for r in rows}

    def get_source_history(self, source: str) -> list[dict]:
        """Every experience ever ingested from source (any status), in insertion order."""
        with self._conn() as con:
            rows = con.execute(
                "SELECT id, raw_content, chunk_uid, created_at, status FROM experiences "
                "WHERE source = ? ORDER BY rowid ASC",
                (source,),
            ).fetchall()
        return [dict(r) for r in rows]

    def nth_latest_cycle_start(self, n: int) -> str:
        """created_at of the n-th most recent consolidation cycle (sweeps row).

        "" when fewer than n cycles exist (every timestamp is newer); for n <= 0
        "9999", which no ISO timestamp exceeds.
        """
        if n <= 0:
            return "9999"  # sorts after every ISO 8601 timestamp
        with self._conn() as con:
            row = con.execute(
                "SELECT created_at FROM sweeps ORDER BY created_at DESC LIMIT 1 OFFSET ?",
                (n - 1,),
            ).fetchone()
        return row["created_at"] if row else ""

    def count_cycles_since(self, ts: str) -> int:
        """Number of consolidation cycles (sweeps rows, trained or not) started after ts."""
        with self._conn() as con:
            row = con.execute(
                "SELECT COUNT(*) AS n FROM sweeps WHERE created_at > ?", (ts,)
            ).fetchone()
            return row["n"]

    # ------------------------------------------------------------------
    # experience_control (controller decisions)
    # ------------------------------------------------------------------

    _CONTROL_FIELDS = (
        "route", "importance", "surprise", "consolidation_strength",
        "last_consolidated_at", "next_review_at",
    )

    def get_control(self, experience_ids: list[str]) -> dict[str, dict]:
        """experience_control rows for the given ids, keyed by experience id."""
        if not experience_ids:
            return {}
        placeholders = ",".join("?" * len(experience_ids))
        with self._conn() as con:
            rows = con.execute(
                f"SELECT * FROM experience_control WHERE experience_id IN ({placeholders})",
                experience_ids,
            ).fetchall()
        return {r["experience_id"]: dict(r) for r in rows}

    def latest_control_by_chunk_uid(self, uids: list[str]) -> dict[str, dict]:
        """Most recent experience_control row per chunk_uid, across all snapshots.

        Lets per-fact state (strength, review schedule) survive re-ingestion: when
        a source changes, unchanged facts get new experience ids but keep their
        chunk_uid. "Most recent" = the latest last_consolidated_at, then the
        latest experience created_at.
        """
        if not uids:
            return {}
        placeholders = ",".join("?" * len(uids))
        with self._conn() as con:
            rows = con.execute(
                f"""
                SELECT e.chunk_uid AS uid, c.*
                FROM experience_control c
                JOIN experiences e ON e.id = c.experience_id
                WHERE e.chunk_uid IN ({placeholders})
                ORDER BY COALESCE(c.last_consolidated_at, '') ASC, e.created_at ASC
                """,
                uids,
            ).fetchall()
        out: dict[str, dict] = {}
        for r in rows:  # ascending order: the last row per uid wins
            d = dict(r)
            out[d.pop("uid")] = d
        return out

    def upsert_control(self, experience_id: str, **fields) -> None:
        unknown = set(fields) - set(self._CONTROL_FIELDS)
        if unknown:
            raise ValueError(f"Unknown experience_control fields: {sorted(unknown)}")
        with self._conn() as con:
            con.execute(
                "INSERT OR IGNORE INTO experience_control (experience_id) VALUES (?)",
                (experience_id,),
            )
            if fields:
                set_clause = ", ".join(f"{k} = ?" for k in fields)
                con.execute(
                    f"UPDATE experience_control SET {set_clause} WHERE experience_id = ?",
                    [*fields.values(), experience_id],
                )

    # ------------------------------------------------------------------
    # experience_evals (per-probe quality-gate log)
    # ------------------------------------------------------------------

    def add_experience_evals(self, rows: list[dict]) -> None:
        """Insert per-probe results: dicts with run_id, experience_id,
        probe_variant, passed, score, ts."""
        if not rows:
            return
        with self._conn() as con:
            con.executemany(
                """
                INSERT INTO experience_evals
                    (run_id, experience_id, probe_variant, passed, score, ts)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                [
                    (r["run_id"], r["experience_id"], r["probe_variant"],
                     int(bool(r["passed"])), r.get("score"), r["ts"])
                    for r in rows
                ],
            )

    def get_experience_evals(
        self, run_id: str | None = None, experience_ids: list[str] | None = None,
    ) -> list[dict]:
        conditions, params = [], []
        if run_id is not None:
            conditions.append("run_id = ?")
            params.append(run_id)
        if experience_ids is not None:
            if not experience_ids:
                return []
            conditions.append(f"experience_id IN ({','.join('?' * len(experience_ids))})")
            params.extend(experience_ids)
        where = f"WHERE {' AND '.join(conditions)}" if conditions else ""
        with self._conn() as con:
            rows = con.execute(
                f"SELECT * FROM experience_evals {where} ORDER BY id ASC", params
            ).fetchall()
        return [dict(r) for r in rows]

    def evals_by_chunk_uid(self, uids: list[str]) -> dict[str, list[dict]]:
        """All eval rows for every experience carrying each chunk_uid, oldest first."""
        if not uids:
            return {}
        placeholders = ",".join("?" * len(uids))
        with self._conn() as con:
            rows = con.execute(
                f"""
                SELECT e.chunk_uid AS uid, v.*
                FROM experience_evals v
                JOIN experiences e ON e.id = v.experience_id
                WHERE e.chunk_uid IN ({placeholders})
                ORDER BY v.id ASC
                """,
                uids,
            ).fetchall()
        out: dict[str, list[dict]] = {}
        for r in rows:
            d = dict(r)
            out.setdefault(d.pop("uid"), []).append(d)
        return out

    # ------------------------------------------------------------------
    # training_runs
    # ------------------------------------------------------------------

    def create_training_run(self, run: TrainingRun) -> None:
        with self._conn() as con:
            con.execute(
                """
                INSERT INTO training_runs
                    (id, version, trigger, adapter_path, experience_ids,
                     hyperparams, metrics, status, is_active, created_at, completed_at,
                     model_name, stack_depth, adapter_stack)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    run.id, run.version, run.trigger, run.adapter_path,
                    json.dumps(run.experience_ids), json.dumps(run.hyperparams),
                    json.dumps(run.metrics) if run.metrics else None,
                    run.status, int(run.is_active), run.created_at, run.completed_at,
                    run.model_name, run.stack_depth, json.dumps(run.adapter_stack),
                ),
            )

    def update_training_run(self, run_id: str, **fields) -> None:
        if not fields:
            return
        # Serialize special types
        if "experience_ids" in fields:
            fields["experience_ids"] = json.dumps(fields["experience_ids"])
        if "hyperparams" in fields:
            fields["hyperparams"] = json.dumps(fields["hyperparams"])
        if "metrics" in fields and fields["metrics"] is not None:
            fields["metrics"] = json.dumps(fields["metrics"])
        if "adapter_stack" in fields:
            fields["adapter_stack"] = json.dumps(fields["adapter_stack"])
        if "is_active" in fields:
            fields["is_active"] = int(fields["is_active"])

        set_clause = ", ".join(f"{k} = ?" for k in fields)
        with self._conn() as con:
            con.execute(
                f"UPDATE training_runs SET {set_clause} WHERE id = ?",
                [*fields.values(), run_id],
            )

    def set_active_run(self, run_id: str) -> None:
        with self._conn() as con:
            con.execute("UPDATE training_runs SET is_active = 0")
            con.execute("UPDATE training_runs SET is_active = 1 WHERE id = ?", (run_id,))

    def unset_active_run(self) -> None:
        """Clear is_active on all runs (no adapter active = base model)."""
        with self._conn() as con:
            con.execute("UPDATE training_runs SET is_active = 0")

    def mark_deleted(self, run_id: str) -> None:
        """Soft-delete: mark status='deleted' and clear is_active."""
        with self._conn() as con:
            con.execute(
                "UPDATE training_runs SET status = 'deleted', is_active = 0 WHERE id = ?",
                (run_id,),
            )

    def get_active_run(self) -> TrainingRun | None:
        with self._conn() as con:
            row = con.execute(
                "SELECT * FROM training_runs WHERE is_active = 1"
            ).fetchone()
            return self._row_to_run(row) if row else None

    def get_latest_run(self) -> TrainingRun | None:
        """Return the most recently created training run of any status, or None."""
        with self._conn() as con:
            row = con.execute(
                "SELECT * FROM training_runs ORDER BY created_at DESC, rowid DESC LIMIT 1"
            ).fetchone()
            return self._row_to_run(row) if row else None

    def get_evaluating_run(self) -> TrainingRun | None:
        """Return the most recent run stuck in 'evaluating' status, or None."""
        with self._conn() as con:
            row = con.execute(
                "SELECT * FROM training_runs WHERE status = 'evaluating' ORDER BY created_at DESC LIMIT 1"
            ).fetchone()
            return self._row_to_run(row) if row else None

    def get_run_by_version(self, version: str) -> TrainingRun | None:
        with self._conn() as con:
            row = con.execute(
                "SELECT * FROM training_runs WHERE version = ?", (version,)
            ).fetchone()
            return self._row_to_run(row) if row else None

    def get_run_by_id(self, run_id: str) -> TrainingRun | None:
        with self._conn() as con:
            row = con.execute(
                "SELECT * FROM training_runs WHERE id = ?", (run_id,)
            ).fetchone()
            return self._row_to_run(row) if row else None

    def list_runs(self) -> list[TrainingRun]:
        with self._conn() as con:
            rows = con.execute(
                "SELECT * FROM training_runs ORDER BY created_at DESC"
            ).fetchall()
            return [self._row_to_run(r) for r in rows]

    def next_version(self) -> str:
        with self._conn() as con:
            row = con.execute("SELECT COUNT(*) AS n FROM training_runs").fetchone()
            return f"v{row['n'] + 1}"

    @staticmethod
    def _row_to_run(row: sqlite3.Row) -> TrainingRun:
        return TrainingRun(
            id=row["id"],
            version=row["version"],
            trigger=row["trigger"],
            adapter_path=row["adapter_path"],
            experience_ids=json.loads(row["experience_ids"]),
            hyperparams=json.loads(row["hyperparams"]),
            model_name=row["model_name"],
            metrics=json.loads(row["metrics"]) if row["metrics"] else None,
            status=row["status"],
            is_active=bool(row["is_active"]),
            created_at=row["created_at"],
            completed_at=row["completed_at"],
            stack_depth=row["stack_depth"],
            adapter_stack=json.loads(row["adapter_stack"] or "[]"),
        )

    def find_stack_dependents(self, run_id: str) -> list[TrainingRun]:
        """Runs (not deleted or failed) whose recorded adapter stack contains run_id."""
        with self._conn() as con:
            rows = con.execute(
                "SELECT * FROM training_runs WHERE status NOT IN ('deleted', 'failed') "
                "AND adapter_stack LIKE ? ORDER BY created_at ASC",
                (f'%"{run_id}"%',),
            ).fetchall()
        runs = [self._row_to_run(r) for r in rows]
        return [r for r in runs if run_id in r.adapter_stack]

    def stack_member_paths(self) -> set[str]:
        """Adapter paths of every run that is a stack member of a live run or sweep.

        Live = training runs not deleted or failed, plus unfinished sweeps.
        Cleanup routines must not remove these directories.
        """
        with self._conn() as con:
            stacks = [
                r["adapter_stack"] for r in con.execute(
                    "SELECT adapter_stack FROM training_runs "
                    "WHERE status NOT IN ('deleted', 'failed') AND adapter_stack != '[]'"
                ).fetchall()
            ] + [
                r["adapter_stack"] for r in con.execute(
                    "SELECT adapter_stack FROM sweeps "
                    "WHERE status = 'running' AND adapter_stack != '[]'"
                ).fetchall()
            ]
            ids = {rid for s in stacks for rid in json.loads(s or "[]")}
            if not ids:
                return set()
            placeholders = ",".join("?" * len(ids))
            rows = con.execute(
                f"SELECT adapter_path FROM training_runs WHERE id IN ({placeholders})",
                list(ids),
            ).fetchall()
        return {r["adapter_path"] for r in rows if r["adapter_path"]}

    def live_adapter_paths(self) -> set[str]:
        """Adapter paths of every training run that is not deleted or failed.

        A sweep winner's training run reuses the winning trial's directory, so
        these paths also appear in sweep_runs. Cleanup routines must not remove
        them.
        """
        with self._conn() as con:
            rows = con.execute(
                "SELECT adapter_path FROM training_runs "
                "WHERE status NOT IN ('deleted', 'failed') AND adapter_path != ''"
            ).fetchall()
        return {r["adapter_path"] for r in rows if r["adapter_path"]}

    def find_running_sweeps_stacked_on(self, run_id: str) -> list[Sweep]:
        """Unfinished sweeps whose trials are trained on top of run_id."""
        with self._conn() as con:
            rows = con.execute(
                "SELECT * FROM sweeps WHERE status = 'running' AND adapter_stack LIKE ?",
                (f'%"{run_id}"%',),
            ).fetchall()
        sweeps = [self._row_to_sweep(r) for r in rows]
        return [s for s in sweeps if run_id in s.adapter_stack]

    # ------------------------------------------------------------------
    # training_examples
    # ------------------------------------------------------------------

    def save_training_examples(self, examples: list[TrainingExample]) -> None:
        if not examples:
            return
        with self._conn() as con:
            con.executemany(
                """
                INSERT INTO training_examples (id, run_id, experience_id, variant, messages)
                VALUES (?, ?, ?, ?, ?)
                """,
                [
                    (ex.id, ex.run_id, ex.experience_id, ex.variant, json.dumps(ex.messages))
                    for ex in examples
                ],
            )

    def get_validation_examples(self, experience_ids: list[str]) -> list[TrainingExample]:
        """Fetch held-out validation examples (variant='validation') for a set of experiences."""
        if not experience_ids:
            return []
        placeholders = ",".join("?" * len(experience_ids))
        with self._conn() as con:
            rows = con.execute(
                f"""
                SELECT * FROM training_examples
                WHERE variant = 'validation' AND experience_id IN ({placeholders})
                """,
                experience_ids,
            ).fetchall()
            return [
                TrainingExample(
                    id=r["id"],
                    run_id=r["run_id"],
                    experience_id=r["experience_id"],
                    variant=r["variant"],
                    messages=json.loads(r["messages"]),
                )
                for r in rows
            ]

    def cleanup_interrupted_runs(self) -> list[str]:
        """Mark stuck runs as failed at server startup.

        - training_runs with status='training' → 'failed' (legacy; new code never creates these)
        - sweep_runs with status='running' → 'failed' (training was in-flight when server died)
        - sweep_runs with status='evaluating' are left as-is (training done, eval will resume)

        Returns adapter paths from failed training_runs for optional disk cleanup.
        """
        with self._conn() as con:
            rows = con.execute(
                "SELECT id, adapter_path FROM training_runs WHERE status = 'training'"
            ).fetchall()
            if rows:
                con.execute(
                    "UPDATE training_runs SET status = 'failed' WHERE status = 'training'"
                )
            con.execute(
                "UPDATE sweep_runs SET status = 'failed' WHERE status = 'running'"
            )
        return [row["adapter_path"] for row in rows if row["adapter_path"]]

    # ------------------------------------------------------------------
    # sweeps
    # ------------------------------------------------------------------

    def create_sweep(self, sweep: Sweep) -> Sweep:
        with self._conn() as con:
            con.execute(
                """
                INSERT INTO sweeps (id, status, param_grid, total, created_at, completed_at,
                                    scope_ids, stack_depth, adapter_stack)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    sweep.id, sweep.status, json.dumps(sweep.param_grid),
                    sweep.total, sweep.created_at, sweep.completed_at,
                    json.dumps(sweep.scope_ids) if sweep.scope_ids is not None else None,
                    sweep.stack_depth, json.dumps(sweep.adapter_stack),
                ),
            )
        return sweep

    def get_active_sweep(self) -> Sweep | None:
        """Return the most recent sweep with status='running', or None."""
        with self._conn() as con:
            row = con.execute(
                "SELECT * FROM sweeps WHERE status = 'running' ORDER BY created_at DESC LIMIT 1"
            ).fetchone()
            return self._row_to_sweep(row) if row else None

    def get_latest_finished_sweep(self) -> Sweep | None:
        """Return the most recent sweep that is no longer running, or None."""
        with self._conn() as con:
            row = con.execute(
                "SELECT * FROM sweeps WHERE status != 'running' "
                "ORDER BY COALESCE(completed_at, created_at) DESC, rowid DESC LIMIT 1"
            ).fetchone()
            return self._row_to_sweep(row) if row else None

    def update_sweep(self, sweep_id: str, **fields) -> None:
        if not fields:
            return
        if "param_grid" in fields:
            fields["param_grid"] = json.dumps(fields["param_grid"])
        set_clause = ", ".join(f"{k} = ?" for k in fields)
        with self._conn() as con:
            con.execute(
                f"UPDATE sweeps SET {set_clause} WHERE id = ?",
                [*fields.values(), sweep_id],
            )

    @staticmethod
    def _row_to_sweep(row: sqlite3.Row) -> Sweep:
        return Sweep(
            id=row["id"],
            status=row["status"],
            param_grid=json.loads(row["param_grid"]),
            total=row["total"],
            created_at=row["created_at"],
            completed_at=row["completed_at"],
            scope_ids=json.loads(row["scope_ids"]) if row["scope_ids"] else None,
            stack_depth=row["stack_depth"],
            adapter_stack=json.loads(row["adapter_stack"] or "[]"),
        )

    # ------------------------------------------------------------------
    # sweep_runs
    # ------------------------------------------------------------------

    def create_sweep_run(self, run: SweepRun) -> SweepRun:
        with self._conn() as con:
            con.execute(
                """
                INSERT INTO sweep_runs
                    (id, sweep_id, combo_index, params, status,
                     recall_pct, sanity_pct, adapter_path, created_at, completed_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    run.id, run.sweep_id, run.combo_index, json.dumps(run.params),
                    run.status, run.recall_pct, run.sanity_pct,
                    run.adapter_path, run.created_at, run.completed_at,
                ),
            )
        return run

    def update_sweep_run(self, run_id: str, **fields) -> None:
        if not fields:
            return
        if "params" in fields:
            fields["params"] = json.dumps(fields["params"])
        set_clause = ", ".join(f"{k} = ?" for k in fields)
        with self._conn() as con:
            con.execute(
                f"UPDATE sweep_runs SET {set_clause} WHERE id = ?",
                [*fields.values(), run_id],
            )

    def get_sweep_runs(self, sweep_id: str) -> list[SweepRun]:
        with self._conn() as con:
            rows = con.execute(
                "SELECT * FROM sweep_runs WHERE sweep_id = ? ORDER BY combo_index ASC",
                (sweep_id,),
            ).fetchall()
            return [self._row_to_sweep_run(r) for r in rows]

    @staticmethod
    def _row_to_sweep_run(row: sqlite3.Row) -> SweepRun:
        return SweepRun(
            id=row["id"],
            sweep_id=row["sweep_id"],
            combo_index=row["combo_index"],
            params=json.loads(row["params"]),
            status=row["status"],
            recall_pct=row["recall_pct"],
            sanity_pct=row["sanity_pct"],
            adapter_path=row["adapter_path"],
            created_at=row["created_at"],
            completed_at=row["completed_at"],
        )

    def backfill_model_name(self, model_name: str) -> None:
        """Set model_name for rows that predate model tracking (model_name = '')."""
        with self._conn() as con:
            con.execute(
                "UPDATE training_runs SET model_name = ? WHERE model_name = ''",
                (model_name,),
            )

    def list_switchable_runs(
        self,
        include_no_pass: bool = False,
        model_name: str | None = None,
    ) -> list[TrainingRun]:
        """Non-deleted complete runs sorted oldest-first.

        When include_no_pass=True, no-pass runs are also included (used by
        force-mode switch to allow negative index resolution across all loadable
        adapters). When model_name is provided, only runs for that base model
        are returned.
        """
        statuses = ("complete", "no-pass") if include_no_pass else ("complete",)
        placeholders = ",".join("?" * len(statuses))
        conditions = [f"status IN ({placeholders})"]
        params: list = list(statuses)
        if model_name is not None:
            conditions.append("model_name = ?")
            params.append(model_name)
        where = " AND ".join(conditions)
        with self._conn() as con:
            rows = con.execute(
                f"SELECT * FROM training_runs WHERE {where} ORDER BY created_at ASC",
                params,
            ).fetchall()
            return [self._row_to_run(r) for r in rows]

    def get_cached_examples(self, experience_ids: list[str]) -> list[TrainingExample]:
        """Load the full training set of each already-trained experience.

        For every experience, returns all of its training rows written by the
        most recent run that has training rows for it, in insertion order. The
        held-out validation probe (variant='validation') is never returned, so
        it cannot leak into a training set, and a run that saved only a probe
        for an experience is not treated as having trained it.

        The most recent run is the one whose sweep (or, for runs written before
        sweeps existed, training run) has the latest created_at. Run ids found
        in neither table rank below known runs, and ties fall back to insertion
        order.
        """
        if not experience_ids:
            return []
        placeholders = ",".join("?" * len(experience_ids))
        with self._conn() as con:
            rows = con.execute(
                f"""
                WITH runs AS (
                    SELECT te.experience_id,
                           te.run_id,
                           MAX(COALESCE(s.created_at, tr.created_at, '')) AS run_created_at,
                           MAX(te.rowid) AS last_rowid
                    FROM training_examples te
                    LEFT JOIN sweeps s ON s.id = te.run_id
                    LEFT JOIN training_runs tr ON tr.id = te.run_id
                    WHERE te.experience_id IN ({placeholders})
                      AND te.variant != 'validation'
                    GROUP BY te.experience_id, te.run_id
                ),
                latest AS (
                    SELECT experience_id, run_id
                    FROM (
                        SELECT experience_id, run_id,
                               ROW_NUMBER() OVER (
                                   PARTITION BY experience_id
                                   ORDER BY run_created_at DESC, last_rowid DESC
                               ) AS rn
                        FROM runs
                    )
                    WHERE rn = 1
                )
                SELECT te.*
                FROM training_examples te
                INNER JOIN latest ON te.experience_id = latest.experience_id
                                 AND te.run_id = latest.run_id
                WHERE te.variant != 'validation'
                ORDER BY te.rowid
                """,
                experience_ids,
            ).fetchall()
            return [
                TrainingExample(
                    id=r["id"],
                    run_id=r["run_id"],
                    experience_id=r["experience_id"],
                    variant=r["variant"],
                    messages=json.loads(r["messages"]),
                )
                for r in rows
            ]
