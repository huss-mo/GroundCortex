"""GroundCortex service entry point.

Starts three concurrent services in a single asyncio event loop:
  1. FastMCP server  - pipeline control tools for AI agents
  2. FastAPI server  - OpenAI-compatible /v1/chat/completions inference
  3. APScheduler     - cron-triggered automatic consolidation (if enabled)

Usage:
    groundcortex                      # start as background daemon (same as --start)
    groundcortex --start              # start daemon, stopping any running instance first
    groundcortex --stop               # stop the running daemon
    groundcortex --switch v2          # switch active adapter
    groundcortex --switch -1          # switch to latest adapter
    groundcortex --switch base        # unload LoRA, use base model
    groundcortex --list               # list trained adapters
    groundcortex --status             # show server and adapter status
    groundcortex --delete v1          # soft-delete an adapter
    groundcortex --train              # trigger the consolidation/training pipeline
"""
from __future__ import annotations

import asyncio
import logging
import os
import sys
from pathlib import Path

import uvicorn
from starlette.middleware.trustedhost import TrustedHostMiddleware


def _get_root_dir() -> Path:
    # Duplicated from config/__init__.py to avoid circular import at startup.
    raw = os.environ.get("GROUNDCORTEX_ROOT_DIR")
    if raw:
        return Path(raw).expanduser()
    return Path.home() / ".groundcortex"


def _seed_example_config() -> None:
    """Copy bundled .env.example into root_dir on first run (idempotent)."""
    import importlib.resources as pkg_resources
    root = _get_root_dir()
    try:
        root.mkdir(parents=True, exist_ok=True)
    except Exception:
        return
    dest = root / ".env.example"
    if not dest.exists():
        try:
            ref = pkg_resources.files("groundcortex.config").joinpath(".env.example")
            dest.write_bytes(ref.read_bytes())
        except Exception:
            pass  # non-fatal


def wrap_trusted_hosts(asgi_app, allowed_hosts_cfg: str):
    """Wrap an ASGI app with DNS rebinding protection.

    When allowed_hosts_cfg is non-empty, only requests whose Host header matches
    localhost, 127.0.0.1, or one of the comma-separated values in allowed_hosts_cfg
    are accepted; others receive 400. When empty, the app is returned unchanged
    (all hosts accepted - safe when the server is bound to 127.0.0.1).

    Ports are stripped from configured entries before comparison: Starlette's
    TrustedHostMiddleware compares against the hostname only (it strips the port
    from the incoming Host header), so "192.168.1.50:4343" and "192.168.1.50"
    are equivalent as configured values.
    """
    extra = [h.strip() for h in allowed_hosts_cfg.split(",") if h.strip()]
    if not extra:
        return asgi_app
    # Strip port from each entry - TrustedHostMiddleware compares hostname-only.
    hostnames = [h.split(":")[0] for h in extra]
    return TrustedHostMiddleware(
        asgi_app,
        allowed_hosts=["localhost", "127.0.0.1"] + hostnames,
    )


# Force UTF-8 file I/O on Windows (required for TRL's Jinja template files).
os.environ.setdefault("PYTHONUTF8", "1")

from groundcortex.buffer.db import Database
from groundcortex.config import GroundCortexConfig

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s - %(message)s",
)
logger = logging.getLogger("groundcortex")


# ──────────────────────────────────────────────────────────────────────────────
# Daemon management (--start / --stop)
# ──────────────────────────────────────────────────────────────────────────────

def _data_dir(config) -> Path:
    return Path(config.buffer_db).parent


def _pid_file(config) -> Path:
    return _data_dir(config) / "groundcortex.pid"


def _log_file(config) -> Path:
    return _data_dir(config) / "groundcortex.log"


def _read_pid(pid_file: Path) -> int | None:
    try:
        return int(pid_file.read_text().strip())
    except (FileNotFoundError, ValueError, OSError):
        return None


def _process_alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
        return True
    except (ProcessLookupError, PermissionError):
        return False


def _cli_stop(config, quiet: bool = False) -> bool:
    """Send SIGTERM to the daemon and remove the PID file. Returns True if stopped."""
    import signal
    import time

    pid_file = _pid_file(config)
    pid = _read_pid(pid_file)

    if pid is None:
        if not quiet:
            print("GroundCortex is not running.")
        return False

    if not _process_alive(pid):
        pid_file.unlink(missing_ok=True)
        if not quiet:
            print("GroundCortex is not running (stale PID file removed).")
        return False

    os.kill(pid, signal.SIGTERM)
    for _ in range(50):        # wait up to 5 s
        time.sleep(0.1)
        if not _process_alive(pid):
            break
    else:
        os.kill(pid, signal.SIGKILL)

    pid_file.unlink(missing_ok=True)
    if not quiet:
        print(f"GroundCortex stopped (PID {pid}).")
    return True


def _cli_start(config) -> None:
    import subprocess

    _cli_stop(config, quiet=True)   # restart semantics: stop first if running

    # Adapter stacking pre-flight: report a depth mismatch here rather than
    # only in the daemon's log (the daemon would refuse to start).
    from groundcortex.adapter_stack import AdapterStackError, check_depth, require_supported_backend
    try:
        if config.adapter_stack_depth > 0:
            require_supported_backend(config)
        active = Database(config.buffer_db).get_active_run()
        if active and active.status == "complete":
            check_depth(active, config)
    except AdapterStackError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        sys.exit(1)

    log_file = _log_file(config)
    log_file.parent.mkdir(parents=True, exist_ok=True)

    with open(log_file, "a") as log_fh:
        proc = subprocess.Popen(
            [sys.executable, "-m", "groundcortex", "--foreground"],
            stdout=log_fh,
            stderr=log_fh,
            start_new_session=True,
            close_fds=True,
        )

    _pid_file(config).write_text(str(proc.pid))
    print(f"GroundCortex started (PID {proc.pid}).")
    print(f"Logs : {log_file}")
    print(f"Stop : groundcortex --stop")


# ──────────────────────────────────────────────────────────────────────────────
# CLI helper functions (no server required except --switch)
# ──────────────────────────────────────────────────────────────────────────────

def _complete_runs_asc(db, include_no_pass: bool = False, model_name: str | None = None):
    """Switchable runs sorted oldest-first, optionally filtered by base model."""
    return db.list_switchable_runs(include_no_pass=include_no_pass, model_name=model_name)


def _resolve_version(version_arg: str, runs):
    """Return the TrainingRun matching a version name or negative index, or None."""
    try:
        idx = int(version_arg)
        if idx < 0:
            return runs[idx] if abs(idx) <= len(runs) else None
    except ValueError:
        pass
    return next((r for r in runs if r.version == version_arg), None)


def _cli_switch(config, version: str, force: bool = False) -> None:
    import json
    import urllib.error
    import urllib.request

    # Use 127.0.0.1 when the configured host is 0.0.0.0 (bind-all address).
    connect_host = "127.0.0.1" if config.inference_host in ("0.0.0.0", "::") else config.inference_host
    url = f"http://{connect_host}:{config.inference_port}/v1/control/switch"
    headers = {"Content-Type": "application/json"}
    if config.inference_api_key:
        headers["Authorization"] = f"Bearer {config.inference_api_key}"

    data = json.dumps({"version": version, "force": force}).encode()
    req = urllib.request.Request(url, data=data, headers=headers, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=10) as resp:
            body = json.loads(resp.read())
        active = body.get("active_version") or "base"
        prev = body.get("previous_version") or "base"
        if body.get("noop"):
            print(f"Already active: {active}")
        else:
            print(f"Switched: {prev} → {active}")
    except urllib.error.HTTPError as exc:
        raw = exc.read()
        try:
            detail = json.loads(raw).get("detail", exc.reason)
        except Exception:
            detail = exc.reason or f"HTTP {exc.code}"
        print(f"Error: {detail}", file=sys.stderr)
        sys.exit(1)
    except (urllib.error.URLError, OSError):
        if version == "base":
            # Server is down - update the DB directly so --delete can proceed.
            db = Database(config.buffer_db)
            active = db.get_active_run()
            if active is None:
                print("Already active: base")
            else:
                db.unset_active_run()
                print(f"Switched: {active.version} → base (offline)")
        else:
            print(
                "Error: Server is not running. Start it with: groundcortex --start",
                file=sys.stderr,
            )
            sys.exit(1)


def _cli_train(config) -> None:
    import json
    import urllib.error
    import urllib.request

    connect_host = "127.0.0.1" if config.inference_host in ("0.0.0.0", "::") else config.inference_host
    url = f"http://{connect_host}:{config.inference_port}/v1/control/train"
    headers = {"Content-Type": "application/json"}
    if config.inference_api_key:
        headers["Authorization"] = f"Bearer {config.inference_api_key}"

    req = urllib.request.Request(url, data=b"{}", headers=headers, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=10) as resp:
            result = json.loads(resp.read())
        status = result.get("status", "unknown")
        if status == "started":
            print("Training started.")
            print("Monitor: groundcortex --status")
            print(f"Logs:    {_log_file(config)}")
        else:
            print(f"Unexpected response: {result}")
    except urllib.error.HTTPError as exc:
        raw = exc.read()
        try:
            detail = json.loads(raw).get("detail", exc.reason)
        except Exception:
            detail = exc.reason or f"HTTP {exc.code}"
        print(f"Error: {detail}", file=sys.stderr)
        sys.exit(1)
    except (urllib.error.URLError, OSError):
        print(
            "Error: Server is not running. Start it with: groundcortex --start",
            file=sys.stderr,
        )
        sys.exit(1)


def _path_key(p: str) -> str:
    """Normalised form of an adapter path, for comparing DB entries."""
    return os.path.normcase(os.path.abspath(p))


def _cli_clean(config) -> None:
    import shutil

    if _port_open(config.inference_host, config.inference_port):
        print(
            "Error: Server is running. Stop it first with: groundcortex --stop",
            file=sys.stderr,
        )
        sys.exit(1)

    db = Database(config.buffer_db)

    # Mark legacy training_runs stuck in transient states as failed
    legacy_failed = 0
    with db._conn() as con:
        rows = con.execute(
            "SELECT id FROM training_runs WHERE status IN ('training', 'evaluating')"
        ).fetchall()
        if rows:
            con.execute(
                "UPDATE training_runs SET status = 'failed' WHERE status IN ('training', 'evaluating')"
            )
            legacy_failed = len(rows)

    # Mark sweep_runs stuck in 'running' as failed (evaluating ones are left for resume)
    sweep_runs_failed = 0
    with db._conn() as con:
        rows = con.execute(
            "SELECT id FROM sweep_runs WHERE status = 'running'"
        ).fetchall()
        if rows:
            con.execute("UPDATE sweep_runs SET status = 'failed' WHERE status = 'running'")
            sweep_runs_failed = len(rows)

    # Mark open sweeps as failed
    sweeps_failed = 0
    with db._conn() as con:
        rows = con.execute("SELECT id FROM sweeps WHERE status = 'running'").fetchall()
        if rows:
            con.execute("UPDATE sweeps SET status = 'failed' WHERE status = 'running'")
            sweeps_failed = len(rows)

    # Adapter dirs still needed as a frozen stack member of a live adapter are
    # never removed (always empty at GROUNDCORTEX_ADAPTER_STACK_DEPTH=0).
    protected = {_path_key(p) for p in db.stack_member_paths()}
    kept_for_stack: list[str] = []

    # Dirs of trained adapters (training runs not failed or deleted, plus the
    # active one) are never removed. A sweep winner's training run points at
    # the winning trial's directory, which is also listed in sweep_runs.
    active_run = db.get_active_run()
    active_path = active_run.adapter_path if active_run else None
    in_use = {_path_key(p) for p in db.live_adapter_paths()}
    if active_path:
        in_use.add(_path_key(active_path))
    kept_in_use: set[str] = set()

    def _removable(p: str) -> bool:
        key = _path_key(p)
        if key in protected:
            kept_for_stack.append(p)
            return False
        if key in in_use:
            kept_in_use.add(key)
            return False
        return Path(p).exists()

    # Remove adapter dirs for failed/deleted training_runs
    dirs_removed = 0
    with db._conn() as con:
        rows = con.execute(
            "SELECT adapter_path FROM training_runs WHERE status IN ('failed', 'deleted') AND adapter_path != ''"
        ).fetchall()
    for row in rows:
        p = row["adapter_path"] if hasattr(row, "__getitem__") else row[0]
        if p and _removable(p):
            shutil.rmtree(p, ignore_errors=True)
            dirs_removed += 1

    # Remove sweep_run adapter dirs (losing, failed or interrupted trials)
    sweep_dirs_removed = 0
    with db._conn() as con:
        rows = con.execute(
            "SELECT adapter_path FROM sweep_runs WHERE adapter_path IS NOT NULL"
        ).fetchall()
    for row in rows:
        p = row["adapter_path"] if hasattr(row, "__getitem__") else row[0]
        if p and _removable(p):
            shutil.rmtree(p, ignore_errors=True)
            sweep_dirs_removed += 1

    print(f"Legacy training_runs marked failed : {legacy_failed}")
    print(f"Sweep_runs marked failed           : {sweep_runs_failed}")
    print(f"Sweeps marked failed               : {sweeps_failed}")
    print(f"Adapter dirs removed               : {dirs_removed + sweep_dirs_removed}")
    if kept_in_use:
        print(f"Adapter dirs kept (trained adapters): {len(kept_in_use)}")
    if kept_for_stack:
        print(f"Kept (stack members of other adapters): {len(set(kept_for_stack))}")
        for p in sorted(set(kept_for_stack)):
            print(f"  {p}")


def _cli_dry_run(config) -> None:
    import json
    import urllib.error
    import urllib.request

    connect_host = "127.0.0.1" if config.inference_host in ("0.0.0.0", "::") else config.inference_host
    url = f"http://{connect_host}:{config.inference_port}/v1/control/dry-run"
    headers = {"Content-Type": "application/json"}
    if config.inference_api_key:
        headers["Authorization"] = f"Bearer {config.inference_api_key}"

    req = urllib.request.Request(url, data=b"{}", headers=headers, method="POST")
    try:
        with urllib.request.urlopen(req) as resp:
            result = json.loads(resp.read())
    except urllib.error.HTTPError as exc:
        raw = exc.read()
        try:
            detail = json.loads(raw).get("detail", exc.reason)
        except Exception:
            detail = exc.reason or f"HTTP {exc.code}"
        print(f"Error: {detail}", file=sys.stderr)
        sys.exit(1)
    except (urllib.error.URLError, OSError):
        print(
            "Error: Server is not running. Start it with: groundcortex --start",
            file=sys.stderr,
        )
        sys.exit(1)

    if result.get("status") == "skipped":
        if result.get("reason") == "fetch_failed":
            print("Error: sources are configured but all remote fetches failed. Check the server log for details.", file=sys.stderr)
            sys.exit(1)
        print("No source files configured - nothing to preview.")
    else:
        print(
            f"Dry-run complete: {result['total_chunks']} chunks, "
            f"{result['examples_generated']} examples generated.\n"
            f"Output: {result['output_path']}"
        )


def _cli_delete(config, version_arg: str) -> None:
    import shutil

    db = Database(config.buffer_db)
    runs = _complete_runs_asc(db, include_no_pass=True)
    run = _resolve_version(version_arg, runs)
    if run is None:
        print(f"Error: No adapter found for '{version_arg}'.", file=sys.stderr)
        sys.exit(1)
    if run.is_active:
        print(
            f"Error: Adapter '{run.version}' is currently active. "
            "Switch to another adapter or base first:\n"
            f"  python -m groundcortex --switch base",
            file=sys.stderr,
        )
        sys.exit(1)
    from groundcortex.adapter_stack import deletion_blockers, deletion_refusal
    blockers = deletion_blockers(db, run)
    if blockers:
        print(f"Error: {deletion_refusal(run, blockers)}", file=sys.stderr)
        sys.exit(1)
    db.mark_deleted(run.id)
    try:
        shutil.rmtree(run.adapter_path, ignore_errors=False)
    except FileNotFoundError:
        pass
    print(f"Deleted adapter {run.version} ({run.adapter_path}).")


def _cli_list(config) -> None:
    db = Database(config.buffer_db)
    # Show all adapters (no model filter) so history across base models is visible
    runs = _complete_runs_asc(db, include_no_pass=True)
    if not runs:
        print("No trained adapters.")
        return
    n = len(runs)
    print(f"{'INDEX':>6}  {'VERSION':<10}  {'STATUS':<10}  {'COMPAT':<6}  {'ACTIVE':<6}  {'MODEL':<35}  CREATED")
    for i, run in enumerate(runs):
        idx = i - n
        active_flag = "yes" if run.is_active else ""
        compat = "yes" if run.model_name == config.model_name else ""
        model = run.model_name[:35]
        print(f"{idx:>6}  {run.version:<10}  {run.status:<10}  {compat:<6}  {active_flag:<6}  {model:<35}  {run.created_at}")


def _port_open(host: str, port: int) -> bool:
    import socket
    connect_host = "127.0.0.1" if host in ("0.0.0.0", "::") else host
    try:
        with socket.create_connection((connect_host, port), timeout=1):
            return True
    except OSError:
        return False


def _cli_status(config) -> None:
    db = Database(config.buffer_db)
    active = db.get_active_run()
    # Count only adapters compatible with the current base model
    runs = _complete_runs_asc(db, model_name=config.model_name)
    pid = _read_pid(_pid_file(config))
    if pid and _process_alive(pid):
        if _port_open(config.inference_host, config.inference_port):
            server_status = f"running (PID {pid})"
        else:
            server_status = f"starting (PID {pid})"
    else:
        server_status = "stopped"
    print(f"Server         : {server_status}")
    print(f"Base model     : {config.model_name}")
    print(f"Active adapter : {active.version if active else 'none (base model)'}")
    print(f"Total adapters : {len(runs)}")
    if runs:
        last = runs[-1]
        print(f"Last trained   : {last.version} at {last.completed_at or last.created_at}")


async def main() -> None:
    # Export all .env vars to os.environ before importing torch/transformers,
    # so env vars like HF_HOME take effect before HuggingFace reads them.
    from dotenv import load_dotenv
    load_dotenv(override=False)

    from groundcortex.auth import add_bearer_auth
    from groundcortex.inference.manager import create_manager
    from groundcortex.inference_server import app as inference_app
    from groundcortex.inference_server import init as init_inference
    from groundcortex.mcp_server import build_mcp_server
    from groundcortex.scheduler import start_scheduler

    config = GroundCortexConfig()
    db = Database(config.buffer_db)
    db.backfill_model_name(config.model_name)

    # Adapter stacking: refuse to start on an unsupported backend, or when the
    # active adapter was trained with a different stack depth, instead of
    # silently serving the base model.
    from groundcortex.adapter_stack import AdapterStackError, check_depth, load_run_adapter
    active_run = db.get_active_run()
    try:
        if config.adapter_stack_depth > 0:
            from groundcortex.adapter_stack import require_supported_backend
            require_supported_backend(config)
        if active_run and active_run.status == "complete":
            check_depth(active_run, config)
    except AdapterStackError as exc:
        logger.error("Cannot start: %s", exc)
        raise SystemExit(f"Error: {exc}")

    # Clean up any runs that were interrupted by a previous crash or forced stop.
    interrupted_paths = db.cleanup_interrupted_runs()
    protected = db.stack_member_paths() if interrupted_paths else set()
    in_use = {_path_key(p) for p in db.live_adapter_paths()} if interrupted_paths else set()
    for adapter_path in interrupted_paths:
        import shutil
        if adapter_path in protected:
            logger.info("Kept adapter dir (stack member of another adapter): %s", adapter_path)
            continue
        if _path_key(adapter_path) in in_use:
            logger.info("Kept adapter dir (used by another adapter): %s", adapter_path)
            continue
        p = Path(adapter_path)
        if p.exists():
            shutil.rmtree(p, ignore_errors=True)
            logger.info("Removed incomplete adapter dir: %s", p)
        logger.info("Marked interrupted training run as failed: %s", adapter_path or "(no path)")

    inference_manager = create_manager(config)

    # ── Load base model ────────────────────────────────────────────────────────
    logger.info("Loading base model…")
    inference_manager.load_base()

    # Auto-load the previously active adapter if one exists
    active_run = db.get_active_run()
    if active_run and active_run.status == "complete":
        try:
            load_run_adapter(inference_manager, active_run, db, config)
            inference_manager.set_active(active_run.version)
            logger.info("Resumed active adapter: %s", active_run.version)
        except AdapterStackError as exc:
            # A broken adapter stack is a configuration problem: fail loudly.
            logger.error("Cannot start: %s", exc)
            raise SystemExit(f"Error: {exc}")
        except Exception as exc:
            logger.warning("Could not load saved adapter %s: %s", active_run.version, exc)

    # ── Request loggers (optional) ─────────────────────────────────────────────
    mcp_request_logger = None
    if config.log_requests:
        from groundcortex.request_logger import make_request_logger
        data_dir = Path(config.buffer_db).parent
        mcp_request_logger = make_request_logger(data_dir / "mcp.log")
        logger.info("Request logging enabled → %s / %s", data_dir / "inference.log", data_dir / "mcp.log")

    # ── MCP server ─────────────────────────────────────────────────────────────
    mcp = build_mcp_server(config, db, inference_manager, request_logger=mcp_request_logger)
    init_inference(inference_manager, config, db)

    # ── Cron scheduler ─────────────────────────────────────────────────────────
    async def _cron_consolidation() -> None:
        from groundcortex.consolidator import run_consolidation
        result = await run_consolidation("cron", db, config, inference_manager)
        logger.info("Cron consolidation result: %s", result)

    start_scheduler(_cron_consolidation, config)

    # ── Start both HTTP servers concurrently ───────────────────────────────────
    mcp_server = uvicorn.Server(
        uvicorn.Config(
            wrap_trusted_hosts(
                add_bearer_auth(mcp.http_app(), config.mcp_api_key),
                config.mcp_allowed_hosts,
            ),
            host=config.mcp_host,
            port=config.mcp_port,
            forwarded_allow_ips=config.mcp_forwarded_allow_ips,
            log_level="warning",
        )
    )
    inference_server = uvicorn.Server(
        uvicorn.Config(
            wrap_trusted_hosts(inference_app, config.inference_allowed_hosts),
            host=config.inference_host,
            port=config.inference_port,
            forwarded_allow_ips=config.inference_forwarded_allow_ips,
            log_level="warning",
        )
    )

    logger.info(
        "MCP server:       http://%s:%d/mcp", config.mcp_host, config.mcp_port
    )
    logger.info(
        "Inference server: http://%s:%d/v1/chat/completions",
        config.inference_host,
        config.inference_port,
    )
    logger.info(
        "Exposed MCP tools: %s", ", ".join(config.mcp_exposed_tools)
    )

    await asyncio.gather(
        mcp_server.serve(),
        inference_server.serve(),
    )


def main_sync() -> None:
    import argparse

    _seed_example_config()

    parser = argparse.ArgumentParser(
        prog="groundcortex",
        description="GroundCortex - start the server or manage adapters from the CLI.",
    )
    group = parser.add_mutually_exclusive_group()
    group.add_argument(
        "--start",
        action="store_true",
        help="Start GroundCortex as a background daemon (restarts if already running).",
    )
    group.add_argument(
        "--stop",
        action="store_true",
        help="Stop the running GroundCortex daemon.",
    )
    group.add_argument(
        "--switch",
        metavar="VERSION",
        help="Switch active adapter. Accepts version name (v2), negative index (-1), or 'base'.",
    )
    group.add_argument(
        "--delete",
        metavar="VERSION",
        help="Soft-delete an adapter. Accepts version name or negative index.",
    )
    group.add_argument(
        "--list",
        action="store_true",
        help="List all trained (non-deleted) adapters.",
    )
    group.add_argument(
        "--status",
        action="store_true",
        help="Show server and adapter status.",
    )
    group.add_argument(
        "--train",
        action="store_true",
        help="Trigger the consolidation pipeline on the running daemon.",
    )
    group.add_argument(
        "--dry-run",
        action="store_true",
        help="Preview training examples without training. Writes $ROOT_DIR/dry-run.md.",
    )
    group.add_argument(
        "--clean",
        action="store_true",
        help="Clean up orphaned adapter dirs and failed/stuck DB records (server must be stopped).",
    )
    # Internal flag used by --start to run the actual blocking server process.
    group.add_argument("--foreground", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument(
        "--force", "-f",
        action="store_true",
        help="With --switch: allow loading a no-pass adapter that failed the quality gate.",
    )
    args = parser.parse_args()

    if args.foreground:
        asyncio.run(main())
        return

    from groundcortex.config import GroundCortexConfig as _Cfg
    cfg = _Cfg()

    if args.stop:
        _cli_stop(cfg)
    elif args.switch:
        _cli_switch(cfg, args.switch, force=args.force)
    elif args.delete:
        _cli_delete(cfg, args.delete)
    elif args.list:
        _cli_list(cfg)
    elif args.status:
        _cli_status(cfg)
    elif args.train:
        _cli_train(cfg)
    elif args.dry_run:
        _cli_dry_run(cfg)
    elif args.clean:
        _cli_clean(cfg)
    else:
        # --start OR no args → start as background daemon
        _cli_start(cfg)


if __name__ == "__main__":
    main_sync()
