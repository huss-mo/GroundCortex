from __future__ import annotations

import asyncio
import json
import time
import uuid
from typing import AsyncIterator

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, ConfigDict, model_validator

from groundcortex import run_state
from groundcortex.auth import unauthorized_response
from groundcortex.buffer.db import Database
from groundcortex.config import GroundCortexConfig
from groundcortex.inference.manager import InferenceManager

app = FastAPI(title="GroundCortex Inference", version="1.0.0")

# Set at startup by __main__.py
_inference_manager: InferenceManager | None = None
_config: GroundCortexConfig | None = None
_db: Database | None = None
_request_logger = None  # logging.Logger | None


def init(manager: InferenceManager, config: GroundCortexConfig, db: Database) -> None:
    global _inference_manager, _config, _db, _request_logger
    _inference_manager = manager
    _config = config
    _db = db
    if config.log_requests:
        from pathlib import Path
        from groundcortex.request_logger import make_request_logger
        _request_logger = make_request_logger(Path(config.buffer_db).parent / "inference.log")


# ──────────────────────────────────────────────────────────────────────────────
# Auth middleware
# ──────────────────────────────────────────────────────────────────────────────

@app.middleware("http")
async def bearer_auth(request: Request, call_next):
    denied = unauthorized_response(request, _config.inference_api_key) if _config else None
    if denied is not None:
        return denied
    return await call_next(request)


# ──────────────────────────────────────────────────────────────────────────────
# Request / Response schemas (OpenAI-compatible)
# ──────────────────────────────────────────────────────────────────────────────

class ChatMessage(BaseModel):
    role: str
    content: str | None = None
    tool_calls: list[dict] | None = None
    tool_call_id: str | None = None


class ChatCompletionRequest(BaseModel):
    model_config = ConfigDict(extra="allow")  # preserve unknown fields for logging/debugging

    model: str = "active"
    messages: list[ChatMessage]
    max_tokens: int | None = None  # None = no cap (backend default)
    temperature: float | None = None
    stream: bool = False
    tools: list[dict] | None = None
    tool_choice: str | None = None
    reasoning_effort: str | None = None  # "none" | "low" | "medium" | "high"
    enable_thinking: bool = False        # direct override; also set by reasoning_effort
    top_p: float | None = None
    top_k: int | None = None
    min_p: float | None = None
    repetition_penalty: float | None = None
    frequency_penalty: float | None = None  # MLX: silently ignored

    @model_validator(mode="after")
    def _resolve_thinking(self) -> "ChatCompletionRequest":
        if not self.enable_thinking and self.reasoning_effort not in (None, "none"):
            self.enable_thinking = True
        return self


# ──────────────────────────────────────────────────────────────────────────────
# Endpoints
# ──────────────────────────────────────────────────────────────────────────────

def _model_busy() -> bool:
    """True while the model cannot serve chat: it is offloaded for training, or
    the pipeline is using it to generate training examples or evaluate a trial."""
    return _inference_manager.is_training or run_state.model_in_use()


@app.get("/v1/models")
async def list_models():
    if _inference_manager is None:
        raise HTTPException(503, "Inference manager not initialized.")
    if _model_busy():
        raise HTTPException(503, "Model temporarily unavailable: training in progress.")
    adapters = _inference_manager.list_loaded_adapters()
    active = _inference_manager.get_active_version()
    model_list = []
    # Always include "active" pseudo-model
    model_list.append({"id": "active", "active_version": active})
    for v in adapters:
        model_list.append({"id": v, "is_active": v == active})
    return {"object": "list", "data": model_list}


@app.post("/v1/chat/completions")
async def chat_completions(request: ChatCompletionRequest):
    if _inference_manager is None:
        raise HTTPException(503, "Inference manager not initialized.")
    if _model_busy():
        raise HTTPException(503, "Model temporarily unavailable: training in progress.")
    if not _inference_manager.is_ready:
        raise HTTPException(503, "Base model not loaded.")

    # Switch to requested adapter version if not "active"
    if request.model != "active":
        loaded = _inference_manager.list_loaded_adapters()
        if request.model not in loaded:
            raise HTTPException(404, f"Adapter '{request.model}' not loaded.")
        _inference_manager.set_active(request.model)

    messages = [m.model_dump(exclude_none=True) for m in request.messages]
    completion_id = f"chatcmpl-{uuid.uuid4().hex[:8]}"
    created = int(time.time())
    active = _inference_manager.get_active_version() or "base"

    if _request_logger:
        from groundcortex.request_logger import log_event
        req_data = request.model_dump(exclude_none=False)
        req_data["id"] = completion_id
        req_data["active_model"] = active
        log_event(_request_logger, "REQUEST", req_data)

    from groundcortex.model_registry import parse_tool_calls

    def _make_chunk(delta: dict, finish_reason: str | None) -> str:
        return "data: " + json.dumps({
            "id": completion_id, "object": "chat.completion.chunk",
            "created": created, "model": active,
            "choices": [{"index": 0, "delta": delta, "finish_reason": finish_reason}],
        }) + "\n\n"

    if request.stream:
        sync_gen = _inference_manager.generate_stream(
            messages=messages, max_new_tokens=request.max_tokens,
            temperature=request.temperature, tools=request.tools,
            enable_thinking=request.enable_thinking,
            top_p=request.top_p, top_k=request.top_k, min_p=request.min_p,
            repetition_penalty=request.repetition_penalty,
            frequency_penalty=request.frequency_penalty,
        )
        loop = asyncio.get_running_loop()

        def _next_chunk(gen):
            try:
                return next(gen)
            except StopIteration:
                return None

        async def _stream_tokens() -> AsyncIterator[str]:
            accumulated: list[str] = []
            text_so_far = ""
            n_sent = 0       # how many accumulated entries have been yielded as content
            suppressing = False

            yield _make_chunk({"role": "assistant", "content": ""}, None)
            while True:
                text = await loop.run_in_executor(None, _next_chunk, sync_gen)
                if text is None:
                    break
                if not text:
                    continue
                accumulated.append(text)
                text_so_far += text

                if not suppressing:
                    # Suppress once a tool-call marker appears in the stream so
                    # raw <tool_call> / <function=…> markup never reaches the client.
                    if request.tools and (
                        "<tool_call>" in text_so_far or "<function=" in text_so_far
                    ):
                        suppressing = True
                    else:
                        n_sent += 1
                        yield _make_chunk({"content": text}, None)

            if request.tools:
                tool_calls = parse_tool_calls(text_so_far, _config.model_name)
                if tool_calls:
                    if _request_logger:
                        from groundcortex.request_logger import log_event
                        log_event(_request_logger, "RESPONSE", {
                            "id": completion_id, "finish_reason": "tool_calls", "tool_calls": tool_calls,
                        })
                    yield _make_chunk({"tool_calls": tool_calls}, "tool_calls")
                    yield "data: [DONE]\n\n"
                    return
                # False alarm (model mentioned the tag without an actual call):
                # flush any suppressed tokens so nothing is lost.
                for chunk in accumulated[n_sent:]:
                    yield _make_chunk({"content": chunk}, None)

            if _request_logger:
                from groundcortex.request_logger import log_event
                final_text = "".join(accumulated)
                log_event(_request_logger, "RESPONSE", {
                    "id": completion_id, "finish_reason": "stop", "content": final_text,
                })
            yield _make_chunk({}, "stop")
            yield "data: [DONE]\n\n"

        return StreamingResponse(_stream_tokens(), media_type="text/event-stream")

    # ── Non-streaming ────────────────────────────────────────────────────────
    # Run generate() in a thread so the event loop stays free for other
    # requests (e.g. /v1/control/train) while inference is in progress.
    loop = asyncio.get_running_loop()
    response_text = await loop.run_in_executor(
        None,
        lambda: _inference_manager.generate(
            messages=messages, max_new_tokens=request.max_tokens,
            temperature=request.temperature, tools=request.tools,
            enable_thinking=request.enable_thinking,
            top_p=request.top_p, top_k=request.top_k, min_p=request.min_p,
            repetition_penalty=request.repetition_penalty,
            frequency_penalty=request.frequency_penalty,
        ),
    )
    tool_calls = parse_tool_calls(response_text, _config.model_name) if request.tools else None

    if tool_calls:
        message_dict = {"role": "assistant", "content": None, "tool_calls": tool_calls}
        finish_reason = "tool_calls"
    else:
        message_dict = {"role": "assistant", "content": response_text}
        finish_reason = "stop"

    if _request_logger:
        from groundcortex.request_logger import log_event
        log_event(_request_logger, "RESPONSE", {"id": completion_id, "finish_reason": finish_reason, **message_dict})

    return {
        "id": completion_id, "object": "chat.completion",
        "created": created, "model": active,
        "choices": [{"index": 0, "message": message_dict, "finish_reason": finish_reason}],
        "usage": {"prompt_tokens": -1, "completion_tokens": -1, "total_tokens": -1},
    }


# ──────────────────────────────────────────────────────────────────────────────
# Adapter control (used by the CLI --switch command)
# ──────────────────────────────────────────────────────────────────────────────

class SwitchRequest(BaseModel):
    version: str
    force: bool = False


def _complete_runs_asc(include_no_pass: bool = False):
    """Switchable runs for the current base model, sorted oldest-first."""
    return _db.list_switchable_runs(
        include_no_pass=include_no_pass,
        model_name=_config.model_name if _config else None,
    )


@app.post("/v1/control/switch")
async def switch_adapter(req: SwitchRequest):
    if _inference_manager is None or _db is None:
        raise HTTPException(503, "Server not initialized.")
    if _inference_manager.is_training or run_state.is_running():
        raise HTTPException(503, "Cannot switch adapter: training in progress.")

    version = req.version
    force = req.force

    if version.lower() == "base":
        previous = _inference_manager.get_active_version()
        _inference_manager.unload_adapter()
        _db.unset_active_run()
        return {"status": "ok", "active_version": None, "previous_version": previous}

    # Resolve negative index or version name
    run = None
    try:
        idx = int(version)
        if idx < 0:
            switchable = _complete_runs_asc(include_no_pass=force)
            if abs(idx) > len(switchable):
                raise HTTPException(
                    404,
                    f"Index {idx} out of range: only {len(switchable)} version(s) exist.",
                )
            run = switchable[idx]
            version = run.version
    except ValueError:
        pass

    if run is None:
        run = _db.get_run_by_version(version)
    if run is None:
        raise HTTPException(404, f"No training run found for version '{version}'.")

    if run.model_name != _config.model_name:
        raise HTTPException(
            409,
            f"Adapter '{version}' was trained on '{run.model_name}', "
            f"current model is '{_config.model_name}'. "
            "Adapters cannot be loaded across different base models.",
        )
    if run.status == "no-pass" and not force:
        metrics = run.metrics or {}
        recall = metrics.get("recall_pct", 0.0)
        sanity = metrics.get("sanity_pct", 0.0)
        raise HTTPException(
            409,
            f"Adapter '{version}' did not pass the quality gate "
            f"(recall: {recall:.0%}, sanity: {sanity:.0%}). "
            "Pass force=true to load it anyway.",
        )
    if run.status not in ("complete", "no-pass"):
        raise HTTPException(409, f"Version '{version}' cannot be loaded (status: {run.status}).")

    from groundcortex.adapter_stack import AdapterStackError, check_depth, load_run_adapter
    try:
        check_depth(run, _config)
    except AdapterStackError as exc:
        raise HTTPException(409, str(exc))

    current = _inference_manager.get_active_version()
    if version == current:
        return {"status": "ok", "active_version": version, "previous_version": version, "noop": True}

    loaded = _inference_manager.list_loaded_adapters()
    if version not in loaded:
        try:
            load_run_adapter(_inference_manager, run, _db, _config, version)
        except AdapterStackError as exc:
            raise HTTPException(409, str(exc))

    _inference_manager.set_active(version)
    _db.set_active_run(run.id)

    return {"status": "ok", "active_version": version, "previous_version": current}


# ──────────────────────────────────────────────────────────────────────────────
# Training control (used by the CLI --train command)
# ──────────────────────────────────────────────────────────────────────────────

_background_tasks: set[asyncio.Task] = set()


@app.post("/v1/control/train")
async def trigger_training():
    if _inference_manager is None or _db is None or _config is None:
        raise HTTPException(503, "Server not initialized.")
    if _inference_manager.is_training or run_state.is_running():
        raise HTTPException(409, "Training already in progress.")

    async def _run():
        from groundcortex.consolidator import run_consolidation
        try:
            await run_consolidation("cli", _db, _config, _inference_manager)
        except Exception:
            import logging
            logging.getLogger(__name__).exception("Background training task failed")

    # The event loop only keeps a weak reference to tasks, so hold one here
    # until the run finishes or it could be garbage-collected mid-training.
    task = asyncio.create_task(_run())
    _background_tasks.add(task)
    task.add_done_callback(_background_tasks.discard)
    return {"status": "started"}


@app.post("/v1/control/dry-run")
async def trigger_dry_run():
    if _config is None or _inference_manager is None:
        raise HTTPException(503, "Server not initialized.")
    if _inference_manager.is_training or run_state.is_running():
        raise HTTPException(409, "Training in progress, try again later.")
    from groundcortex.consolidator import run_dry_run
    return await run_dry_run(_config, _inference_manager)
