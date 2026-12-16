from __future__ import annotations

import json
import os
from pathlib import Path
from typing import TYPE_CHECKING, Annotated, Literal

from pydantic import BaseModel, Field, field_validator, model_validator
from pydantic_settings import BaseSettings, NoDecode, SettingsConfigDict

if TYPE_CHECKING:
    pass

_ALL_MCP_TOOLS = {"trigger_consolidation", "get_status", "switch_adapter", "list_adapters"}


def _parse_float_list(v: object) -> list[float]:
    if isinstance(v, list):
        return [float(x) for x in v]
    if isinstance(v, (int, float)):
        return [float(v)]
    if isinstance(v, str):
        v = v.strip()
        if v.startswith("["):
            return [float(x) for x in json.loads(v)]
        return [float(v)]
    return v  # type: ignore[return-value]


def _parse_int_list(v: object) -> list[int]:
    if isinstance(v, list):
        return [int(x) for x in v]
    if isinstance(v, (int, float)):
        return [int(v)]
    if isinstance(v, str):
        v = v.strip()
        if v.startswith("["):
            return [int(x) for x in json.loads(v)]
        return [int(v)]
    return v  # type: ignore[return-value]


def _split_list(v: object) -> object:
    """Turn an env/.env string into a list: a JSON array, or comma-separated values.

    The string-list fields are marked NoDecode so pydantic-settings hands the raw
    string to this function. Without that it JSON-decodes the value first and
    rejects anything that is not JSON, such as a bare ID or `a,b`.
    """
    if isinstance(v, str):
        s = v.strip()
        if s.startswith("["):
            return json.loads(s)
        return [part.strip() for part in s.split(",") if part.strip()]
    return v


def _get_root_dir() -> Path:
    raw = os.environ.get("GROUNDCORTEX_ROOT_DIR")
    if raw:
        return Path(raw).expanduser()
    return Path.home() / ".groundcortex"


def _env_file_paths() -> tuple[str, str]:
    root = _get_root_dir()
    # cwd .env is last → higher priority → dev/Docker override wins
    return (str(root / ".env"), ".env")


class ControllerConfig(BaseModel):
    """Consolidation controller settings (env prefix ``GROUNDCORTEX_CONTROLLER__``).

    Every field is inert while ``enabled`` is false: the controller module is
    then never imported and consolidation behaves exactly as without it.
    """

    enabled: bool = False

    # Fast-store usage feed: GET <feed_base_url>/<feed_workspace>/signals.json
    feed_base_url: str = ""
    feed_token: str = ""
    feed_workspace: str = "default"
    feed_timeout: float = 10.0       # seconds
    feed_max_age: float = 86400.0    # seconds; an older feed is treated as absent

    # Replica of the fast store's search chunker (must match the feed's fingerprint)
    chunk_tokens: int = 400
    chunk_overlap: int = 80
    chunk_tokenizer: Literal["len4", "tiktoken"] = "len4"

    # Prioritisation: priority = alpha*surprise + beta*importance + gamma*forgetting_risk
    alpha_surprise: float = 1.0
    beta_importance: float = 1.0
    gamma_forgetting: float = 1.0
    budget_k: int = 50               # max experiences selected by priority per run

    # Routing
    maturation_cycles: int = 1       # cycles a fact's exact text must exist before entering weights
    volatility_window: int = 3       # cycles an in-place edit of a fact counts toward volatility
    volatility_min_edits: int = 2    # edits of a fact within the window => volatile (0 = off)
    min_access_count: int = 2        # retrieval_count at or above this => frequent

    # Spaced repetition (SM-2 style), intervals in days
    sr_initial_interval: float = 1.0
    sr_ease: float = 2.5
    sr_max_interval: float = 30.0

    @field_validator("chunk_tokenizer", mode="before")
    @classmethod
    def lower_tokenizer(cls, v: object) -> object:
        return v.strip().lower() if isinstance(v, str) else v


class GroundCortexConfig(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="GROUNDCORTEX_",
        env_file=_env_file_paths(),
        env_file_encoding="utf-8",
        extra="ignore",
        env_ignore_empty=True,
        # Only the nested `controller` group uses "__" (GROUNDCORTEX_CONTROLLER__ENABLED);
        # every other setting stays a flat GROUNDCORTEX_* variable.
        env_nested_delimiter="__",
    )

    # Root directory for all data (adapters, database, logs, pid file)
    root_dir: Path = Field(default_factory=lambda: Path.home() / ".groundcortex")

    # Model
    model_name: str = "Qwen/Qwen3.5-2B"
    output_dir: Path | None = None   # None → root_dir / "adapters"
    buffer_db: Path | None = None    # None → root_dir / "groundcortex.db"

    # Training — each field is a list so that --train always runs a cartesian-product sweep.
    # A single scalar value in .env (e.g. GROUNDCORTEX_LEARNING_RATE=1e-5) is parsed to a
    # single-element list [1e-5]; a JSON array (e.g. [1e-5, 5e-6]) produces a multi-element
    # list and triggers a multi-trial sweep.
    rank: list[int] = Field(default_factory=lambda: [32])
    alpha: list[int] = Field(default_factory=lambda: [64])
    learning_rate: list[float] = Field(default_factory=lambda: [5e-4])
    epochs: list[int] = Field(default_factory=lambda: [25])
    batch_size: list[int] = Field(default_factory=lambda: [2])
    gradient_accumulation: list[int] = Field(default_factory=lambda: [2])
    offload_during_training: bool = True

    # CUDA: int4 QLoRA via torchao (tinygemm kernels).
    # macOS / Apple Silicon: auto-routes to mlx-lm 4-bit QLoRA (install with .[mlx]).
    # MPS without mlx-lm, or CPU: fp16 fallback (torchao AffineQuantizedTensor has no MPS dispatch).
    use_qlora: bool = False

    # Post-training quality gate
    eval_enabled: bool = True
    eval_validation_threshold: float = 0.6   # fraction of held-out probes that must pass
    eval_sanity_threshold: float = 0.6       # normalized 1-5 judge score (÷5) must meet this
    eval_max_probes: int = 20                # cap on validation probes for large training sets
    # Recall-probe judge. "strict": the base-model fallback (tier 3) is consulted only
    # when the response already contains at least half of the expected answer's content
    # words, and it is asked whether the response states the expected answer.
    # "lenient": the pre-strict behaviour (tier 3 always consulted, asked whether the two
    # answers convey similar information); may overstate recall with small base models.
    judge_mode: Literal["strict", "lenient"] = "strict"

    # Number of top model layers to apply LoRA to. 0 = all layers.
    # Limits trainable parameter count, which has two effects:
    #   1. OOM prevention: on large MoE models, O(experts × rank) params per layer
    #      push Adam's optimizer state past available device memory.
    #   2. Overfitting prevention: with tiny datasets, fewer trainable parameters
    #      prevents the model from fully memorizing training examples, which preserves
    #      general capabilities (catastrophic forgetting is a function of param count
    #      relative to dataset size, not just training duration).
    # Both backends (mlx-lm and PEFT/TRL) respect this field.
    num_lora_layers: list[int] = Field(default_factory=lambda: [0])

    # Adapter stacking. 0 = every adapter is trained and served over the base
    # model only. d >= 1 = a new adapter is trained (and served) with up to the
    # last d previous adapters loaded underneath it, frozen. Each adapter
    # records the depth and stack it was trained with and can only be loaded
    # while this setting equals that depth. Supported on the MLX backend only.
    adapter_stack_depth: int = Field(default=0, ge=0)

    # Stack anchoring. 0 = off (default). A weight w > 0, with
    # adapter_stack_depth >= 1 on the MLX backend, adds w * KL(frozen stack ||
    # model) on the answers of experiences held by the frozen adapters but not
    # in the current training scope, so the new adapter is discouraged from
    # overriding them. Ignored at depth 0 and when there is no frozen stack.
    stack_anchor_weight: float = Field(default=0.0, ge=0)

    # Standalone rehearsal. False = off (default). True, with
    # adapter_stack_depth >= 1 on the MLX backend: the training examples of
    # in-scope experiences that a frozen adapter already holds are trained with
    # the frozen stack switched off, so the new adapter must answer them by
    # itself. Ignored at depth 0 and when there is no frozen stack.
    stack_rehearse_standalone: bool = False

    # Ingestion - local
    source_paths: Annotated[list[Path], NoDecode] = []

    # Ingestion - sectioning
    section_depth: int = 3                # heading levels to split on: 1=#, 2=##, 3=###
    paragraph_split_enabled: bool = True
    paragraph_splitter: str = "\n\n"      # separator used to split paragraphs
    paragraph_min_chars: int = 25         # 0 = no minimum
    word_split_enabled: bool = True
    word_split_size: int = 50             # words per chunk
    word_split_overlap: int = 5           # overlapping words between adjacent chunks

    # Ingestion - remote
    remote_source_urls: Annotated[list[str], NoDecode] = []
    remote_source_api_key: str = ""

    # Ingestion - Open WebUI knowledge bases
    openwebui_url: str = ""               # e.g. http://open-webui:8080 (no /api suffix)
    openwebui_api_key: str = ""           # API key of an account that can read the knowledge bases
    openwebui_knowledge_ids: Annotated[list[str], NoDecode] = []

    # Cron
    cron_enabled: bool = True
    cron_schedule: str = "0 2 * * *"

    # MCP server
    mcp_host: str = "127.0.0.1"
    mcp_port: int = 4343
    mcp_api_key: str = ""
    mcp_exposed_tools: Annotated[list[str], NoDecode] = []  # empty = all tools

    # Trusted upstream proxy IPs for X-Forwarded-* headers (uvicorn).
    # Default "127.0.0.1" means only a local proxy is trusted.
    # Set to "*" only when a reverse proxy controls all ingress.
    mcp_forwarded_allow_ips: str = "127.0.0.1"

    # DNS rebinding protection: comma-separated Host header values to accept in
    # addition to localhost and 127.0.0.1 (always allowed). Leave empty for
    # local-only access. Set to your LAN IP or hostname when binding to 0.0.0.0.
    mcp_allowed_hosts: str = ""

    # Inference server
    inference_host: str = "127.0.0.1"
    inference_port: int = 4344
    inference_api_key: str = ""
    inference_forwarded_allow_ips: str = "127.0.0.1"
    inference_allowed_hosts: str = ""

    # Request logging
    log_requests: bool = False

    # Consolidation controller (GROUNDCORTEX_CONTROLLER__*); off by default
    controller: ControllerConfig = Field(default_factory=ControllerConfig)

    # ------------------------------------------------------------------
    # Validators
    # ------------------------------------------------------------------

    @field_validator("learning_rate", mode="before")
    @classmethod
    def parse_learning_rate(cls, v: object) -> list[float]:
        return _parse_float_list(v)

    @field_validator("rank", "alpha", "epochs", "batch_size",
                     "gradient_accumulation", "num_lora_layers", mode="before")
    @classmethod
    def parse_int_list_fields(cls, v: object) -> list[int]:
        return _parse_int_list(v)

    @field_validator("judge_mode", mode="before")
    @classmethod
    def normalize_judge_mode(cls, v: object) -> object:
        if isinstance(v, str):
            return v.strip().lower()
        return v

    @field_validator("paragraph_splitter", mode="before")
    @classmethod
    def unescape_splitter(cls, v: object) -> str:
        if isinstance(v, str):
            return v.replace("\\n", "\n").replace("\\t", "\t").replace("\\r", "\r")
        return v  # type: ignore[return-value]

    @field_validator("source_paths", mode="before")
    @classmethod
    def parse_paths(cls, v: object) -> list[Path]:
        if isinstance(v, str):
            return [Path(p).expanduser() for p in _split_list(v)]  # type: ignore[union-attr]
        return v  # type: ignore[return-value]

    @field_validator(
        "remote_source_urls", "openwebui_knowledge_ids", "mcp_exposed_tools", mode="before"
    )
    @classmethod
    def parse_str_list(cls, v: object) -> list[str]:
        return _split_list(v)  # type: ignore[return-value]

    @model_validator(mode="after")
    def resolve_data_paths(self) -> "GroundCortexConfig":
        self.root_dir = self.root_dir.expanduser()
        if self.output_dir is None:
            self.output_dir = self.root_dir / "adapters"
        if self.buffer_db is None:
            self.buffer_db = self.root_dir / "groundcortex.db"
        return self

    @model_validator(mode="after")
    def check_openwebui_source(self) -> "GroundCortexConfig":
        if self.openwebui_knowledge_ids and not (self.openwebui_url and self.openwebui_api_key):
            raise ValueError(
                "GROUNDCORTEX_OPENWEBUI_KNOWLEDGE_IDS is set, so GROUNDCORTEX_OPENWEBUI_URL "
                "and GROUNDCORTEX_OPENWEBUI_API_KEY are required too."
            )
        return self

    @model_validator(mode="after")
    def resolve_exposed_tools(self) -> "GroundCortexConfig":
        if not self.mcp_exposed_tools:
            self.mcp_exposed_tools = sorted(_ALL_MCP_TOOLS)
        else:
            unknown = set(self.mcp_exposed_tools) - _ALL_MCP_TOOLS
            if unknown:
                raise ValueError(f"Unknown MCP tools: {unknown}. Valid: {_ALL_MCP_TOOLS}")
        return self

    @model_validator(mode="after")
    def ensure_output_dir(self) -> "GroundCortexConfig":
        self.output_dir.mkdir(parents=True, exist_ok=True)
        return self

    def for_trial(self, combo: dict) -> "GroundCortexConfig":
        """Return a copy of this config with each sweepable field set to a single-element list.

        Used by the sweep engine to create a per-trial config before calling the trainer.
        Model validators are NOT re-run so no side effects (no extra mkdir calls etc.).
        """
        update = {k: [v] for k, v in combo.items()}
        return self.model_copy(update=update)
