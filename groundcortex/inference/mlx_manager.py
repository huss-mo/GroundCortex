"""MLX-based inference manager for Apple Silicon (macOS).

Auto-selected by create_manager() when use_qlora=True on macOS.
See groundcortex/MLX_NOTE.md for removal instructions.
"""
from __future__ import annotations

import logging

from groundcortex.config import GroundCortexConfig
from groundcortex.model_registry import get_apply_chat_template_kwargs, normalize_messages_for_template

logger = logging.getLogger(__name__)


def _iter_lora_layers(model):
    """Yield all LoRALinear modules in the model."""
    from mlx_lm.tuner.lora import LoRALinear
    for _, module in model.named_modules():
        if isinstance(module, LoRALinear):
            yield module


class MLXInferenceManager:
    """Inference manager backed by mlx-lm for Apple Silicon.

    Public interface matches InferenceManager so the two are interchangeable
    via create_manager(). Loads a 4-bit quantized base model, then hot-swaps
    LoRA adapters by calling load_adapters() with the new path - no model
    reload required between switches.
    """

    def __init__(self, config: GroundCortexConfig) -> None:
        self._config = config
        self._model = None
        self._tokenizer = None
        self._adapter_paths: dict[str, str] = {}
        self._lora_applied: bool = False
        self._active_version: str | None = None
        self._is_training: bool = False
        # Adapter stacking (GROUNDCORTEX_ADAPTER_STACK_DEPTH > 0). Stays empty /
        # False when no adapter with a frozen stack is ever loaded, in which case
        # every method below follows its original, unstacked path.
        self._stacking_used: bool = False
        self._adapter_stacks: dict[str, list[str]] = {}
        self._delta_cache: dict[str, tuple] = {}

    def load_base(self) -> None:
        """Load and quantize the base model. Call once at startup."""
        import mlx.core as mx
        import mlx_lm
        from mlx_lm.utils import quantize_model

        # Release any residual Metal buffers from a previous training run before
        # loading the inference model, otherwise both copies briefly coexist in
        # memory and can push past the 48 GB unified memory limit.
        mx.clear_cache()

        self._is_training = False
        cfg = self._config
        logger.info("Loading base model (MLX 4-bit): %s", cfg.model_name)
        import mlx.nn as nn
        model, tokenizer = mlx_lm.load(cfg.model_name)
        already_quantized = any(
            isinstance(m, nn.QuantizedLinear) for _, m in model.named_modules()
        )
        if not already_quantized:
            model, _ = quantize_model(model, config={}, group_size=64, bits=4)
        self._model = model
        self._tokenizer = tokenizer
        self._lora_applied = False
        if self._stacking_used:
            self._reset_stacking()
        logger.info("Base model loaded (MLX).")

    def _swap_weights(self, adapter_path: str) -> None:
        """Load adapter weights into an already-LoRA model (no structural change)."""
        from pathlib import Path
        weights_file = str(Path(adapter_path) / "adapters.safetensors")
        self._model.load_weights(weights_file, strict=False)

    def load_adapter(
        self, adapter_path: str, version_id: str, stack_paths: list[str] | None = None,
    ) -> None:
        """Load a LoRA adapter and register it under version_id.

        stack_paths: adapter directories (oldest first) of the frozen adapters
        this adapter was trained on top of. They are applied underneath it,
        unfused, whenever it is active.
        """
        if self._model is None:
            raise RuntimeError("Call load_base() before load_adapter().")

        if stack_paths or self._stacking_used:
            self._load_adapter_stacked(adapter_path, version_id, list(stack_paths or []))
            return

        logger.info("Loading MLX adapter %s from %s", version_id, adapter_path)
        if self._lora_applied:
            # LoRA structure already in place; just hot-swap the weights and
            # set this adapter's scale (zeroed by unload_adapter(), or another
            # adapter's value).
            self._swap_weights(adapter_path)
            self._restore_scale(adapter_path)
        else:
            from mlx_lm.tuner.utils import load_adapters
            load_adapters(self._model, adapter_path)
            self._lora_applied = True
            # load_adapters() creates the LoRA layers in training mode, which
            # leaves their dropout active; serve in eval mode.
            self._model.eval()
        self._adapter_paths[version_id] = adapter_path
        self._active_version = version_id
        logger.info("MLX adapter %s loaded.", version_id)

    def set_active(self, version_id: str) -> None:
        """Hot-swap to a previously loaded adapter."""
        if version_id not in self._adapter_paths:
            raise ValueError(f"Adapter '{version_id}' not loaded. Load it first.")
        if self._stacking_used:
            self._activate_stacked(version_id)
            return
        # LoRA structure is already in place; only the weights need to change.
        # The LoRA scale is a plain attribute, not a weight, so load_weights()
        # leaves it as it was (0.0 after unload_adapter()); set it explicitly.
        adapter_path = self._adapter_paths[version_id]
        self._swap_weights(adapter_path)
        self._restore_scale(adapter_path)
        self._active_version = version_id
        logger.info("MLX active adapter set to %s", version_id)

    def unload_adapter(self) -> None:
        """Zero LoRA scales so generation uses base weights only."""
        if self._lora_applied:
            for m in _iter_lora_layers(self._model):
                m.scale = 0.0
        if self._stacking_used and self._model is not None:
            from groundcortex.inference.mlx_stack import set_stack_enabled
            set_stack_enabled(self._model, False)
        self._active_version = None
        logger.info("MLX LoRA adapters disabled; running on base model.")

    # ------------------------------------------------------------------
    # Adapter stacking (only reached once an adapter with a stack is loaded)
    # ------------------------------------------------------------------

    def _reset_stacking(self) -> None:
        self._stacking_used = False
        self._adapter_stacks = {}
        self._delta_cache = {}

    @staticmethod
    def _adapter_scale(adapter_path: str) -> float:
        """LoRA scale from the adapter's adapter_config.json.

        mlx-lm applies lora_parameters.scale; configs that only carry alpha and
        rank get alpha / rank (how GroundCortex derives the scale it writes).
        """
        import json
        from pathlib import Path
        cfg = json.loads((Path(adapter_path) / "adapter_config.json").read_text(encoding="utf-8"))
        params = cfg["lora_parameters"]
        if "scale" in params:
            return float(params["scale"])
        return float(params["alpha"]) / float(params["rank"])

    def _restore_scale(self, adapter_path: str) -> None:
        """Set every LoRA layer's scale to the value in adapter_path's config.

        Leaves the scales unchanged (with a warning) if the config cannot be
        read; mlx-lm cannot load such an adapter in the first place.
        """
        try:
            scale = self._adapter_scale(adapter_path)
        except (OSError, ValueError, KeyError, TypeError, ZeroDivisionError) as exc:
            logger.warning("Could not read the LoRA scale of %s (%s); scale left unchanged.",
                           adapter_path, exc)
            return
        for m in _iter_lora_layers(self._model):
            m.scale = scale

    def _member_deltas(self, path: str) -> tuple:
        if path not in self._delta_cache:
            from groundcortex.inference.mlx_stack import load_lora_deltas
            self._delta_cache[path] = load_lora_deltas(path)
        return self._delta_cache[path]

    def _apply_stack(self, stack_paths: list[str]) -> None:
        """Replace whatever frozen stack is attached with stack_paths (may be empty)."""
        from groundcortex.inference.mlx_stack import attach_stack, detach_stack
        detach_stack(self._model)
        if stack_paths:
            attach_stack(self._model, [self._member_deltas(p) for p in stack_paths])

    def _load_adapter_stacked(self, adapter_path: str, version_id: str,
                              stack_paths: list[str]) -> None:
        # Read the member files first so a broken stack fails before the model
        # is touched.
        for p in stack_paths:
            self._member_deltas(p)
        logger.info("Loading MLX adapter %s from %s on a stack of %d frozen adapter(s)",
                    version_id, adapter_path, len(stack_paths))
        if not self._lora_applied:
            from mlx_lm.tuner.utils import load_adapters
            self._apply_stack([])
            load_adapters(self._model, adapter_path)
            self._lora_applied = True
        self._stacking_used = True
        self._adapter_paths[version_id] = adapter_path
        self._adapter_stacks[version_id] = list(stack_paths)
        self._activate_stacked(version_id)
        logger.info("MLX adapter %s loaded.", version_id)

    def _activate_stacked(self, version_id: str) -> None:
        """Serve version_id with exactly its frozen stack underneath it."""
        from groundcortex.inference.mlx_stack import set_stack_enabled
        adapter_path = self._adapter_paths[version_id]
        self._swap_weights(adapter_path)
        self._apply_stack(self._adapter_stacks.get(version_id, []))
        # LoRA and FrozenLoRAStack modules are created in training mode
        # (load_adapters() above, attach_stack() here); serve in eval mode.
        self._model.eval()
        scale = self._adapter_scale(adapter_path)
        for m in _iter_lora_layers(self._model):
            m.scale = scale
        set_stack_enabled(self._model, True)
        self._active_version = version_id
        logger.info("MLX active adapter set to %s (stack of %d)",
                    version_id, len(self._adapter_stacks.get(version_id, [])))

    def _build_prompt(self, messages, tools, enable_thinking: bool = False):
        template_kwargs = get_apply_chat_template_kwargs(self._config.model_name)
        if tools:
            template_kwargs["tools"] = tools
        if "enable_thinking" in template_kwargs:
            template_kwargs["enable_thinking"] = enable_thinking
        return self._tokenizer.apply_chat_template(
            normalize_messages_for_template(messages),
            tokenize=False, add_generation_prompt=True,
            **template_kwargs,
        )

    def _sampler_kwargs(self, max_new_tokens, temperature, top_p=None, top_k=None,
                        min_p=None, repetition_penalty=None):
        from mlx_lm.sample_utils import make_sampler
        # mlx_lm requires an int; None means "no client cap" → use a large finite value
        kwargs = {"max_tokens": max_new_tokens if max_new_tokens is not None else 32768}

        sampler_kwargs = {}
        if temperature is not None and temperature > 0:
            sampler_kwargs["temp"] = temperature
        if top_p is not None:
            sampler_kwargs["top_p"] = top_p
        if top_k is not None:
            sampler_kwargs["top_k"] = top_k
        if min_p is not None:
            sampler_kwargs["min_p"] = min_p
        if sampler_kwargs:
            kwargs["sampler"] = make_sampler(**sampler_kwargs)

        if repetition_penalty is not None:
            try:
                from mlx_lm.sample_utils import make_repetition_penalty
                kwargs["logits_processors"] = [make_repetition_penalty(repetition_penalty)]
            except ImportError:
                logger.warning(
                    "mlx_lm.sample_utils.make_repetition_penalty not available; "
                    "repetition_penalty ignored"
                )

        return kwargs

    def generate(
        self,
        messages: list[dict],
        max_new_tokens: int = 512,
        temperature: float | None = None,
        tools: list[dict] | None = None,
        enable_thinking: bool = False,
        top_p: float | None = None,
        top_k: int | None = None,
        min_p: float | None = None,
        repetition_penalty: float | None = None,
        frequency_penalty: float | None = None,  # not supported by mlx_lm; silently ignored
    ) -> str:
        """Generate a complete response for the given chat messages."""
        import mlx_lm

        if self._model is None:
            raise RuntimeError("Call load_base() before generate().")

        prompt = self._build_prompt(messages, tools, enable_thinking)
        result = mlx_lm.generate(
            self._model, self._tokenizer, prompt=prompt,
            **self._sampler_kwargs(max_new_tokens, temperature, top_p, top_k, min_p,
                                   repetition_penalty),
        )
        # mlx_lm strips <think> (a special token) but keeps </think>.
        # Restore the opening tag so clients receive a well-formed block.
        if enable_thinking and not result.startswith("<think>"):
            result = "<think>\n" + result
        return result

    def generate_stream(
        self,
        messages: list[dict],
        max_new_tokens: int = 512,
        temperature: float | None = None,
        tools: list[dict] | None = None,
        enable_thinking: bool = False,
        top_p: float | None = None,
        top_k: int | None = None,
        min_p: float | None = None,
        repetition_penalty: float | None = None,
        frequency_penalty: float | None = None,  # not supported by mlx_lm; silently ignored
    ):
        """Yield generated text one chunk at a time using mlx_lm.stream_generate."""
        import mlx_lm

        if self._model is None:
            raise RuntimeError("Call load_base() before generate_stream().")

        prompt = self._build_prompt(messages, tools, enable_thinking)
        first = True
        for response in mlx_lm.stream_generate(
            self._model, self._tokenizer, prompt=prompt,
            **self._sampler_kwargs(max_new_tokens, temperature, top_p, top_k, min_p,
                                   repetition_penalty),
        ):
            if first and enable_thinking and not response.text.startswith("<think>"):
                yield "<think>\n"
            first = False
            yield response.text

    def generate_base(
        self,
        messages: list[dict],
        max_new_tokens: int = 512,
    ) -> str:
        """Generate using the base model only, bypassing the active LoRA adapter.

        Temporarily zeros all LoRALinear scale values rather than loading a
        second copy of the model, so memory usage stays the same.
        """
        if self._model is None:
            raise RuntimeError("Call load_base() before generate_base().")

        if not self._lora_applied:
            return self.generate(messages, max_new_tokens)

        saved = [(m, m.scale) for m in _iter_lora_layers(self._model)]
        for m, _ in saved:
            m.scale = 0.0
        saved_stack = []
        if self._stacking_used:
            # Also bypass every frozen stacked adapter: base means base.
            from groundcortex.inference.mlx_stack import iter_stack_layers
            saved_stack = [(w, w.enabled) for w in iter_stack_layers(self._model)]
            for w, _ in saved_stack:
                w.enabled = False
        try:
            return self.generate(messages, max_new_tokens)
        finally:
            for m, scale in saved:
                m.scale = scale
            for w, enabled in saved_stack:
                w.enabled = enabled

    def answer_nll(self, question: str, answer: str) -> float:
        """Mean per-token negative log-likelihood (nats) of answer given question.

        Scores the served model (current LoRA weights including any frozen
        stacked adapters, or base when no adapter is active / scales are
        zeroed) with one forward pass. The question is wrapped
        in the chat template exactly as for generation (thinking off); only the
        answer tokens are scored. Dropout is disabled for the pass and the
        module's previous training flag is restored. Nothing is trained.
        """
        import mlx.core as mx
        import mlx.nn as nn

        if self._model is None:
            raise RuntimeError("Call load_base() before answer_nll().")
        prompt = self._build_prompt([{"role": "user", "content": question}], None, False)
        prompt_ids = list(self._tokenizer.encode(prompt, add_special_tokens=False))
        answer_ids = list(self._tokenizer.encode(answer, add_special_tokens=False))
        if not answer_ids:
            raise ValueError("Empty answer: nothing to score.")
        model = self._model
        was_training = bool(getattr(model, "training", False))
        model.eval()
        try:
            logits = model(mx.array([prompt_ids + answer_ids]))
            # logits at position t predict token t+1: score the answer span only
            span = logits[:, len(prompt_ids) - 1 : -1, :].astype(mx.float32)
            loss = nn.losses.cross_entropy(span, mx.array([answer_ids]), reduction="mean")
            mx.eval(loss)
            return float(loss.item())
        finally:
            if was_training:
                model.train()

    def offload(self) -> None:
        """Release model weights from memory before a training run."""
        import mlx.core as mx

        self._is_training = True
        self._model = None
        self._tokenizer = None
        self._adapter_paths = {}
        self._active_version = None
        self._lora_applied = False
        if self._stacking_used:
            self._reset_stacking()
        mx.clear_cache()
        logger.info("MLX inference model offloaded from memory.")

    def get_active_version(self) -> str | None:
        return self._active_version

    def list_loaded_adapters(self) -> list[str]:
        return list(self._adapter_paths.keys())

    @property
    def is_ready(self) -> bool:
        return self._model is not None

    @property
    def is_training(self) -> bool:
        return self._is_training
