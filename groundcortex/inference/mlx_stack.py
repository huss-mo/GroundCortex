"""Frozen LoRA stacks for the MLX backend (GROUNDCORTEX_ADAPTER_STACK_DEPTH > 0).

mlx-lm holds one LoRA structure per linear layer (LoRALinear: base + one
low-rank update). To train or serve an adapter on top of earlier adapters, each
affected base linear layer is wrapped in a FrozenLoRAStack that adds the sum of
the earlier adapters' low-rank updates, kept frozen and unfused:

    y = base(x) + sum_i  s_i * (x @ A_i) @ B_i        (frozen stack)
              + s * (dropout(x) @ A) @ B             (the one trainable LoRA)

The quantized base weights are never modified. The trainable LoRA wraps the
FrozenLoRAStack exactly as it would wrap the plain base layer, so mlx-lm's own
training loop and adapter loading work unchanged, and only the top adapter's
weights are trained and saved.

Nothing in this module is used when the stack depth is 0.
"""
from __future__ import annotations

import json
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn


class FrozenLoRAStack(nn.Module):
    """A base linear layer plus a frozen sum of LoRA updates.

    The base layer and the frozen arrays are deliberately kept out of the
    module's parameter and child trees: they are never trained, never saved
    into an adapter file and never picked up a second time by mlx-lm's
    LoRA conversion. ``enabled = False`` bypasses the frozen updates (used for
    base-model generation).
    """

    def __init__(self, base: nn.Module) -> None:
        super().__init__()
        object.__setattr__(self, "_base", base)
        self._deltas = ()          # tuple of (lora_a, lora_b, scale); not a parameter
        self.enabled = True

    @property
    def base(self) -> nn.Module:
        return object.__getattribute__(self, "_base")

    @property
    def deltas(self) -> tuple:
        return self["_deltas"]

    def add_delta(self, lora_a: mx.array, lora_b: mx.array, scale: float) -> None:
        self["_deltas"] = self["_deltas"] + ((lora_a, lora_b, float(scale)),)

    def to_lora(self, r: int = 8, scale: float = 20.0, dropout: float = 0.0):
        """Hook used by mlx-lm's linear_to_lora_layers: put a trainable LoRA on top."""
        from mlx_lm.tuner.lora import LoRALinear
        lora = LoRALinear.from_base(self.base, r=r, dropout=dropout, scale=scale)
        lora.linear = self
        return lora

    def __call__(self, x):
        y = self.base(x)
        if not self.enabled:
            return y
        for lora_a, lora_b, scale in self["_deltas"]:
            y = y + (scale * ((x @ lora_a) @ lora_b)).astype(x.dtype)
        return y


def load_lora_deltas(adapter_path: str) -> tuple[dict[str, tuple[mx.array, mx.array]], float]:
    """Read an mlx-lm LoRA adapter as {module path: (lora_a, lora_b)} and its scale."""
    path = Path(adapter_path)
    cfg = json.loads((path / "adapter_config.json").read_text(encoding="utf-8"))
    fine_tune_type = cfg.get("fine_tune_type", "lora")
    if fine_tune_type != "lora":
        raise ValueError(
            f"Adapter at '{adapter_path}' has fine_tune_type={fine_tune_type!r}; "
            "only 'lora' adapters can be stacked."
        )
    scale = float(cfg["lora_parameters"]["scale"])
    weights = mx.load(str(path / "adapters.safetensors"))
    deltas: dict[str, dict[str, mx.array]] = {}
    for key, value in weights.items():
        module_path, _, leaf = key.rpartition(".")
        if leaf not in ("lora_a", "lora_b"):
            raise ValueError(f"Unexpected weight '{key}' in stacked adapter '{adapter_path}'.")
        deltas.setdefault(module_path, {})[leaf] = value
    out = {}
    for module_path, pair in deltas.items():
        if set(pair) != {"lora_a", "lora_b"}:
            raise ValueError(f"Incomplete LoRA pair for '{module_path}' in '{adapter_path}'.")
        out[module_path] = (pair["lora_a"], pair["lora_b"])
    return out, scale


def attach_stack(model: nn.Module, members: list[tuple[dict, float]]) -> None:
    """Attach frozen LoRA updates (oldest member first) to the model in place.

    Works before or after the trainable LoRA is applied: a path that is
    already a LoRALinear gets its inner base layer wrapped; a plain linear
    layer is replaced by a FrozenLoRAStack (which mlx-lm can later convert to
    LoRA through ``to_lora``).
    """
    from mlx.utils import tree_unflatten
    from mlx_lm.tuner.lora import LoRALinear

    modules = dict(model.named_modules())
    for deltas, scale in members:
        replacements = []
        for module_path, (lora_a, lora_b) in deltas.items():
            module = modules.get(module_path)
            if module is None:
                raise ValueError(f"Stacked adapter targets unknown layer '{module_path}'.")
            if isinstance(module, LoRALinear):
                inner = module.linear
                if not isinstance(inner, FrozenLoRAStack):
                    inner = FrozenLoRAStack(inner)
                    module.linear = inner
                inner.add_delta(lora_a, lora_b, scale)
            elif isinstance(module, FrozenLoRAStack):
                module.add_delta(lora_a, lora_b, scale)
            elif isinstance(module, (nn.Linear, nn.QuantizedLinear)):
                wrapper = FrozenLoRAStack(module)
                wrapper.add_delta(lora_a, lora_b, scale)
                modules[module_path] = wrapper
                replacements.append((module_path, wrapper))
            else:
                raise ValueError(
                    f"Cannot stack a LoRA update on layer '{module_path}' "
                    f"of type {type(module).__name__}."
                )
        if replacements:
            model.update_modules(tree_unflatten(replacements))


def attach_stack_from_paths(model: nn.Module, adapter_paths: list[str]) -> None:
    attach_stack(model, [load_lora_deltas(p) for p in adapter_paths])


def iter_stack_layers(model: nn.Module):
    for _, module in model.named_modules():
        if isinstance(module, FrozenLoRAStack):
            yield module


def detach_stack(model: nn.Module) -> None:
    """Remove every FrozenLoRAStack, restoring the plain (LoRA) structure."""
    from mlx.utils import tree_unflatten
    from mlx_lm.tuner.lora import LoRALinear

    named = model.named_modules()
    inner: set[int] = set()
    for _, module in named:
        if isinstance(module, LoRALinear) and isinstance(module.linear, FrozenLoRAStack):
            inner.add(id(module.linear))
            module.linear = module.linear.base
    # Any other FrozenLoRAStack replaced a plain layer: put the layer back.
    replacements = [
        (name, module.base) for name, module in named
        if isinstance(module, FrozenLoRAStack) and id(module) not in inner
    ]
    if replacements:
        model.update_modules(tree_unflatten(replacements))


def set_stack_enabled(model: nn.Module, enabled: bool) -> None:
    for layer in iter_stack_layers(model):
        layer.enabled = enabled
