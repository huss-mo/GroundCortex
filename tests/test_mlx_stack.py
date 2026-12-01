"""MLX frozen LoRA stack: layer math, training freeze, manager hot-swap and bypass.

Uses a tiny two-layer model and adapter files written to tmp_path, so no real
model is needed. Skipped when mlx-lm is not installed.
"""
from __future__ import annotations

import json
from unittest.mock import MagicMock, patch

import pytest

mlx_lm = pytest.importorskip("mlx_lm")

import mlx.core as mx
import mlx.nn as nn
from mlx.utils import tree_flatten
from mlx_lm.tuner.lora import LoRALinear
from mlx_lm.tuner.utils import linear_to_lora_layers

from groundcortex.inference.mlx_stack import (
    FrozenLoRAStack,
    attach_stack,
    attach_stack_from_paths,
    detach_stack,
    iter_stack_layers,
    load_lora_deltas,
)

DIM, RANK = 8, 2


class _Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.proj = nn.Linear(DIM, DIM, bias=False)

    def __call__(self, x):
        return self.proj(x)


class _Tiny(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = [_Block(), _Block()]

    def __call__(self, x):
        for layer in self.layers:
            x = layer(x)
        return x


def _model():
    mx.random.seed(0)
    m = _Tiny()
    mx.eval(m.parameters())
    return m


def _write_adapter(path, seed, scale=2.0, layers=(0, 1), dropout=0.0):
    path.mkdir(parents=True, exist_ok=True)
    mx.random.seed(seed)
    weights = {}
    for i in layers:
        weights[f"layers.{i}.proj.lora_a"] = mx.random.normal((DIM, RANK)) * 0.3
        weights[f"layers.{i}.proj.lora_b"] = mx.random.normal((RANK, DIM)) * 0.3
    mx.save_safetensors(str(path / "adapters.safetensors"), weights)
    (path / "adapter_config.json").write_text(json.dumps({
        "fine_tune_type": "lora", "num_layers": len(layers),
        "lora_parameters": {"rank": RANK, "dropout": dropout, "scale": scale},
    }))
    return str(path), weights


def _reference(base_model, x, adapters):
    """Hand-computed forward: every layer = W x + sum_i s_i (x A_i) B_i."""
    for i, layer in enumerate(base_model.layers):
        y = layer.proj(x)
        for weights, scale in adapters:
            a = weights.get(f"layers.{i}.proj.lora_a")
            if a is not None:
                y = y + scale * ((x @ a) @ weights[f"layers.{i}.proj.lora_b"])
        x = y
    return x


def _x():
    mx.random.seed(42)
    return mx.random.normal((3, DIM))


def _close(a, b):
    return bool(mx.allclose(a, b, atol=1e-4).item())


# ──────────────────────────────────────────────────────────────────────────────
# Layer math
# ──────────────────────────────────────────────────────────────────────────────

def test_frozen_stack_sums_deltas_and_bypasses():
    base = nn.Linear(DIM, DIM, bias=False)
    a1, b1 = mx.random.normal((DIM, RANK)), mx.random.normal((RANK, DIM))
    a2, b2 = mx.random.normal((DIM, RANK)), mx.random.normal((RANK, DIM))
    w = FrozenLoRAStack(base)
    w.add_delta(a1, b1, 2.0)
    w.add_delta(a2, b2, 0.5)
    x = _x()
    expected = base(x) + 2.0 * ((x @ a1) @ b1) + 0.5 * ((x @ a2) @ b2)
    assert _close(w(x), expected)
    w.enabled = False
    assert _close(w(x), base(x))


def test_frozen_arrays_are_not_parameters():
    w = FrozenLoRAStack(nn.Linear(DIM, DIM))
    w.add_delta(mx.zeros((DIM, RANK)), mx.zeros((RANK, DIM)), 1.0)
    assert tree_flatten(w.parameters()) == []
    assert tree_flatten(w.children()) == []


def test_stack_from_files_matches_reference(tmp_path):
    p1, w1 = _write_adapter(tmp_path / "a1", seed=1)
    p2, w2 = _write_adapter(tmp_path / "a2", seed=2, scale=0.5)
    ref_model = _model()
    model = _model()
    attach_stack_from_paths(model, [p1, p2])
    x = _x()
    assert _close(model(x), _reference(ref_model, x, [(w1, 2.0), (w2, 0.5)]))


def test_load_lora_deltas_rejects_dora(tmp_path):
    p, _ = _write_adapter(tmp_path / "d", seed=1)
    cfg = json.loads((tmp_path / "d" / "adapter_config.json").read_text())
    cfg["fine_tune_type"] = "dora"
    (tmp_path / "d" / "adapter_config.json").write_text(json.dumps(cfg))
    with pytest.raises(ValueError, match="only 'lora'"):
        load_lora_deltas(p)


# ──────────────────────────────────────────────────────────────────────────────
# Training structure: one trainable LoRA on top of the frozen stack
# ──────────────────────────────────────────────────────────────────────────────

def test_training_structure_only_top_is_trainable(tmp_path):
    p1, w1 = _write_adapter(tmp_path / "a1", seed=1)
    model = _model()
    attach_stack_from_paths(model, [p1])
    # Mirror mlx_lm.lora.train_model: freeze, then convert to LoRA.
    model.freeze()
    linear_to_lora_layers(model, 2, {"rank": RANK, "scale": 2.0, "dropout": 0.0})
    for layer in model.layers:
        assert isinstance(layer.proj, LoRALinear)
        assert isinstance(layer.proj.linear, FrozenLoRAStack)
    trainable = dict(tree_flatten(model.trainable_parameters()))
    assert sorted(trainable) == [
        "layers.0.proj.lora_a", "layers.0.proj.lora_b",
        "layers.1.proj.lora_a", "layers.1.proj.lora_b",
    ]
    # Fresh top LoRA (lora_b = 0) => output == base + frozen stack.
    x = _x()
    assert _close(model(x), _reference(_model(), x, [(w1, 2.0)]))

    # Gradients flow only into the top LoRA.
    _, grads = nn.value_and_grad(model, lambda inp: model(inp).sum())(x)
    assert sorted(k for k, _ in tree_flatten(grads)) == sorted(trainable)


def test_attach_after_lora_and_detach(tmp_path):
    p1, w1 = _write_adapter(tmp_path / "a1", seed=1)
    model = _model()
    linear_to_lora_layers(model, 2, {"rank": RANK, "scale": 2.0, "dropout": 0.0})
    for layer in model.layers:      # top LoRA = 0
        layer.proj.lora_b = mx.zeros((RANK, DIM))
    attach_stack_from_paths(model, [p1])
    x = _x()
    assert _close(model(x), _reference(_model(), x, [(w1, 2.0)]))
    detach_stack(model)
    assert list(iter_stack_layers(model)) == []
    assert _close(model(x), _model()(x))


def test_detach_restores_plain_layers(tmp_path):
    p1, _ = _write_adapter(tmp_path / "a1", seed=1)
    model = _model()
    attach_stack_from_paths(model, [p1])
    detach_stack(model)
    assert all(isinstance(l.proj, nn.Linear) for l in model.layers)


# ──────────────────────────────────────────────────────────────────────────────
# MLXInferenceManager: stacked serving, hot-swap, base bypass
# ──────────────────────────────────────────────────────────────────────────────

def _manager(config, model):
    from groundcortex.inference.mlx_manager import MLXInferenceManager
    mgr = MLXInferenceManager(config)
    mgr._model = model
    mgr._tokenizer = MagicMock()
    return mgr


def test_manager_serves_stack_hot_swaps_and_bypasses(config, tmp_path):
    p1, w1 = _write_adapter(tmp_path / "a1", seed=1, scale=2.0)
    p2, w2 = _write_adapter(tmp_path / "a2", seed=2, scale=2.0)
    ref = _model()
    x = _x()
    base_out = ref(x)
    mgr = _manager(config, _model())

    mgr.load_adapter(p1, "v1")                        # unstacked first adapter
    assert mgr._stacking_used is False
    assert _close(mgr._model(x), _reference(ref, x, [(w1, 2.0)]))

    mgr.load_adapter(p2, "v2", stack_paths=[p1])      # base + A1 (frozen) + A2
    assert mgr.get_active_version() == "v2"
    assert _close(mgr._model(x), _reference(ref, x, [(w1, 2.0), (w2, 2.0)]))

    # generate_base must bypass the top LoRA and every frozen member.
    seen = {}
    def fake_generate(messages, max_new_tokens=512, **kw):
        seen["out"] = mgr._model(x)
        return "ok"
    with patch.object(mgr, "generate", side_effect=fake_generate):
        mgr.generate_base([{"role": "user", "content": "q"}])
    assert _close(seen["out"], base_out)
    # ... and restore the served stack afterwards.
    assert _close(mgr._model(x), _reference(ref, x, [(w1, 2.0), (w2, 2.0)]))

    mgr.set_active("v1")                              # back to A1 alone, no stack
    assert _close(mgr._model(x), _reference(ref, x, [(w1, 2.0)]))

    mgr.unload_adapter()                              # base means base
    assert _close(mgr._model(x), base_out)

    mgr.set_active("v2")                              # stack and scales restored
    assert _close(mgr._model(x), _reference(ref, x, [(w1, 2.0), (w2, 2.0)]))

    mgr.offload()
    assert mgr._stacking_used is False and mgr._adapter_stacks == {}


def test_manager_missing_member_fails_before_touching_model(config, tmp_path):
    p2, _ = _write_adapter(tmp_path / "a2", seed=2)
    mgr = _manager(config, _model())
    with pytest.raises(Exception):
        mgr.load_adapter(p2, "v2", stack_paths=[str(tmp_path / "missing")])
    assert mgr.list_loaded_adapters() == []
    assert not any(isinstance(m, (LoRALinear, FrozenLoRAStack))
                   for _, m in mgr._model.named_modules())


def test_manager_unstacked_path_never_imports_stack_code(config, tmp_path):
    """Depth 0: load/set_active/unload/generate_base never reach mlx_stack."""
    p1, _ = _write_adapter(tmp_path / "a1", seed=1)
    mgr = _manager(config, _model())
    with patch("groundcortex.inference.mlx_stack.attach_stack") as att, \
         patch("groundcortex.inference.mlx_stack.detach_stack") as det, \
         patch("groundcortex.inference.mlx_stack.set_stack_enabled") as en, \
         patch("groundcortex.inference.mlx_stack.iter_stack_layers") as it, \
         patch.object(mgr, "generate", return_value="ok"):
        mgr.load_adapter(p1, "v1")
        mgr.set_active("v1")
        mgr.generate_base([{"role": "user", "content": "q"}])
        mgr.unload_adapter()
    for m in (att, det, en, it):
        m.assert_not_called()


def test_manager_unstacked_reactivate_after_unload_serves_adapter(config, tmp_path):
    """Depth 0: adapter -> base -> adapter must serve the adapter again.

    unload_adapter() zeroes the LoRA scales and load_weights() does not restore
    them, so every activation sets the scale from the adapter's own config.
    """
    p1, w1 = _write_adapter(tmp_path / "a1", seed=1, scale=2.0)
    p2, w2 = _write_adapter(tmp_path / "a2", seed=2, scale=0.5)
    ref = _model()
    x = _x()
    base_out = ref(x)
    mgr = _manager(config, _model())

    mgr.load_adapter(p1, "v1")                        # first load: load_adapters()
    out1 = mgr._model(x)
    assert _close(out1, _reference(ref, x, [(w1, 2.0)]))
    assert not _close(out1, base_out)
    mgr.load_adapter(p2, "v2")                        # hot-swap: v2's own scale
    out2 = mgr._model(x)
    assert _close(out2, _reference(ref, x, [(w2, 0.5)]))

    mgr.unload_adapter()
    assert _close(mgr._model(x), base_out)

    mgr.set_active("v1")
    assert mgr.get_active_version() == "v1"
    out = mgr._model(x)
    assert not _close(out, base_out)
    assert _close(out, out1)
    mgr.set_active("v2")
    assert _close(mgr._model(x), out2)

    # generate_base bypasses the adapter and restores it afterwards.
    seen = {}
    def fake_generate(messages, max_new_tokens=512, **kw):
        seen["out"] = mgr._model(x)
        return "ok"
    with patch.object(mgr, "generate", side_effect=fake_generate):
        mgr.generate_base([{"role": "user", "content": "q"}])
    assert _close(seen["out"], base_out)
    assert _close(mgr._model(x), out2)

    mgr.unload_adapter()
    mgr.load_adapter(p1, "v1")                        # hot-swap load after base
    assert _close(mgr._model(x), out1)
    assert mgr._stacking_used is False


def test_manager_unstacked_scale_from_alpha_and_rank(config, tmp_path):
    """A config with alpha and rank but no scale gets scale = alpha / rank."""
    p1, _ = _write_adapter(tmp_path / "a1", seed=1, scale=2.0)
    p2, w2 = _write_adapter(tmp_path / "a2", seed=2)
    (tmp_path / "a2" / "adapter_config.json").write_text(json.dumps({
        "fine_tune_type": "lora", "num_layers": 2,
        "lora_parameters": {"rank": RANK, "dropout": 0.0, "alpha": 8.0},
    }))
    ref = _model()
    x = _x()
    mgr = _manager(config, _model())
    mgr.load_adapter(p1, "v1")
    mgr.unload_adapter()
    mgr.load_adapter(p2, "v2")
    assert _close(mgr._model(x), _reference(ref, x, [(w2, 8.0 / RANK)]))


# ──────────────────────────────────────────────────────────────────────────────
# Served adapters run in eval mode (LoRA dropout off)
# ──────────────────────────────────────────────────────────────────────────────

def _eval_model():
    """Tiny model in eval mode, as mlx_lm.load() returns it."""
    m = _model()
    m.eval()
    return m


def _iter_lora(model):
    return [m for _, m in model.named_modules() if isinstance(m, LoRALinear)]


def _assert_eval_and_deterministic(mgr):
    x = mx.random.normal((64, DIM))
    assert all(not m.training for _, m in mgr._model.named_modules())
    first, second = mgr._model(x), mgr._model(x)
    assert mx.array_equal(first, second).item()


def test_manager_unstacked_serves_in_eval_mode(config, tmp_path):
    """Depth 0: an adapter trained with dropout is served without it."""
    p1, _ = _write_adapter(tmp_path / "a1", seed=1, dropout=0.1)
    p2, _ = _write_adapter(tmp_path / "a2", seed=2, dropout=0.1)
    mgr = _manager(config, _eval_model())
    mgr.load_adapter(p1, "v1")
    assert _iter_lora(mgr._model)
    _assert_eval_and_deterministic(mgr)
    mgr.load_adapter(p2, "v2")
    _assert_eval_and_deterministic(mgr)
    mgr.unload_adapter()
    _assert_eval_and_deterministic(mgr)
    mgr.set_active("v1")
    _assert_eval_and_deterministic(mgr)


def test_manager_stacked_serves_in_eval_mode(config, tmp_path):
    """Stacked: first load on a stack, hot-swap and reactivation stay in eval mode."""
    p1, _ = _write_adapter(tmp_path / "a1", seed=1, dropout=0.1)
    p2, _ = _write_adapter(tmp_path / "a2", seed=2, dropout=0.1)
    p3, _ = _write_adapter(tmp_path / "a3", seed=3, dropout=0.1)
    mgr = _manager(config, _eval_model())
    mgr.load_adapter(p2, "v2", stack_paths=[p1])      # LoRA structure created here
    assert _iter_lora(mgr._model) and list(iter_stack_layers(mgr._model))
    _assert_eval_and_deterministic(mgr)
    mgr.load_adapter(p3, "v3", stack_paths=[p1, p2])
    _assert_eval_and_deterministic(mgr)
    mgr.unload_adapter()
    _assert_eval_and_deterministic(mgr)
    mgr.set_active("v2")
    _assert_eval_and_deterministic(mgr)


# ──────────────────────────────────────────────────────────────────────────────
# MLXTrainer passes the stack to the training subprocess only when stacked
# ──────────────────────────────────────────────────────────────────────────────

def _capture_train_args(config, tmp_path, **train_kwargs):
    from datasets import Dataset
    from groundcortex.training.mlx_trainer import MLXTrainer
    config.use_qlora = True
    config.output_dir = tmp_path / "adapters"
    ds = Dataset.from_list(
        [{"messages": [{"role": "user", "content": "q"}, {"role": "assistant", "content": "a"}]}] * 2
    )
    captured = {}

    class _Proc:
        exitcode = 0
        def __init__(self, target, args):
            captured["args"] = args
        def start(self):
            pass
        def join(self):
            pass

    ctx = MagicMock()
    ctx.Process = _Proc
    with patch("multiprocessing.get_context", return_value=ctx):
        MLXTrainer(config).train(ds, "v1", **train_kwargs)
    return captured["args"][0]


def test_trainer_unstacked_train_args_have_no_stack(config, tmp_path):
    args = _capture_train_args(config, tmp_path)
    assert "adapter_stack" not in args


def test_trainer_stacked_train_args(config, tmp_path):
    args = _capture_train_args(config, tmp_path, stack_paths=["/a/v1", "/a/v2"])
    assert args["adapter_stack"] == ["/a/v1", "/a/v2"]
