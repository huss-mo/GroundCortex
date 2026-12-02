"""Stack anchoring on the MLX backend (GROUNDCORTEX_STACK_ANCHOR_WEIGHT).

Flag-off identity of the trainer, teacher recording, the KL term and the
anchored training loop on a tiny model. Skipped without mlx-lm.
"""
from __future__ import annotations

from unittest.mock import MagicMock, patch

import pytest

mlx_lm = pytest.importorskip("mlx_lm")

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
from mlx.utils import tree_flatten
from mlx_lm.tuner.lora import LoRALinear
from mlx_lm.tuner.trainer import TrainingArgs
from mlx_lm.tuner.utils import linear_to_lora_layers

from groundcortex.training import mlx_anchor
from groundcortex.training.mlx_trainer import MLXTrainer, _mlx_train_subprocess

VOCAB, DIM = 40, 16
RECORD = {"messages": [{"role": "user", "content": "q"}, {"role": "assistant", "content": "a"}]}
OLD_TRAIN_ARG_KEYS = {
    "model_name", "adapter_dir", "rank", "alpha", "learning_rate", "batch_size",
    "iters", "gradient_accumulation", "num_lora_layers",
}


# ──────────────────────────────────────────────────────────────────────────────
# Trainer: flag-off identity
# ──────────────────────────────────────────────────────────────────────────────

def _capture_train_args(config, **train_kwargs):
    from datasets import Dataset
    ds = Dataset.from_list([RECORD] * 4)
    captured = {}

    class _Proc:
        exitcode = 0

        def __init__(self, target, args):
            captured["target"] = target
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


ANCHORS = [{"messages": RECORD["messages"]}]


def test_weight_zero_train_args_identical(config):
    """Weight 0: the subprocess gets exactly the pre-anchoring arguments."""
    config.adapter_stack_depth = 1
    args = _capture_train_args(config, stack_paths=["/a/v1"], anchor_examples=ANCHORS)
    assert set(args) == OLD_TRAIN_ARG_KEYS | {"adapter_stack"}
    assert set(_capture_train_args(config)) == OLD_TRAIN_ARG_KEYS


def test_anchors_need_a_stack(config):
    config.adapter_stack_depth = 1
    config.stack_anchor_weight = 2.0
    assert set(_capture_train_args(config, anchor_examples=ANCHORS)) == OLD_TRAIN_ARG_KEYS


def test_weight_and_stack_pass_anchors(config):
    config.adapter_stack_depth = 1
    config.stack_anchor_weight = 2.0
    args = _capture_train_args(config, stack_paths=["/a/v1"], anchor_examples=ANCHORS)
    assert args["anchor_examples"] == ANCHORS
    assert args["anchor_weight"] == 2.0


def test_hyperparams_snapshot_records_weight_only_when_on(config):
    assert "stack_anchor_weight" not in MLXTrainer(config).hyperparams_snapshot()
    config.stack_anchor_weight = 2.0
    assert "stack_anchor_weight" not in MLXTrainer(config).hyperparams_snapshot()  # depth 0
    config.adapter_stack_depth = 1
    assert MLXTrainer(config).hyperparams_snapshot()["stack_anchor_weight"] == 2.0


def _subprocess_args(tmp_path, **extra):
    return {
        "model_name": "m", "adapter_dir": str(tmp_path / "v1"), "rank": 4, "alpha": 8,
        "learning_rate": 1e-4, "batch_size": 2, "iters": 3, "gradient_accumulation": 1,
        "num_lora_layers": 0, **extra,
    }


def _run_subprocess_fn(train_args):
    model = MagicMock()
    model.layers = [MagicMock()] * 2
    train_set = MagicMock()
    with (
        patch("mlx_lm.load", return_value=(model, MagicMock())),
        patch("mlx_lm.utils.quantize_model", return_value=(model, {})),
        patch("mlx_lm.lora.train_model") as train_model,
        patch("mlx_lm.tuner.datasets.ChatDataset", return_value=train_set),
        patch("groundcortex.inference.mlx_stack.attach_stack_from_paths"),
        patch("groundcortex.training.mlx_anchor.anchored_train_model") as anchored,
    ):
        _mlx_train_subprocess(train_args, [RECORD])
    return train_model, anchored, model, train_set


def test_subprocess_without_anchors_calls_train_model_directly(tmp_path):
    """Flag off (no anchor args): the unchanged mlx-lm train_model call."""
    for extra in ({}, {"adapter_stack": ["/a/v1"]}):
        train_model, anchored, model, train_set = _run_subprocess_fn(_subprocess_args(tmp_path, **extra))
        anchored.assert_not_called()
        train_model.assert_called_once()
        (ns, m, ts), kw = train_model.call_args
        assert m is model and ts is train_set and set(kw) == {"valid_set"}


def test_subprocess_with_anchors_uses_anchored_path(tmp_path):
    args = _subprocess_args(tmp_path, adapter_stack=["/a/v1"],
                            anchor_examples=ANCHORS, anchor_weight=3.0)
    train_model, anchored, model, _ = _run_subprocess_fn(args)
    train_model.assert_not_called()
    anchored.assert_called_once()
    a = anchored.call_args.args
    assert a[1] is model and a[5] == ANCHORS and a[6] == 3.0


# ──────────────────────────────────────────────────────────────────────────────
# Anchor tokenization
# ──────────────────────────────────────────────────────────────────────────────

class _Tok:
    """Chat template stand-in: [role id] + one token per character."""

    def apply_chat_template(self, messages, tools=None, add_generation_prompt=False, return_dict=False):
        out = []
        for m in messages:
            out += [1 if m["role"] == "user" else 2] + [3 + (ord(c) % 30) for c in m["content"]]
        if add_generation_prompt:
            out += [2]
        return out


def test_anchor_items_answer_positions():
    rec = {"messages": [{"role": "user", "content": "abc"}, {"role": "assistant", "content": "xy"}]}
    (tokens, pos), = mlx_anchor.anchor_items([rec], _Tok(), max_seq_length=64)
    # prompt = [1,a,b,c] + generation prompt [2] -> offset 5; answer tokens = tokens[5:]
    assert len(tokens) == 7
    assert pos == [4, 5]             # predicting tokens[5] and tokens[6]


def test_anchor_items_truncation_and_empty():
    rec = {"messages": [{"role": "user", "content": "abcdef"}, {"role": "assistant", "content": "xyz"}]}
    (tokens, pos), = mlx_anchor.anchor_items([rec], _Tok(), max_seq_length=9)
    assert len(tokens) == 9 and pos == [7]
    assert mlx_anchor.anchor_items([rec], _Tok(), max_seq_length=8) == []


# ──────────────────────────────────────────────────────────────────────────────
# Teacher and KL on a tiny language model
# ──────────────────────────────────────────────────────────────────────────────

class _Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.proj = nn.Linear(DIM, DIM, bias=False)

    def __call__(self, x):
        return x + self.proj(x)


class _LM(nn.Module):
    def __init__(self):
        super().__init__()
        self.embed = nn.Embedding(VOCAB, DIM)
        self.layers = [_Block(), _Block()]
        self.head = nn.Linear(DIM, VOCAB, bias=False)

    def __call__(self, x):
        h = self.embed(x)
        for layer in self.layers:
            h = layer(h)
        return self.head(h)


def _lm():
    mx.random.seed(0)
    m = _LM()
    mx.eval(m.parameters())
    return m


def _items():
    return [([5, 6, 7, 8, 9, 10], [3, 4]), ([5, 11, 12, 13], [2]), ([7, 8, 9, 10, 11], [1, 2, 3])]


def _add_lora(model):
    model.freeze()
    linear_to_lora_layers(model, 2, {"rank": 2, "dropout": 0.0, "scale": 2.0})


def test_teacher_batches_and_zero_kl_at_init():
    model = _lm()
    batches = mlx_anchor.record_teacher(model, _items(), batch_size=2)
    assert [b[0].shape[0] for b in batches] == [2, 1]
    inp, pos, mask, logp = batches[0]
    assert logp.shape == (2, 2, VOCAB) and mask.tolist() == [[1, 1], [1, 0]]
    assert mx.allclose(mx.exp(logp).sum(-1), mx.ones((2, 2)), atol=1e-5)
    _add_lora(model)          # trainable LoRA starts with lora_b = 0
    for b in batches:
        assert abs(mlx_anchor.anchor_kl(model, *b).item()) < 1e-6


def test_kl_positive_and_differentiable_after_change():
    model = _lm()
    batches = mlx_anchor.record_teacher(model, _items(), batch_size=2)
    _add_lora(model)
    for _, m in model.named_modules():
        if isinstance(m, LoRALinear):
            m.lora_b = mx.random.normal(m.lora_b.shape) * 0.5
    kl, grads = nn.value_and_grad(model, lambda mdl: mlx_anchor.anchor_kl(mdl, *batches[0]))(model)
    assert kl.item() > 1e-4
    flat = dict(tree_flatten(grads))
    assert flat and all(k.endswith(("lora_a", "lora_b")) for k in flat)
    assert any(mx.abs(v).sum().item() > 0 for v in flat.values())


def test_masked_positions_do_not_count():
    model = _lm()
    (inp, pos, mask, logp), = mlx_anchor.record_teacher(model, _items()[:2], batch_size=2)
    _add_lora(model)
    for _, m in model.named_modules():
        if isinstance(m, LoRALinear):
            m.lora_b = mx.random.normal(m.lora_b.shape) * 0.5
    full = mlx_anchor.anchor_kl(model, inp, pos, mask, logp).item()
    garbage = mx.where(mask[..., None] > 0, logp, mx.zeros_like(logp))   # corrupt masked rows
    assert abs(mlx_anchor.anchor_kl(model, inp, pos, mask, garbage).item() - full) < 1e-6


# ──────────────────────────────────────────────────────────────────────────────
# Anchored training loop
# ──────────────────────────────────────────────────────────────────────────────

class _DS:
    """Minimal ChatDataset stand-in: items are token lists, prompt = first 2 tokens."""

    def __init__(self, items):
        self._items = items

    def process(self, d):
        return (d, 2)

    def __getitem__(self, i):
        return self._items[i]

    def __len__(self):
        return len(self._items)


def test_anchored_train_runs_and_logs(tmp_path, capsys):
    from mlx_lm.tuner.datasets import CacheDataset
    model = _lm()
    anchors = mlx_anchor.record_teacher(model, _items(), batch_size=2)
    _add_lora(model)
    args = TrainingArgs(batch_size=2, iters=4, steps_per_report=2, steps_per_save=100,
                        adapter_file=str(tmp_path / "adapters.safetensors"),
                        max_seq_length=32, grad_accumulation_steps=2)
    ds = CacheDataset(_DS([[1, 2, 3, 4, 5], [1, 2, 6, 7], [1, 2, 8, 9, 10], [1, 2, 11]]))
    mlx_anchor.anchored_train(model, optim.Adam(learning_rate=1e-2), ds, None, args=args,
                              anchors=anchors, weight=1.0)
    out = capsys.readouterr().out
    steps = [l for l in out.splitlines() if l.startswith("Anchor step")]
    assert len(steps) == 4
    assert float(steps[0].split("KL ")[1].split(",")[0]) < 1e-5      # student == teacher at step 1
    reports = [l for l in out.splitlines() if l.startswith("Iter ") and "Train loss" in l]
    assert len(reports) == 2 and all("Anchor KL" in l for l in reports)
    saved = mx.load(str(tmp_path / "adapters.safetensors"))
    assert saved and all(k.endswith(("lora_a", "lora_b")) for k in saved)


def test_anchored_train_model_installs_and_restores_loop(monkeypatch):
    import mlx_lm.lora as mlx_lora
    original = mlx_lora.train
    seen = {}

    def fake_train_model(args, model, train_set, valid_set=None):
        seen["train"] = mlx_lora.train

    monkeypatch.setattr(mlx_lora, "train_model", fake_train_model)
    monkeypatch.setattr(mlx_anchor, "anchor_items", lambda recs, tok, n: _items())
    args = MagicMock(max_seq_length=32, batch_size=2)
    mlx_anchor.anchored_train_model(args, _lm(), None, None, None, ANCHORS, 4.0)
    assert seen["train"].func is mlx_anchor.anchored_train
    assert seen["train"].keywords["weight"] == 4.0
    assert len(seen["train"].keywords["anchors"]) == 2
    assert mlx_lora.train is original
