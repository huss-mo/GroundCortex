"""Standalone rehearsal on the MLX backend (GROUNDCORTEX_STACK_REHEARSE_STANDALONE).

Flag-off identity of the trainer, the pool schedule, and the rehearsal training
loop on a tiny model with a frozen stack: the stack is off for the rehearsal
cross-entropy and on for the new cross-entropy and the KL term, whatever the
order of steps and sequence lengths (retraces of the compiled step), and the
gradient is right with gradient checkpointing. Skipped without mlx-lm.
"""
from __future__ import annotations

import re
from unittest.mock import MagicMock, patch

import pytest

mlx_lm = pytest.importorskip("mlx_lm")

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
from mlx.utils import tree_flatten
from mlx_lm.tuner import trainer as T
from mlx_lm.tuner.datasets import CacheDataset
from mlx_lm.tuner.lora import LoRALinear
from mlx_lm.tuner.trainer import TrainingArgs
from mlx_lm.tuner.utils import linear_to_lora_layers

from groundcortex.inference.mlx_stack import attach_stack, iter_stack_layers, set_stack_enabled
from groundcortex.training import mlx_anchor, mlx_rehearse
from groundcortex.training.mlx_trainer import MLXTrainer, _mlx_train_subprocess

VOCAB, DIM = 40, 16
RECORD = {"messages": [{"role": "user", "content": "q"}, {"role": "assistant", "content": "a"}]}
OLD_TRAIN_ARG_KEYS = {
    "model_name", "adapter_dir", "rank", "alpha", "learning_rate", "batch_size",
    "iters", "gradient_accumulation", "num_lora_layers",
}


# ──────────────────────────────────────────────────────────────────────────────
# Trainer: flag-off identity and argument passing
# ──────────────────────────────────────────────────────────────────────────────

def _capture_train_args(config, n=4, **train_kwargs):
    from datasets import Dataset
    ds = Dataset.from_list([RECORD] * n)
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


MASK = [True, False, True, False]


def test_flag_off_ignores_mask(config):
    config.adapter_stack_depth = 1
    args = _capture_train_args(config, stack_paths=["/a/v1"], rehearsal_mask=MASK)
    assert set(args) == OLD_TRAIN_ARG_KEYS | {"adapter_stack"}


def test_flag_on_needs_stack(config):
    config.adapter_stack_depth = 1
    config.stack_rehearse_standalone = True
    assert set(_capture_train_args(config, rehearsal_mask=MASK)) == OLD_TRAIN_ARG_KEYS


def test_flag_on_without_rehearsal_rows_unchanged(config):
    config.adapter_stack_depth = 1
    config.stack_rehearse_standalone = True
    for mask in (None, [False] * 4):
        args = _capture_train_args(config, stack_paths=["/a/v1"], rehearsal_mask=mask)
        assert set(args) == OLD_TRAIN_ARG_KEYS | {"adapter_stack"}


def test_flag_on_passes_indices_and_keeps_iters(config):
    config.adapter_stack_depth = 1
    config.stack_rehearse_standalone = True
    base = _capture_train_args(config, stack_paths=["/a/v1"])
    args = _capture_train_args(config, stack_paths=["/a/v1"], rehearsal_mask=MASK)
    assert args["rehearsal_indices"] == [0, 2]
    assert args["iters"] == base["iters"]
    assert "anchor_examples" not in args


def test_flag_on_with_anchors(config):
    config.adapter_stack_depth = 1
    config.stack_rehearse_standalone = True
    config.stack_anchor_weight = 2.0
    anchors = [{"messages": RECORD["messages"]}]
    args = _capture_train_args(config, stack_paths=["/a/v1"], anchor_examples=anchors,
                               rehearsal_mask=MASK)
    assert args["rehearsal_indices"] == [0, 2]
    assert args["anchor_examples"] == anchors and args["anchor_weight"] == 2.0


def test_mask_length_mismatch_raises(config):
    config.adapter_stack_depth = 1
    config.stack_rehearse_standalone = True
    with pytest.raises(ValueError, match="rehearsal_mask"):
        _capture_train_args(config, stack_paths=["/a/v1"], rehearsal_mask=[True])


def test_hyperparams_snapshot_records_flag_only_when_on(config):
    assert "stack_rehearse_standalone" not in MLXTrainer(config).hyperparams_snapshot()
    config.stack_rehearse_standalone = True
    assert "stack_rehearse_standalone" not in MLXTrainer(config).hyperparams_snapshot()  # depth 0
    config.adapter_stack_depth = 1
    assert MLXTrainer(config).hyperparams_snapshot()["stack_rehearse_standalone"] is True


def _subprocess_args(tmp_path, **extra):
    return {
        "model_name": "m", "adapter_dir": str(tmp_path / "v1"), "rank": 4, "alpha": 8,
        "learning_rate": 1e-4, "batch_size": 2, "iters": 3, "gradient_accumulation": 1,
        "num_lora_layers": 0, **extra,
    }


def _run_subprocess_fn(train_args, records):
    model = MagicMock()
    model.layers = [MagicMock()] * 2
    with (
        patch("mlx_lm.load", return_value=(model, MagicMock())),
        patch("mlx_lm.utils.quantize_model", return_value=(model, {})),
        patch("mlx_lm.lora.train_model") as train_model,
        patch("mlx_lm.tuner.datasets.ChatDataset",
              side_effect=lambda recs, tok, **kw: ("DS", list(recs))),
        patch("groundcortex.inference.mlx_stack.attach_stack_from_paths"),
        patch("groundcortex.training.mlx_anchor.anchored_train_model") as anchored,
        patch("groundcortex.training.mlx_rehearse.rehearsal_train_model") as rehearsed,
    ):
        _mlx_train_subprocess(train_args, records)
    return train_model, anchored, rehearsed, model


def _rec(i):
    return {"messages": [{"role": "user", "content": f"q{i}"},
                         {"role": "assistant", "content": f"a{i}"}]}


def test_subprocess_without_indices_unchanged(tmp_path):
    records = [_rec(i) for i in range(3)]
    train_model, anchored, rehearsed, _ = _run_subprocess_fn(
        _subprocess_args(tmp_path, adapter_stack=["/a/v1"]), records)
    rehearsed.assert_not_called()
    anchored.assert_not_called()
    train_model.assert_called_once()
    assert train_model.call_args.args[2] == ("DS", records)


def test_subprocess_splits_pools(tmp_path):
    records = [_rec(i) for i in range(4)]
    anchors = [{"messages": RECORD["messages"]}]
    args = _subprocess_args(tmp_path, adapter_stack=["/a/v1"], rehearsal_indices=[1, 3],
                            anchor_examples=anchors, anchor_weight=3.0)
    train_model, anchored, rehearsed, model = _run_subprocess_fn(args, records)
    train_model.assert_not_called()
    anchored.assert_not_called()
    a = rehearsed.call_args.args
    assert a[1] is model
    assert a[3] == ("DS", [records[0], records[2]])        # new pool
    assert a[4] == ("DS", [records[1], records[3]])        # rehearsal pool
    assert a[5] == ("DS", [])                              # validation (empty)
    assert a[6] == anchors and a[7] == 3.0


def test_subprocess_rehearsal_without_anchors(tmp_path):
    records = [_rec(i) for i in range(2)]
    args = _subprocess_args(tmp_path, adapter_stack=["/a/v1"], rehearsal_indices=[0])
    _, _, rehearsed, _ = _run_subprocess_fn(args, records)
    a = rehearsed.call_args.args
    assert a[6] == [] and a[7] == 0.0


# ──────────────────────────────────────────────────────────────────────────────
# Pool schedule
# ──────────────────────────────────────────────────────────────────────────────

def test_pool_schedule_proportional_and_deterministic():
    s = mlx_rehearse.pool_schedule(n_new=30, n_rehearsal=10, iters=40)
    assert len(s) == 40 and sum(s) == 10
    assert s == mlx_rehearse.pool_schedule(30, 10, 40)
    # Evenly spread: every 4th step.
    assert [i + 1 for i, r in enumerate(s) if r] == list(range(4, 41, 4))
    # Prefix counts follow the proportion at every step.
    for i in range(1, 41):
        assert sum(s[:i]) == i * 10 // 40


def test_pool_schedule_edges():
    assert mlx_rehearse.pool_schedule(0, 5, 7) == [True] * 7
    assert mlx_rehearse.pool_schedule(5, 0, 7) == [False] * 7
    assert sum(mlx_rehearse.pool_schedule(7, 3, 25)) == 25 * 3 // 10
    with pytest.raises(ValueError):
        mlx_rehearse.pool_schedule(0, 0, 3)


# ──────────────────────────────────────────────────────────────────────────────
# Tiny language model with a frozen stack
# ──────────────────────────────────────────────────────────────────────────────

def _lm_class():
    """A fresh model class per test: grad_checkpoint patches the layer class in place."""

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

    return _LM


def _stacked_lm(cls):
    """Base + a strong frozen stack (no trainable LoRA yet)."""
    mx.random.seed(0)
    model = cls()
    mx.eval(model.parameters())
    mx.random.seed(1)
    deltas = {f"layers.{i}.proj": (mx.random.normal((DIM, 2)) * 1.5,
                                   mx.random.normal((2, DIM)) * 1.5) for i in range(2)}
    attach_stack(model, [(deltas, 1.0)])
    return model


def _add_lora(model, lora_b_scale=0.0):
    model.freeze()
    linear_to_lora_layers(model, 2, {"rank": 2, "dropout": 0.0, "scale": 2.0})
    if lora_b_scale:
        mx.random.seed(2)
        for _, m in model.named_modules():
            if isinstance(m, LoRALinear):
                m.lora_b = mx.random.normal(m.lora_b.shape) * lora_b_scale
    mx.eval(model.parameters())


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


def _seq(start, n):
    return [1, 2] + [3 + (start + k) % (VOCAB - 3) for k in range(n - 2)]


# Lengths on both sides of the 32-token padding boundary, in both pools, so the
# two modes share batch shapes and each mode also sees a shape change.
NEW_ITEMS = [_seq(0, 6), _seq(5, 40)]
REH_ITEMS = [_seq(11, 7), _seq(17, 45)]
# Three anchor batches of different lengths, cycled independently of the two pools,
# so anchor shapes do not separate the modes either.
ANCHOR_ITEMS = [([5, 6, 7, 8, 9, 10], [3, 4]), ([7, 8, 9, 10, 11], [1, 2, 3]), ([5, 11, 12, 13], [2])]


def _batch(item, max_seq_length=128):
    return next(T.iterate_batches(CacheDataset(_DS([item])), 1, max_seq_length))


def _args(tmp_path, **kw):
    kw.setdefault("batch_size", 1)
    kw.setdefault("iters", 8)
    kw.setdefault("steps_per_report", 4)
    kw.setdefault("steps_per_save", 1000)
    kw.setdefault("max_seq_length", 128)
    kw.setdefault("grad_checkpoint", True)
    return TrainingArgs(adapter_file=str(tmp_path / "adapters.safetensors"), **kw)


def _ce_eager(model, item, stack_on):
    set_stack_enabled(model, stack_on)
    try:
        batch, lengths = _batch(item)
        return T.default_loss(model, batch, lengths)[0].item()
    finally:
        set_stack_enabled(model, True)


def _steps(out):
    pat = re.compile(r"^Step (\d+) \[(rehearsal|new)\]: CE ([-\d.]+)(?:, KL ([-\d.e+]+))?$")
    rows = []
    for line in out.splitlines():
        m = pat.match(line)
        if m:
            rows.append((int(m[1]), m[2], float(m[3]), None if m[4] is None else float(m[4])))
    return rows


def _match(v, values):
    return any(abs(v - x) < 2e-3 for x in values)


@pytest.mark.parametrize("with_anchors", [True, False])
def test_stack_off_only_for_rehearsal_ce_across_retraces(tmp_path, capsys, with_anchors):
    """Learning rate 0: every step's CE must equal the eager CE of its batch under the
    right stack setting, and the KL (teacher = base + stack) must stay 0. Modes alternate
    and share batch shapes, so a stale compiled trace would give the wrong value."""
    model = _stacked_lm(_lm_class())
    anchors = mlx_anchor.record_teacher(model, ANCHOR_ITEMS, batch_size=1) if with_anchors else []
    _add_lora(model)
    on = {i: _ce_eager(model, it, True) for i, it in enumerate(NEW_ITEMS + REH_ITEMS)}
    off = {i: _ce_eager(model, it, False) for i, it in enumerate(NEW_ITEMS + REH_ITEMS)}
    new_on = [on[0], on[1]]
    reh_on, reh_off = [on[2], on[3]], [off[2], off[3]]
    # The test is only meaningful when the stack changes the loss a lot.
    assert all(abs(a - b) > 0.1 for a, b in zip(reh_on, reh_off))

    mlx_rehearse.rehearsal_train(
        model, optim.SGD(learning_rate=0.0),
        CacheDataset(_DS(NEW_ITEMS)), None, args=_args(tmp_path, iters=24),
        rehearsal_dataset=CacheDataset(_DS(REH_ITEMS)), anchors=anchors, weight=1.0,
    )
    steps = _steps(capsys.readouterr().out)
    assert [s[1] for s in steps] == ["new", "rehearsal"] * 12
    for _, pool, ce, kl in steps:
        if pool == "rehearsal":
            assert _match(ce, reh_off) and not _match(ce, reh_on)
        else:
            assert _match(ce, new_on)
        if with_anchors:
            assert kl is not None and abs(kl) < 1e-5          # KL with the stack on
        else:
            assert kl is None
    assert all(layer.enabled for layer in iter_stack_layers(model))


def test_reports_separate_pool_ce(tmp_path, capsys):
    model = _stacked_lm(_lm_class())
    anchors = mlx_anchor.record_teacher(model, ANCHOR_ITEMS, batch_size=1)
    _add_lora(model)
    mlx_rehearse.rehearsal_train(
        model, optim.Adam(learning_rate=1e-2),
        CacheDataset(_DS(NEW_ITEMS * 3)), None,
        args=_args(tmp_path, iters=8, steps_per_report=4, grad_accumulation_steps=2),
        rehearsal_dataset=CacheDataset(_DS(REH_ITEMS)), anchors=anchors, weight=0.5,
    )
    out = capsys.readouterr().out
    steps = _steps(out)
    assert len(steps) == 8
    assert sum(1 for s in steps if s[1] == "rehearsal") == sum(mlx_rehearse.pool_schedule(6, 2, 8))
    reports = [l for l in out.splitlines() if l.startswith("Iter ") and "Train loss" in l]
    assert len(reports) == 2
    for line in reports:
        assert "Rehearsal CE" in line and "New CE" in line and "Anchor KL" in line
    saved = mx.load(str(tmp_path / "adapters.safetensors"))
    assert saved and all(k.endswith(("lora_a", "lora_b")) for k in saved)


def test_small_pool_is_cycled_to_batch_size(tmp_path, capsys):
    model = _stacked_lm(_lm_class())
    _add_lora(model)
    mlx_rehearse.rehearsal_train(
        model, optim.Adam(learning_rate=1e-2),
        CacheDataset(_DS(NEW_ITEMS * 2)), None, args=_args(tmp_path, batch_size=2, iters=5),
        rehearsal_dataset=CacheDataset(_DS(REH_ITEMS[:1])), anchors=[], weight=0.0,
    )
    out = capsys.readouterr().out
    assert len(_steps(out)) == 5
    assert "repeated to fill its batches" in out


def test_rehearsal_only_pool(tmp_path, capsys):
    model = _stacked_lm(_lm_class())
    _add_lora(model)
    mlx_rehearse.rehearsal_train(
        model, optim.Adam(learning_rate=1e-2),
        CacheDataset(_DS([])), None, args=_args(tmp_path, iters=3),
        rehearsal_dataset=CacheDataset(_DS(REH_ITEMS)), anchors=[], weight=0.0,
    )
    assert [s[1] for s in _steps(capsys.readouterr().out)] == ["rehearsal"] * 3


def test_needs_a_stack(tmp_path):
    cls = _lm_class()
    mx.random.seed(0)
    model = cls()
    _add_lora(model)
    with pytest.raises(ValueError, match="frozen adapter stack"):
        mlx_rehearse.rehearsal_train(
            model, optim.Adam(learning_rate=1e-2), CacheDataset(_DS(NEW_ITEMS)), None,
            args=_args(tmp_path), rehearsal_dataset=CacheDataset(_DS(REH_ITEMS)),
        )


# ──────────────────────────────────────────────────────────────────────────────
# Gradient under gradient checkpointing
# ──────────────────────────────────────────────────────────────────────────────

def _reference_grads(model, item, anchor, weight, switch_inside=False):
    """Eager gradient of CE(stack off) + w * KL(stack on).

    switch_inside=True takes one value_and_grad of a loss that switches the stack
    off for the CE and back on for the KL (the naive approach).
    """
    batch, lengths = _batch(item)

    if switch_inside:
        def loss(m):
            set_stack_enabled(m, False)
            ce = T.default_loss(m, batch, lengths)[0]
            set_stack_enabled(m, True)
            return ce + weight * mlx_anchor.anchor_kl(m, *anchor)
        _, g = nn.value_and_grad(model, loss)(model)
        return dict(tree_flatten(g))

    set_stack_enabled(model, False)
    _, g1 = nn.value_and_grad(model, lambda m: T.default_loss(m, batch, lengths)[0])(model)
    set_stack_enabled(model, True)
    _, g2 = nn.value_and_grad(model, lambda m: mlx_anchor.anchor_kl(m, *anchor))(model)
    g1, g2 = dict(tree_flatten(g1)), dict(tree_flatten(g2))
    return {k: g1[k] + weight * g2[k] for k in g1}


def _params(model):
    return {k: v for k, v in tree_flatten(model.trainable_parameters())}


def _close(a, b, atol=1e-4):
    return all(mx.allclose(a[k], b[k], atol=atol).item() for k in a)


def test_rehearsal_step_gradient_with_checkpointing(tmp_path, capsys):
    """One SGD step (lr 1) on a rehearsal batch with gradient checkpointing equals the
    eager gradient of CE(stack off) + w * KL(stack on)."""
    weight = 0.5
    cls = _lm_class()
    ref = _stacked_lm(cls)
    anchors = mlx_anchor.record_teacher(ref, ANCHOR_ITEMS, batch_size=1)
    _add_lora(ref, lora_b_scale=0.3)           # student != teacher: non-zero KL gradient
    before = _params(ref)
    expected_grad = _reference_grads(ref, REH_ITEMS[1], anchors[0], weight)   # no checkpointing yet
    assert any(mx.abs(v).sum().item() > 0 for v in expected_grad.values())

    model = _stacked_lm(cls)
    _add_lora(model, lora_b_scale=0.3)
    assert _close(_params(model), before)
    mlx_rehearse.rehearsal_train(
        model, optim.SGD(learning_rate=1.0), CacheDataset(_DS([])), None,
        args=_args(tmp_path, iters=1, grad_checkpoint=True),
        rehearsal_dataset=CacheDataset(_DS([REH_ITEMS[1]])), anchors=anchors, weight=weight,
    )
    after = _params(model)
    expected = {k: before[k] - expected_grad[k] for k in before}
    assert _close(after, expected)

    # The layer class is now checkpointed: switching the stack inside a single
    # gradient call gives a different (wrong) gradient, which is why the loop
    # takes the CE and KL gradients in separate calls.
    naive = _reference_grads(ref, REH_ITEMS[1], anchors[0], weight, switch_inside=True)
    assert not _close(naive, expected_grad)


def test_rehearsal_train_model_installs_and_restores_loop(monkeypatch):
    import mlx_lm.lora as mlx_lora
    original = mlx_lora.train
    seen = {}

    def fake_train_model(args, model, train_set, valid_set=None):
        seen["train"] = mlx_lora.train
        seen["train_set"] = train_set

    monkeypatch.setattr(mlx_lora, "train_model", fake_train_model)
    monkeypatch.setattr(mlx_rehearse, "anchor_items", lambda recs, tok, n: ANCHOR_ITEMS)
    args = MagicMock(max_seq_length=32, batch_size=1)
    model = _stacked_lm(_lm_class())
    new_set, reh_set = _DS(NEW_ITEMS), _DS(REH_ITEMS)
    mlx_rehearse.rehearsal_train_model(args, model, None, new_set, reh_set, None,
                                       [RECORD], 4.0)
    fn = seen["train"]
    assert fn.func is mlx_rehearse.rehearsal_train
    assert fn.keywords["weight"] == 4.0 and len(fn.keywords["anchors"]) == 3
    assert len(fn.keywords["rehearsal_dataset"]) == 2
    assert seen["train_set"] is new_set
    assert mlx_lora.train is original

    # Weight 0 (or no anchor records): no teacher, no anchors.
    mlx_rehearse.rehearsal_train_model(args, model, None, new_set, reh_set, None, [RECORD], 0.0)
    assert seen["train"].keywords["anchors"] == []
    assert mlx_lora.train is original
