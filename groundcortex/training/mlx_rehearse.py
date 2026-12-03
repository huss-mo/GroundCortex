"""Standalone rehearsal for MLX training (GROUNDCORTEX_STACK_REHEARSE_STANDALONE).

With adapter stacking, a new LoRA is trained on top of frozen adapters. When an
experience the frozen stack already answers is trained again ("rehearsal"),
its cross-entropy starts near zero, so the new adapter learns little for it and
the knowledge is lost once the frozen adapter leaves the stack. Standalone
rehearsal computes the cross-entropy of rehearsal examples with the frozen
stack switched off, so the new adapter has to answer them by itself.

The training rows are split into two pools: rehearsal rows (training rows of
in-scope experiences a frozen stack member holds; see
``groundcortex.adapter_stack.rehearsal_experience_ids``) and new rows
(everything else, regularization included). The total number of steps is
unchanged. Every batch comes from one pool; the pool of each step follows a
fixed schedule proportional to the pool sizes (``pool_schedule``).

* Rehearsal step: cross-entropy with the frozen stack off.
* New step: cross-entropy with the frozen stack on (as without this setting).
* Stack anchoring (GROUNDCORTEX_STACK_ANCHOR_WEIGHT > 0), when on, adds
  ``w * KL(teacher || model)`` on every step, always computed with the frozen
  stack on (see ``groundcortex.training.mlx_anchor``).

Compilation. mlx-lm compiles the training step with ``mx.compile``; the
``FrozenLoRAStack.enabled`` attribute is plain Python state, read only while a
step is traced (on first use and on every retrace, e.g. a new sequence length).
Each mode therefore has its own compiled step, and the traced function itself
sets ``enabled`` before each forward pass (off for the rehearsal
cross-entropy, on for the new cross-entropy and for the KL term), so every
trace records the right state whatever the state was before it ran. The
cross-entropy and the KL gradients are taken in two separate
``value_and_grad`` calls, each run entirely under its own setting: with
gradient checkpointing the backward pass re-runs the forward pass, and a single
call that switched the stack mid-way would recompute the rehearsal forward
with the stack on. The summed gradient equals the gradient of
``CE + w * KL``.

Each step prints ``Step N [rehearsal|new]: CE y[, KL x]``; every report line
prints the mean cross-entropy of rehearsal and of new batches separately.

Nothing in this module is imported when the setting is off.
"""
from __future__ import annotations

import time
from functools import partial

from groundcortex.training.mlx_anchor import anchor_items, anchor_kl, record_teacher


def pool_schedule(n_new: int, n_rehearsal: int, iters: int) -> list[bool]:
    """Which steps (1..iters) draw a rehearsal batch (True) or a new batch (False).

    Deterministic and proportional to the pool sizes: step i is a rehearsal
    step when ``floor(i * r / N)`` increases at i (r rehearsal rows, N rows in
    total), so the first i steps hold ``floor(i * r / N)`` rehearsal steps,
    spread evenly over the run.
    """
    total = n_new + n_rehearsal
    if n_new < 0 or n_rehearsal < 0 or total == 0:
        raise ValueError("pool_schedule needs at least one row")
    return [(i * n_rehearsal) // total > ((i - 1) * n_rehearsal) // total
            for i in range(1, iters + 1)]


class _Cycled:
    """A dataset repeated cyclically up to ``n`` items (pools smaller than a batch)."""

    def __init__(self, data, n: int) -> None:
        self._data = data
        self._n = max(len(data), n)

    def __len__(self) -> int:
        return self._n

    def __getitem__(self, i: int):
        return self._data[i % len(self._data)]


def rehearsal_train(
    model,
    optimizer,
    train_dataset,
    val_dataset=None,
    args=None,
    training_callback=None,
    *,
    rehearsal_dataset,
    anchors: list[tuple] | None = None,
    weight: float = 0.0,
    **_unused,
):
    """mlx-lm's training loop (single device) with a rehearsal pool.

    ``train_dataset`` is the new pool (frozen stack on), ``rehearsal_dataset``
    the rehearsal pool (frozen stack off for the cross-entropy). ``anchors``
    (from ``record_teacher``) and ``weight`` add the stack-anchor term; no
    anchors = no KL term. Same batching, gradient accumulation, reporting and
    saving as ``mlx_lm.tuner.trainer.train``; validation is not run.
    """
    import mlx.core as mx
    import mlx.nn as nn
    from mlx.utils import tree_flatten, tree_map
    from mlx_lm.tuner import trainer as T
    from pathlib import Path

    from groundcortex.inference.mlx_stack import iter_stack_layers

    stack_layers = list(iter_stack_layers(model))
    if not stack_layers:
        raise ValueError("Standalone rehearsal needs a frozen adapter stack")
    n_new, n_reh = len(train_dataset), len(rehearsal_dataset)
    if n_reh == 0:
        raise ValueError("Standalone rehearsal needs at least one rehearsal example")
    anchors = list(anchors or [])
    weight = float(weight) if anchors else 0.0

    if mx.metal.is_available():
        mx.set_wired_limit(mx.device_info()["max_recommended_working_set_size"])
    print(f"Starting training..., iters: {args.iters}")
    schedule = pool_schedule(n_new, n_reh, args.iters)
    print(f"Standalone rehearsal: {n_reh} rehearsal example(s) trained with the frozen "
          f"stack off, {n_new} new example(s) with it on; {sum(schedule)} of "
          f"{args.iters} step(s) are rehearsal batches", flush=True)
    if anchors:
        n_anchor = sum(int(a[0].shape[0]) for a in anchors)
        n_tok = sum(int(a[2].sum().item()) for a in anchors)
        print(f"Stack anchoring: weight {weight:g}, {n_anchor} anchor example(s), "
              f"{n_tok} answer tokens, {len(anchors)} anchor batch(es) cycled one per step",
              flush=True)

    if args.grad_checkpoint:
        T.grad_checkpoint(model.layers[0])

    def set_stack(enabled: bool) -> None:
        for layer in stack_layers:
            layer.enabled = enabled

    def ce_loss(model, batch, lengths):
        return T.default_loss(model, batch, lengths)

    def kl_loss(model, a_inputs, a_pos, a_mask, a_logp):
        return anchor_kl(model, a_inputs, a_pos, a_mask, a_logp)

    ce_value_and_grad = nn.value_and_grad(model, ce_loss)
    kl_value_and_grad = nn.value_and_grad(model, kl_loss)

    grad_accum_steps = args.grad_accumulation_steps
    if grad_accum_steps < 1:
        raise ValueError("grad_accumulation_steps must be at least 1")

    state = [model.state, optimizer.state, mx.random.state]

    def make_step(stack_on_for_ce: bool):
        # One compiled function per mode. The stack setting is applied inside
        # the traced function, so every (re)trace records it explicitly.
        @partial(mx.compile, inputs=state, outputs=state)
        def step(batch, lengths, anchor, prev_grad, do_update):
            set_stack(stack_on_for_ce)
            try:
                (ce, toks), grad = ce_value_and_grad(model, batch, lengths)
            finally:
                set_stack(True)
            kl = None
            if anchor is not None:
                kl, kl_grad = kl_value_and_grad(model, *anchor)      # stack on
                grad = tree_map(lambda g, k: g + weight * k, grad, kl_grad)
            if prev_grad is not None:
                grad = tree_map(lambda x, y: x + y, grad, prev_grad)
            if do_update:
                if grad_accum_steps > 1:
                    grad = tree_map(lambda x: x / grad_accum_steps, grad)
                optimizer.update(model, grad)
                grad = None
            # Without anchors no KL output: a constant array created inside the
            # compiled function and returned from it fails to compile on some models.
            if kl is None:
                return ce, toks, grad
            return ce, toks, grad, kl

        return step

    step_new = make_step(True)
    step_rehearsal = make_step(False)

    def batches(dataset):
        if len(dataset) == 0:
            return None
        if len(dataset) < args.batch_size:
            dataset = _Cycled(dataset, args.batch_size)
        return T.iterate_batches(
            dataset=dataset, batch_size=args.batch_size,
            max_seq_length=args.max_seq_length, loop=True,
        )

    if n_reh < args.batch_size or 0 < n_new < args.batch_size:
        print(f"Standalone rehearsal: a pool smaller than the batch size "
              f"({args.batch_size}) is repeated to fill its batches", flush=True)
    new_batches = batches(train_dataset)
    rehearsal_batches = batches(rehearsal_dataset)

    model.train()
    sums = {True: 0.0, False: 0.0}      # CE sum per pool (True = rehearsal)
    counts = {True: 0, False: 0}
    kl_sum = 0.0
    n_tokens = 0
    steps = 0
    trained_tokens = 0
    train_time = 0.0
    grad_accum = None

    for it in range(1, args.iters + 1):
        rehearse = schedule[it - 1]
        batch, lengths = next(rehearsal_batches if rehearse else new_batches)
        anchor = tuple(anchors[(it - 1) % len(anchors)]) if anchors else None
        tic = time.perf_counter()
        out = (step_rehearsal if rehearse else step_new)(
            batch, lengths, anchor, grad_accum, it % grad_accum_steps == 0,
        )
        ce, toks, grad_accum = out[:3]
        kl = out[3] if anchors else None
        mx.eval(state, ce, toks, grad_accum, *([kl] if kl is not None else []))
        T._clear_cache(args.clear_cache_threshold)
        train_time += time.perf_counter() - tic

        ce_v = ce.item()
        kl_v = kl.item() if kl is not None else 0.0
        sums[rehearse] += ce_v
        counts[rehearse] += 1
        kl_sum += kl_v
        n_tokens += toks.item()
        steps += 1
        pool = "rehearsal" if rehearse else "new"
        line = f"Step {it} [{pool}]: CE {ce_v:.4f}"
        if anchors:
            line += f", KL {kl_v:.6f}"
        print(line, flush=True)

        if it % args.steps_per_report == 0 or it == args.iters:
            train_loss = (sums[True] + sums[False]) / steps
            reh_ce = sums[True] / counts[True] if counts[True] else None
            new_ce = sums[False] / counts[False] if counts[False] else None
            anchor_kl_avg = kl_sum / steps
            learning_rate = optimizer.learning_rate.item()
            it_sec = args.steps_per_report / train_time
            tokens_sec = float(n_tokens) / train_time
            trained_tokens += n_tokens
            peak_mem = mx.get_peak_memory() / 1e9

            def fmt(v):
                return "n/a" if v is None else f"{v:.3f}"

            report = (f"Iter {it}: Train loss {train_loss:.3f}, "
                      f"Rehearsal CE {fmt(reh_ce)} ({counts[True]} batch(es)), "
                      f"New CE {fmt(new_ce)} ({counts[False]} batch(es)), ")
            if anchors:
                report += (f"Anchor KL {anchor_kl_avg:.5f}, "
                           f"Total loss {train_loss + weight * anchor_kl_avg:.3f}, ")
            report += (f"Learning Rate {learning_rate:.3e}, "
                       f"It/sec {it_sec:.3f}, "
                       f"Tokens/sec {tokens_sec:.3f}, "
                       f"Trained Tokens {trained_tokens}, "
                       f"Peak mem {peak_mem:.3f} GB")
            print(report, flush=True)
            if training_callback is not None:
                info = {
                    "iteration": it,
                    "train_loss": train_loss,
                    "rehearsal_ce": reh_ce,
                    "new_ce": new_ce,
                    "learning_rate": learning_rate,
                    "iterations_per_second": it_sec,
                    "tokens_per_second": tokens_sec,
                    "trained_tokens": trained_tokens,
                    "peak_memory": peak_mem,
                }
                if anchors:
                    info["anchor_kl"] = anchor_kl_avg
                training_callback.on_train_loss_report(info)
            sums = {True: 0.0, False: 0.0}
            counts = {True: 0, False: 0}
            kl_sum = 0.0
            n_tokens = 0
            steps = 0
            train_time = 0.0

        if it % args.steps_per_save == 0:
            adapter_weights = dict(tree_flatten(model.trainable_parameters()))
            mx.save_safetensors(str(args.adapter_file), adapter_weights)
            checkpoint = Path(args.adapter_file).parent / f"{it:07d}_adapters.safetensors"
            mx.save_safetensors(str(checkpoint), adapter_weights)
            print(f"Iter {it}: Saved adapter weights to {args.adapter_file} and {checkpoint}.")

    set_stack(True)
    adapter_weights = dict(tree_flatten(model.trainable_parameters()))
    mx.save_safetensors(str(args.adapter_file), adapter_weights)
    print(f"Saved final weights to {args.adapter_file}.")


def rehearsal_train_model(args, model, tokenizer, train_set, rehearsal_set, valid_set,
                          anchor_records: list[dict], weight: float) -> None:
    """Run mlx-lm's train_model with the rehearsal loop installed.

    ``model`` must be base + frozen stack, before mlx-lm adds the trainable
    LoRA (train_model does that). ``train_set`` is the new pool,
    ``rehearsal_set`` the rehearsal pool (ChatDatasets). With anchor records
    and a weight > 0 the stack-anchor teacher is recorded first, exactly as
    ``mlx_anchor.anchored_train_model`` does.
    """
    import mlx_lm.lora as mlx_lora
    from mlx_lm.tuner.datasets import CacheDataset

    anchors: list[tuple] = []
    if anchor_records and weight > 0:
        t0 = time.perf_counter()
        items = anchor_items(anchor_records, tokenizer, args.max_seq_length)
        if items:
            anchors = record_teacher(model, items, args.batch_size)
            print(f"Stack anchoring: teacher recorded for {len(items)} example(s) "
                  f"in {time.perf_counter() - t0:.1f}s", flush=True)
        else:
            print("Stack anchoring: no anchor answer tokens; training without anchors",
                  flush=True)

    if not hasattr(mlx_lora, "train"):
        raise RuntimeError("Installed mlx-lm has no mlx_lm.lora.train; standalone "
                           "rehearsal is not supported with this version.")
    original = mlx_lora.train
    mlx_lora.train = partial(
        rehearsal_train, rehearsal_dataset=CacheDataset(rehearsal_set),
        anchors=anchors, weight=weight,
    )
    try:
        mlx_lora.train_model(args, model, train_set, valid_set=valid_set)
    finally:
        mlx_lora.train = original
