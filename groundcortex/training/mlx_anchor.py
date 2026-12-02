"""Stack anchoring for MLX training (GROUNDCORTEX_STACK_ANCHOR_WEIGHT > 0).

With adapter stacking, a new LoRA is trained on top of frozen adapters. Stack
anchoring keeps the new adapter from overriding what the frozen adapters hold:

1. Before training, with the model equal to base + frozen stack (the trainable
   LoRA does not exist yet, so it contributes nothing), the "teacher" token
   distributions are recorded once on the anchor examples' answer tokens.
   Anchor examples are one training Q&A per experience held by a frozen stack
   member and not in the current training scope (see
   ``groundcortex.adapter_stack.anchor_examples``).
2. Every training step then minimises

       loss = cross-entropy(training batch) + w * KL(teacher || model)

   where the KL is averaged over the answer tokens of one anchor batch.
   Anchor batches have the training batch size and are used in a fixed
   cycle, one per step (step i uses anchor batch i mod n_batches).

The training loop is mlx-lm's ``tuner.trainer.train`` with the anchor term
added; it is installed for the duration of one ``mlx_lm.lora.train_model``
call, inside the training subprocess. Each step prints
``Anchor step N: KL x, CE y`` and every report line prints
``Iter N: Train loss <CE>, Anchor KL <KL>, Total loss <CE + w*KL>, ...``
(window averages, like mlx-lm's train loss).

Nothing in this module is imported when the weight is 0 or there is no stack.
"""
from __future__ import annotations

import time
from functools import partial


def anchor_items(records: list[dict], tokenizer, max_seq_length: int) -> list[tuple[list[int], list[int]]]:
    """Tokenize anchor records as training does; return (tokens, answer positions).

    Positions are input indices whose next-token prediction is an answer token:
    with ``offset`` prompt tokens, answer tokens are ``tokens[offset:]`` and are
    predicted at input positions ``offset-1 .. len(tokens)-2``. Sequences are
    truncated to ``max_seq_length`` like training batches. Records without any
    answer token left are dropped.
    """
    from mlx_lm.tuner.datasets import ChatDataset

    ds = ChatDataset(records, tokenizer, mask_prompt=True)
    items = []
    for i in range(len(ds)):
        tokens, offset = ds.process(ds[i])
        tokens = list(tokens)[:max_seq_length]
        pos = list(range(max(int(offset), 1) - 1, len(tokens) - 1))
        if pos:
            items.append((tokens, pos))
    return items


def answer_logprobs(model, inputs, pos):
    """Log-probabilities (float32) of the model at the given input positions: [B, A, V]."""
    import mlx.core as mx

    logits = model(inputs)
    rows = mx.arange(inputs.shape[0])[:, None]
    sel = logits[rows, pos].astype(mx.float32)
    return sel - mx.logsumexp(sel, axis=-1, keepdims=True)


def anchor_kl(model, a_inputs, a_pos, a_mask, a_logp):
    """Mean over answer tokens of KL(teacher || model), teacher given as log-probs."""
    import mlx.core as mx

    logq = answer_logprobs(model, a_inputs, a_pos)
    kl = (mx.exp(a_logp) * (a_logp - logq)).sum(axis=-1)
    return (kl * a_mask).sum() / mx.maximum(a_mask.sum(), 1.0)


def record_teacher(model, items, batch_size: int) -> list[tuple]:
    """Batch the anchor items and record the model's answer log-probs once.

    Returns [(inputs, positions, mask, teacher_logprobs), ...] as mx arrays.
    Call with the model as base + frozen stack only.
    """
    import mlx.core as mx
    import numpy as np

    model.eval()
    batches = []
    for s in range(0, len(items), batch_size):
        chunk = items[s:s + batch_size]
        t_len = max(len(t) for t, _ in chunk) - 1
        a_len = max(len(p) for _, p in chunk)
        inp = np.zeros((len(chunk), t_len), np.int32)
        pos = np.zeros((len(chunk), a_len), np.int32)
        mask = np.zeros((len(chunk), a_len), np.float32)
        for j, (tokens, p) in enumerate(chunk):
            inp[j, :len(tokens) - 1] = tokens[:-1]
            pos[j, :len(p)] = p
            mask[j, :len(p)] = 1.0
        inp, pos, mask = mx.array(inp), mx.array(pos), mx.array(mask)
        logp = mx.stop_gradient(answer_logprobs(model, inp, pos))
        mx.eval(logp)
        batches.append((inp, pos, mask, logp))
    return batches


def anchored_train(
    model,
    optimizer,
    train_dataset,
    val_dataset=None,
    args=None,
    training_callback=None,
    *,
    anchors: list[tuple],
    weight: float,
    **_unused,
):
    """mlx-lm's training loop (single device) with the stack-anchor term.

    Same batching, gradient accumulation, compilation, reporting and saving as
    ``mlx_lm.tuner.trainer.train``; validation is not run (GroundCortex trains
    with an empty validation set).
    """
    import mlx.core as mx
    import mlx.nn as nn
    from mlx.utils import tree_flatten, tree_map
    from mlx_lm.tuner import trainer as T
    from pathlib import Path

    if not anchors:
        raise ValueError("anchored_train needs at least one anchor batch")
    if mx.metal.is_available():
        mx.set_wired_limit(mx.device_info()["max_recommended_working_set_size"])
    print(f"Starting training..., iters: {args.iters}")
    n_anchor = sum(int(a[0].shape[0]) for a in anchors)
    n_tok = sum(int(a[2].sum().item()) for a in anchors)
    print(f"Stack anchoring: weight {weight:g}, {n_anchor} anchor example(s), "
          f"{n_tok} answer tokens, {len(anchors)} anchor batch(es) cycled one per step",
          flush=True)

    if args.grad_checkpoint:
        T.grad_checkpoint(model.layers[0])

    def loss_fn(model, batch, lengths, a_inputs, a_pos, a_mask, a_logp):
        ce, ntoks = T.default_loss(model, batch, lengths)
        kl = anchor_kl(model, a_inputs, a_pos, a_mask, a_logp)
        return ce + weight * kl, ntoks, ce, kl

    loss_value_and_grad = nn.value_and_grad(model, loss_fn)

    grad_accum_steps = args.grad_accumulation_steps
    if grad_accum_steps < 1:
        raise ValueError("grad_accumulation_steps must be at least 1")

    state = [model.state, optimizer.state, mx.random.state]

    @partial(mx.compile, inputs=state, outputs=state)
    def step(batch, lengths, a_inputs, a_pos, a_mask, a_logp, prev_grad, do_update):
        (_, toks, ce, kl), grad = loss_value_and_grad(
            model, batch, lengths, a_inputs, a_pos, a_mask, a_logp)
        if prev_grad is not None:
            grad = tree_map(lambda x, y: x + y, grad, prev_grad)
        if do_update:
            if grad_accum_steps > 1:
                grad = tree_map(lambda x: x / grad_accum_steps, grad)
            optimizer.update(model, grad)
            grad = None
        return ce, kl, toks, grad

    model.train()
    ce_sum = kl_sum = 0.0
    n_tokens = 0
    steps = 0
    trained_tokens = 0
    train_time = 0.0
    grad_accum = None

    for it, (batch, lengths) in zip(
        range(1, args.iters + 1),
        T.iterate_batches(
            dataset=train_dataset,
            batch_size=args.batch_size,
            max_seq_length=args.max_seq_length,
            loop=True,
        ),
    ):
        tic = time.perf_counter()
        a_inputs, a_pos, a_mask, a_logp = anchors[(it - 1) % len(anchors)]
        ce, kl, toks, grad_accum = step(
            batch, lengths, a_inputs, a_pos, a_mask, a_logp,
            grad_accum, it % grad_accum_steps == 0,
        )
        mx.eval(state, ce, kl, toks, grad_accum)
        T._clear_cache(args.clear_cache_threshold)
        train_time += time.perf_counter() - tic

        ce_v, kl_v = ce.item(), kl.item()
        ce_sum += ce_v
        kl_sum += kl_v
        n_tokens += toks.item()
        steps += 1
        print(f"Anchor step {it}: KL {kl_v:.6f}, CE {ce_v:.4f}", flush=True)

        if it % args.steps_per_report == 0 or it == args.iters:
            train_loss = ce_sum / steps
            anchor_kl_avg = kl_sum / steps
            learning_rate = optimizer.learning_rate.item()
            it_sec = args.steps_per_report / train_time
            tokens_sec = float(n_tokens) / train_time
            trained_tokens += n_tokens
            peak_mem = mx.get_peak_memory() / 1e9
            print(
                f"Iter {it}: Train loss {train_loss:.3f}, "
                f"Anchor KL {anchor_kl_avg:.5f}, "
                f"Total loss {train_loss + weight * anchor_kl_avg:.3f}, "
                f"Learning Rate {learning_rate:.3e}, "
                f"It/sec {it_sec:.3f}, "
                f"Tokens/sec {tokens_sec:.3f}, "
                f"Trained Tokens {trained_tokens}, "
                f"Peak mem {peak_mem:.3f} GB",
                flush=True,
            )
            if training_callback is not None:
                training_callback.on_train_loss_report({
                    "iteration": it,
                    "train_loss": train_loss,
                    "anchor_kl": anchor_kl_avg,
                    "learning_rate": learning_rate,
                    "iterations_per_second": it_sec,
                    "tokens_per_second": tokens_sec,
                    "trained_tokens": trained_tokens,
                    "peak_memory": peak_mem,
                })
            ce_sum = kl_sum = 0.0
            n_tokens = 0
            steps = 0
            train_time = 0.0

        if it % args.steps_per_save == 0:
            adapter_weights = dict(tree_flatten(model.trainable_parameters()))
            mx.save_safetensors(str(args.adapter_file), adapter_weights)
            checkpoint = Path(args.adapter_file).parent / f"{it:07d}_adapters.safetensors"
            mx.save_safetensors(str(checkpoint), adapter_weights)
            print(f"Iter {it}: Saved adapter weights to {args.adapter_file} and {checkpoint}.")

    adapter_weights = dict(tree_flatten(model.trainable_parameters()))
    mx.save_safetensors(str(args.adapter_file), adapter_weights)
    print(f"Saved final weights to {args.adapter_file}.")


def anchored_train_model(args, model, tokenizer, train_set, valid_set,
                         anchor_records: list[dict], weight: float) -> None:
    """Record the teacher, then run mlx-lm's train_model with the anchored loop.

    ``model`` must be base + frozen stack, before mlx-lm adds the trainable
    LoRA (train_model does that), so the teacher is exactly the frozen stack.
    """
    import mlx_lm.lora as mlx_lora

    t0 = time.perf_counter()
    items = anchor_items(anchor_records, tokenizer, args.max_seq_length)
    if not items:
        print("Stack anchoring: no anchor answer tokens; training without anchors", flush=True)
        mlx_lora.train_model(args, model, train_set, valid_set=valid_set)
        return
    anchors = record_teacher(model, items, args.batch_size)
    print(f"Stack anchoring: teacher recorded for {len(items)} example(s) "
          f"in {time.perf_counter() - t0:.1f}s", flush=True)

    if not hasattr(mlx_lora, "train"):
        raise RuntimeError("Installed mlx-lm has no mlx_lm.lora.train; stack anchoring "
                           "is not supported with this version.")
    original = mlx_lora.train
    mlx_lora.train = partial(anchored_train, anchors=anchors, weight=weight)
    try:
        mlx_lora.train_model(args, model, train_set, valid_set=valid_set)
    finally:
        mlx_lora.train = original
