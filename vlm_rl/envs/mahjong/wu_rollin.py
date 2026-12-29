"""One-hand, deviating-seat roll-ins. No new games, PPO paths or predictor targets."""

from itertools import chain

import numpy as np
import torch

from . import wu_fast
from .wu_rollout import WIDTH, Bank, Capture


def eligible(arm, seat, turn, choices, group, models):
    # Only real actor calls. Forced transitions, draft previews and the
    # imposed first action never enter this group.
    return (arm > 0) & (seat == turn) & (choices > 1) & (group < models)


def centered(pay, widths, repeats):
    """Leave out this trial, conditioning the baseline on the SAME first action.

    Layout is root, trial, arm. Each trial has independent wall and policy
    streams. Never reward every later move just because a different opening
    move was bad. This quantity is used by the actor alone.
    """
    if repeats < 2:
        raise ValueError("roll-ins need repeated independent trials")
    # Segment by root and arm, even for different legal action counts.
    widths = pay.new_tensor(widths, dtype=torch.long)
    starts = widths.cumsum(0) - widths
    idx = torch.arange(len(pay), device=pay.device)
    group = torch.bucketize(idx, starts[1:] * repeats, right=True)
    width = widths[group]
    pos = idx - starts[group] * repeats
    base = idx - (pos // width) * width
    # Fixed reduction order, including on CUDA.
    total = pay[base]
    for k in range(1, repeats):
        total = total + pay[base + k * width]
    return (pay * repeats - total) / (repeats - 1)


class Archive:
    def __init__(self, *, ipc=False):
        self.capture = Capture(ipc=ipc)
        self.rows = []
        self.results = []
        self.n = 0

    def save(self, inputs, take):
        # All gathers and narrowing are on the table device. Only batch
        # dimensions from the usual schedule report are needed in Python.
        selected = tuple(x.index_select(0, take) for x in inputs)
        packet, layout = self.capture.pack(selected)
        dims = [0] * 5
        for i, j in WIDTH.items():
            dims[j] = max(dims[j], inputs[i].size(1))
        rows = np.empty((len(take), 7), dtype=np.int64)
        rows[:, 0] = self.capture.offset + np.arange(len(take)) * packet.size(1)
        rows[:, 1] = layout
        rows[:, 2:] = dims
        self.rows.append(rows)
        self.capture.blocks.append(packet.flatten())
        self.capture.offset += packet.numel()
        offset = self.n
        self.n += len(take)
        return offset

    def finish(self):
        if not self.n:
            return None
        c = self.capture
        if c.overflow:
            torch._assert_async(~torch.stack(c.overflow).any(), "roll-in overflow")
        frozen = torch.cat([x for _, x in sorted(self.results, key=lambda row: row[0])])
        if len(frozen) != self.n:
            raise RuntimeError("unfinished WU roll-in")
        bank = Bank(
            c.finish_packets(),
            np.concatenate(self.rows),
            np.asarray(c.layouts, dtype=np.int64),
            c.schema,
            frozen=frozen,
        )
        c.overflow.clear()
        self.results.clear()
        self.rows.clear()
        return bank


class Wave:
    def __init__(self, archive, active, device):
        self.archive = archive
        self.arms = torch.tensor([a for _, _, a, *_ in active]).to(
            device, non_blocking=True
        )
        self.parts = []

    def pack(self, inputs, actions, lp, take, index):
        offset = self.archive.save(inputs, take)
        selected = actions.index_select(0, take)
        logp = lp.gather(1, actions[:, None]).flatten().index_select(0, take)
        return offset, index, selected, logp

    def record(self, inputs, actions, lp, take, index):
        self.parts.append(self.pack(inputs, actions, lp, take, index))

    def settle(self, pay, widths, repeats):
        if not self.parts:
            return
        adv = centered(pay, widths, repeats)
        ids = torch.cat([x[1] for x in self.parts])
        record = torch.stack(
            (
                torch.cat([x[2] for x in self.parts]),
                torch.cat([x[3] for x in self.parts]),
                adv.index_select(0, ids),
            ),
            1,
        ).float()
        parts = record.split([len(x[1]) for x in self.parts])
        self.archive.results.extend(
            (x[0], p) for x, p in zip(self.parts, parts, strict=True)
        )
        self.parts.clear()


def banks(plan):
    return (
        [
            s.bank.rollin
            for s in plan.shards
            if getattr(s.bank, "rollin", None) is not None
        ]
        if plan
        else []
    )


def rms(plan, device):
    """One scale across all learner GPUs, including shards with no suffixes."""
    extra = banks(plan)
    if not extra:
        return None
    total = sum(
        b.frozen[:, 2].float().square().sum().to(device, non_blocking=True)
        for b in extra
    )
    return (total / sum(len(b.rows) for b in extra)).sqrt().clamp_min(1.0)


def learner(plan, device, forward, scale=None):
    """Same device packing as normal play, without labels for critic or predictors."""
    from .wu_minibatch import DeviceBatches

    extra = banks(plan)
    if not extra:
        return None
    data = DeviceBatches([], device, labels=False, banks=extra, forward=forward)
    a, old, delta = torch.cat(
        [b.frozen.to(device, non_blocking=True) for b in extra]
    ).unbind(1)
    # Preserve zero credit for ties. Keep units comparable across point and GRP rewards.
    adv = delta / (scale if scale is not None else rms(plan, device))
    return data, a.long(), old, adv


def updates(source, n, size, microbatch):
    # One additional actor pass per logical batch, further split only when
    # necessary. Normal optimizer boundaries, trace order and LR stay intact.
    plan, *_ = source
    limit = (n + size - 1) // size
    counts = []
    sizes = []
    used = 0
    for i in range(limit):
        start = len(sizes)
        stop = (i + 1) * plan.n // limit
        while used < stop:
            rows = min(stop - used, microbatch or size)
            sizes.append(rows)
            used += rows
        counts.append(len(sizes) - start)
    # The clipped actor objective and its derivative are zero on ties.
    # Keep these examples in the archive, normalization and diagnostic counts.
    compact = (
        wu_fast.enabled("SKIP_TIES")
        and len(plan.shards) == 1
        and not plan.replica_devices
        and plan.shards[0].rows.device == source[-1].device
    )
    stream = plan.batches(sizes, nonzero=source[-1] != 0 if compact else None)
    for count in counts:
        for _ in range(count):
            item = next(stream)
            if item is not None:
                ids, batch, _ = item
                yield ids, batch
        yield None


def take_joint(stream, limit):
    """Share a single small roll-in pass or leave this optimizer step intact."""
    item = next(stream)
    if item is None:
        return None, (), None
    if len(item[1]) != 21:
        return None, chain((item,), stream), "unsupported"
    if len(item[0]) > limit:
        return None, chain((item,), stream), "limit"
    other = next(stream)
    if other is not None:
        return None, chain((item, other), stream), "split"
    return item, (), None


def clipped_sum(logits, source, idx, clip):
    _, actions, old, adv = source
    logp = logits.float().log_softmax(-1).gather(1, actions[idx, None]).flatten()
    ratio = (logp - old[idx]).exp()
    weights = adv[idx]
    return -torch.minimum(
        ratio * weights, ratio.clamp(1 - clip, 1 + clip) * weights
    ).sum()


def accumulate(stream, source, actor, clip, scale, *, reason="disabled"):
    _, _, old, _ = source
    total = old.new_zeros(())
    options = {}
    if (
        getattr(actor, "canonical_suits", False)
        and not actor.actor_seat_latent
        and actor.central is not None
        and actor.independent_hand
        and wu_fast.enabled("ROLLIN_NO_READER_GRAD")
    ):
        options["_wu_rollin"] = True
    for item in stream:
        if item is None:
            break
        idx, batch = item
        wu_fast.separate_rollin(len(idx), reason, frozen_reader=bool(options))
        logits = actor(batch, actor_only=True, **options)[0]
        loss = clipped_sum(logits, source, idx, clip)
        (loss * scale).backward()
        total += loss.detach()
    return total
