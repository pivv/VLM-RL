"""Batch ready WU decisions across independently scheduled tables.

A branch may have its own roll-in archive. Only network calls are shared.
Each dispatch owns its own RNG, native transition, labels and action width.
"""

import os
from collections import defaultdict
from dataclasses import dataclass

import torch
from torch.nn.functional import pad
from torch.utils._pytree import tree_map

from experiments import mahjong_wu_graph as accel
from vlm_rl.envs.mahjong import latency
from vlm_rl.envs.mahjong.wu_rollout import WIDTH


@dataclass
class Request:
    model: object
    builder: object
    dispatch: object
    live: bool = False
    forecast: object = False
    obs: object = None
    rolling: object = None
    draft: bool = False


@dataclass
class Pending:
    steps: int
    requests: list
    # Includes lanes doing a preview, even though their table has not stepped.
    live: int | None = None


def combine(batches):
    if len(batches) == 1:
        return batches[0]
    output = []
    for j, fields in enumerate(zip(*batches, strict=True)):
        if j in WIDTH:
            n = max(x.size(1) for x in fields)
            fields = [
                pad(x, (0, 0) * (x.ndim - 2) + (0, n - x.size(1)))
                if x.size(1) < n
                else x
                for x in fields
            ]
        output.append(torch.cat(fields))
    return tuple(output)


def training_forward(forward, inputs, rollin, **kwargs):
    """VRPO DDP. The actor sees both groups, only live rows have oracle hands."""
    n, width = inputs[2].shape[:2]
    combined = (*combine((inputs[:-1], rollin)), inputs[-1])
    logits, value, *heads, q = forward(combined, _wu_critic_rows=n, **kwargs)
    # Restrict every supervised head (including nested forecast tuples) to
    # the live prefix. Each actor loss retains its own original action mask.
    heads = tree_map(lambda x: x[:n] if torch.is_tensor(x) else x, heads)
    return (
        (logits[:n, :width], value, *heads, q[:, :width]),
        logits[n:, : rollin[2].size(1)],
    )


@latency.timed("inference")
def main_group(requests):
    """At most one live learner batch. Only return its own auxiliary heads."""
    jobs = sorted(requests, key=lambda j: not j.live)
    active = jobs[0]
    model = active.model
    chunks = [
        j.builder.preview_inputs() if j.draft else model._inputs(j.obs) for j in jobs
    ]
    batch = combine(chunks)
    drafts = any(j.draft for j in jobs)
    forecast = active.forecast
    central = getattr(active.dispatch, "central", False) and active.live
    practice = getattr(active.dispatch, "practice", False) and active.live
    critic_flags = {}
    if central or practice:
        from vlm_rl.envs.mahjong import vrpo

        other = vrpo.hands(active.dispatch, model.oracle_forecast)
        chunks[0] = (*chunks[0], other)
        # Other rows are actor-only PRISM and previews. No hidden data.
        extra = len(batch[0]) - len(other)
        prefix = extra and accel.enabled("LIVE_CRITIC") and not accel.enabled("GRAPH")
        if prefix:
            critic_flags["_wu_critic_rows"] = len(other)
            accel.count("critic_rows_skipped", extra)
        elif extra:
            other = pad(other, (0, 0, 0, 0, 0, extra))
        accel.count("critic_rows", len(other))
        batch = (*batch, other)
    output = accel.forward(
        model,
        batch,
        actor_only=not active.live,
        return_discard_risks=drafts,
        _wu_preview=drafts,
        forecast_predictions=bool(forecast),
        predictions=forecast in ("risk", "defense"),
        action_values=central or forecast == "defense",
        vector_q=central,
        **critic_flags,
        **({"practice": True} if practice else {}),
    )
    if drafts:
        risks = output[2]
        output = (*output[:2], *output[3:])
    start = 0
    for job, inputs in zip(jobs, chunks, strict=True):
        end = start + len(inputs[0])
        logits = output[0][start:end, : inputs[2].size(1)].contiguous()
        if job.draft:
            picks = risks[start:end]
            job.rolling.save(job, picks.float().contiguous())
        elif job.live:
            if start:
                raise ValueError("multiple live batches for one frozen policy")
            # Forecast fields are indexed only at the selected action. Q is
            # combined with the original legal mask, so trim its width too.
            heads = tree_map(
                lambda x, end=end: x[:end] if torch.is_tensor(x) else x, output[1:]
            )
            if central or forecast == "defense":
                heads = (*heads[:-1], heads[-1][:, : logits.size(1)].contiguous())
            job.dispatch.prepared_obs = job.obs
            job.dispatch.prepared_forward = inputs, (logits, *heads)
        else:
            job.dispatch.joint_logits = logits
            pool = getattr(job.dispatch, "branch_pool", None) or getattr(
                job.dispatch, "pool", None
            )
            if (
                getattr(job.dispatch, "rollin", None) is not None
                or getattr(pool, "trials", None) is not None
            ):
                job.dispatch.rollin_inputs = inputs
        start = end


@latency.timed("preview")
def preview_group(requests, timer):
    """Resolve greedy follow-ups together, before any parent can sample."""
    model = requests[0].model
    chunks = [j.builder.preview_inputs() for j in requests]
    batch = combine(chunks)
    prepared = timer.stamp(batch[0]) if timer else None
    _, _, picks = model(
        batch, actor_only=True, return_discard_risks=True, _wu_preview=True
    )
    picks = picks.float().contiguous()
    return prepared, picks.split([len(c[0]) for c in chunks])


def _pack(jobs, field, cap, live_cap, pack):
    bins = []
    for job in jobs:
        size = field(job)
        for pos in range(0 if pack else max(0, len(bins) - 1), len(bins)):
            rows, group = bins[pos]
            ceiling = live_cap if live_cap and (job.live or group[0].live) else cap
            if rows + size <= ceiling:
                group.append(job)
                bins[pos] = rows + size, group
                break
        else:
            bins.append((size, [job]))
    return bins


def _widths(job, preview):
    # Builder already received the dispatch dimensions in the schedule
    # report. Never wait on the device to choose a grouping.
    if preview or job.draft:
        routing = getattr(job.builder, "routing", None)
        if routing is None:
            return None
        actions, quotes, options, draws, history = routing[0][5:10]
    else:
        inputs = getattr(job.obs, "linked_inputs", None)
        if inputs is None or len(inputs) < 18:
            return None
        actions, quotes, options, draws, history = (
            inputs[i].size(1) for i in (2, 7, 16, 17, 1)
        )
    return history, draws, quotes, options, actions


def _work(bins, widths):
    """Padded slots per axis, including the action by quote mask."""
    work = []
    for rows, group in bins:
        columns = zip(*(widths[id(job)] for job in group), strict=True)
        dims = tuple(map(max, columns))
        work.append(tuple(rows * n for n in (*dims, dims[2] * dims[4], 1)))
    return tuple((sum(axis), max(axis)) for axis in zip(*work, strict=True))


def bounded(jobs, field, cap=1024, live_cap=None, *, preview=False):
    """Fill gaps beside live tables without splitting or delaying any job."""
    pack = os.getenv("WU_PRISM_OVERLAP", "1") != "0"
    bins = _pack(jobs, field, cap, live_cap, pack)
    if (
        pack
        and 1 < len(bins) < len(jobs)
        and accel.enabled("SHAPE_PACK")
        and not accel.enabled("GRAPH")
        and all(isinstance(j, Request) for j in jobs)
    ):
        widths = {id(j): _widths(j, preview) for j in jobs}
        if None not in widths.values():
            ordered = sorted(jobs, key=lambda j: (j.live, widths[id(j)]), reverse=True)
            candidate = _pack(ordered, field, cap, live_cap, True)
            if len(candidate) <= len(bins):
                old, new = _work(bins, widths), _work(candidate, widths)
                # No increase in calls, total slots or peak slots on ANY
                # axis. Keep the original grouping unless work decreases.
                if all(
                    b <= a and y <= x for (a, x), (b, y) in zip(old, new, strict=True)
                ) and any(b < a for (a, _), (b, _) in zip(old, new, strict=True)):
                    accel.count("shape_packs")
                    accel.count("shape_history_saved", old[0][0] - new[0][0])
                    accel.count("shape_draws_saved", old[1][0] - new[1][0])
                    bins = candidate
    for _, group in bins:
        yield group


@torch.no_grad()
def resolve(requests):
    """Process only jobs available now. Never wait for another wave to fill."""
    groups = defaultdict(list)
    for job in requests:
        groups[job.model].append(job)
    timer = latency.current()
    measure = timer and timer.phase
    for pending in groups.values():
        jobs = []
        needs = []
        for job in pending:
            if job.draft:
                if job.builder.preview_rows:
                    jobs.append(job)
                continue
            jobs.append(job)
            if job.rolling is not None:
                job.obs = job.rolling.resolve(job)
            elif not job.builder.preview_rows:
                job.obs = job.builder.resolve()
            else:
                needs.append(job)
        for group in bounded(needs, lambda j: j.builder.preview_rows, preview=True):
            if measure:
                key = group[0].builder.starts
                start = timer.stamp(key)
            prepared, choices = preview_group(group, timer if measure else None)
            if measure:
                chosen = timer.stamp(key)
                timer.native["joint_preview_saved"] += len(group) - 1
            for job, pick in zip(group, choices, strict=True):
                job.obs = job.builder.resolve(pick)
            if measure:
                # The existing split timer accounts for original calls.
                # These spans track the merged call once, never per source.
                timer.preview_spans.append((start, prepared, chosen, timer.stamp(key)))
        # Pair a ready live batch with its own previews first. Fold branch
        # calls into the remaining space without waiting for a larger batch.
        jobs.sort(key=lambda j: not j.live and not j.draft)
        cap = 1536 if any(j.rolling for j in jobs) else 1024
        # A prefix-only critic also keeps the extra branch rows actor-only.
        # A live batch always comes first, even ahead of branch previews.
        if accel.enabled("REFILL"):
            jobs.sort(key=lambda j: not j.live)
            cap = max(cap, int(os.getenv("WU_JOINT_ROWS", "2048")))
        live_cap = min(1536, cap)
        if (
            accel.enabled("LIVE_CRITIC")
            and not accel.enabled("GRAPH")
            and any(
                j.live
                and (
                    getattr(j.dispatch, "central", False)
                    or getattr(j.dispatch, "practice", False)
                )
                for j in jobs
            )
        ):
            live_cap = cap
        for group in bounded(
            jobs,
            lambda j: j.builder.preview_rows if j.draft else len(j.obs),
            cap=cap,
            live_cap=live_cap,
        ):
            main_group(group)
            if measure:
                native = timer.native
                ready = [j for j in group if not j.draft]
                drafts = [j for j in group if j.draft]
                native["joint_main_saved"] += max(0, len(ready) - 1)
                if drafts:
                    native["rolling_preview_rows"] += sum(
                        j.builder.preview_rows for j in drafts
                    )
                    native["rolling_mixed_calls"] += int(bool(ready))
                    native["rolling_ready_rows"] += sum(len(j.obs) for j in ready)
                    native["rolling_preview_calls"] += 1
                if any(j.live for j in ready):
                    native["joint_live_prism_rows"] += sum(
                        len(j.obs) for j in ready if not j.live
                    )
