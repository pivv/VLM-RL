"""Batch ready WU decisions across independently scheduled tables.

A branch never enters the learner archive. Only network calls are shared.
Each dispatch owns its own RNG, native transition, labels and action width.
"""

from collections import defaultdict
from dataclasses import dataclass

import torch
from torch.nn.functional import pad
from torch.utils._pytree import tree_map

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


@dataclass
class Pending:
    steps: int
    requests: list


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


@latency.timed("inference")
def main_group(requests):
    """At most one live learner batch. Only return its own auxiliary heads."""
    jobs = sorted(requests, key=lambda j: not j.live)
    active = jobs[0]
    model = active.model
    chunks = [model._inputs(j.obs) for j in jobs]
    batch = combine(chunks)
    forecast = active.forecast
    output = model(
        batch,
        actor_only=not active.live,
        forecast_predictions=bool(forecast),
        predictions=forecast in ("risk", "defense"),
        action_values=forecast == "defense",
    )
    start = 0
    for job, inputs in zip(jobs, chunks, strict=True):
        end = start + len(inputs[0])
        logits = output[0][start:end, : inputs[2].size(1)].contiguous()
        if job.live:
            if start:
                raise ValueError("multiple live batches for one frozen policy")
            # Forecast fields are indexed only at the selected action. Q is
            # combined with the original legal mask, so trim its width too.
            heads = tree_map(
                lambda x, end=end: x[:end] if torch.is_tensor(x) else x, output[1:]
            )
            if forecast == "defense":
                heads = (*heads[:-1], heads[-1][:, : logits.size(1)].contiguous())
            job.dispatch.prepared_obs = job.obs
            job.dispatch.prepared_forward = inputs, (logits, *heads)
        else:
            job.dispatch.joint_logits = logits
        start = end


@latency.timed("preview")
def preview_group(requests, timer):
    """Resolve greedy follow-ups together, before any parent can sample."""
    model = requests[0].model
    chunks = [j.builder.preview_inputs() for j in requests]
    batch = combine(chunks)
    prepared = timer.stamp(batch[0]) if timer else None
    scores, _, risks = model(batch, actor_only=True, return_discard_risks=True)
    picks = model.preview_choices(batch, scores, risks).float().contiguous()
    return prepared, picks.split([len(c[0]) for c in chunks])


def bounded(jobs, field, cap=1024):
    group = []
    rows = 0
    for job in jobs:
        size = field(job)
        if group and rows + size > cap:
            yield group
            group, rows = [], 0
        group.append(job)
        rows += size
    if group:
        yield group


@torch.no_grad()
def resolve(requests):
    """Process only jobs available now. Never wait for another wave to fill."""
    groups = defaultdict(list)
    for job in requests:
        groups[job.model].append(job)
    timer = latency.current()
    measure = timer and timer.phase
    for jobs in groups.values():
        needs = []
        for job in jobs:
            if not job.builder.preview_rows:
                job.obs = job.builder.resolve()
            else:
                needs.append(job)
        for group in bounded(needs, lambda j: j.builder.preview_rows):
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
        for group in bounded(jobs, lambda j: len(j.obs)):
            main_group(group)
            if measure:
                timer.native["joint_main_saved"] += len(group) - 1
                if any(j.live for j in group):
                    timer.native["joint_live_prism_rows"] += sum(
                        len(j.obs) for j in group if not j.live
                    )
