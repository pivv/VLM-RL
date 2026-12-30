"""Run overlapping WU trials in one device schedule per collector tick.

All arms of a wave retire together, so settlement and GRP retain the original
root/trial/action layout. Only membership changes move state. Between changes
the same two banks, wall indices, RNG cursors and preview slots stay resident.
"""

from copy import copy
from itertools import accumulate

import torch

from experiments import mahjong_wu_graph as accel
from experiments import mahjong_wu_joint as joint
from experiments.mahjong_parallel import sample_actions
from experiments.mahjong_wu_schedule import TrialSchedule
from vlm_rl.envs.mahjong import latency, wt_batch, wu_link, wu_review


@latency.timed("environment")
def transition(engine, jobs):
    """Only the native state is consumed by a branch. Check every status code."""
    report = torch.as_tensor(engine.launch(jobs if engine.cuda else jobs.numpy()))
    torch._assert_async((report[:, 39] == 0).all(), "WU PRISM transition failed")
    accel.count("table_steps", len(jobs))
    accel.count("prism_device_steps", len(jobs))
    if engine.cuda:
        accel.count("prism_report_bytes_saved", report.nbytes)


class _Dispatch:
    """No Python observation or action mirror for these scheduled rows."""

    targets = rollin = None
    device_inputs = True

    def __init__(self, plan, group, ids):
        self.tables = range(len(ids))
        self.branch_pool = plan.pool
        self.front = plan.fronts.pop(group, None)
        self.routes, self.planned = plan.take(group, ids)

    def bind(self, layout):
        self.specs = layout.view_specs[: len(self.tables)]


class Joined(TrialSchedule):
    """One policy, one set of ready/draft/forced groups, several trial waves."""

    def __init__(self, waves):
        self.waves = waves
        first = waves[0]
        self.models = first.models
        self.utilities = first.utilities
        self.engine = copy(first.engine)
        self.engine.walls = copy(first.engine.walls)
        if getattr(first.engine, "trials", None) is not None:
            self.engine.trials = torch.cat(
                [torch.as_tensor(w.engine.trials) for w in waves]
            )
            if not self.engine.cuda:
                self.engine.trials = self.engine.trials.numpy()
        if len(self.models) != 1 or any(
            w.models != self.models
            or w.rolling is None
            or w.rng is None
            or (w.rollin is None) != (first.rollin is None)
            for w in waves
        ):
            raise ValueError("incompatible WU PRISM schedules")
        self.sizes = [len(w.rows) for w in waves]
        self.starts = list(accumulate(self.sizes, initial=0))[:-1]
        self.rows = torch.arange(sum(self.sizes), device=first.rows.device)
        self.ends = (
            torch.tensor(list(accumulate(self.sizes)), dtype=torch.long).to(
                self.rows.device, non_blocking=True
            )
            - 1
        )
        self.limit = sum(w.limit for w in waves)
        self.states = torch.cat([w.states for w in waves])
        self.slot = torch.cat(
            [w.slot + 2 * start for w, start in zip(waves, self.starts, strict=True)]
        )
        self.ended = torch.cat([w.ended for w in waves])
        self.owner = torch.cat([w.owner for w in waves])
        self.seats = torch.cat([w.seats for w in waves])
        self.tick = torch.stack([w.tick for w in waves]).amax()
        walls = [torch.as_tensor(w.engine.walls.data) for w in waves]
        starts = accumulate((len(data) for data in walls), initial=0)
        self.walls = torch.cat([w.walls + offset for w, offset in zip(waves, starts)])
        data = torch.cat(walls)
        self.engine.walls.data = data if self.engine.cuda else data.numpy()
        self.engine.states = self.states if self.engine.cuda else self.states.numpy()
        self.rng = copy(first.rng)
        self.rng.state = torch.cat([w.rng.state for w in waves])
        self.rolling = copy(first.rolling)
        self.rolling.ids = self.rows
        for field in ("held", "valid", "picks"):
            setattr(
                self.rolling,
                field,
                torch.cat([getattr(w.rolling, field) for w in waves]),
            )
        self.rollin = None
        if first.rollin is not None:
            self.rollin = copy(first.rollin)
            self.rollin.arms = torch.cat([w.rollin.arms for w in waves])
            self.rollin.parts = []
        accel.count("prism_regroups")

    def detach(self):
        # Restore wave-relative indices before a retirement or new admission.
        for w, start, n in zip(self.waves, self.starts, self.sizes, strict=True):
            end = start + n
            w.states = self.states[2 * start : 2 * end]
            w.engine.states = w.states if self.engine.cuda else w.states.numpy()
            w.slot = self.slot[start:end] - 2 * start
            if getattr(self.engine, "trials", None) is not None:
                w.engine.trials = self.engine.trials[start:end]
            w.tick = self.tick
            w.ended = self.ended[start:end]
            w.rng.state = self.rng.state[4 * start : 4 * end]
            w.rolling.held = self.rolling.held[start:end]
            w.rolling.valid = self.rolling.valid[54 * start : 54 * end]
            w.rolling.picks = self.rolling.picks[54 * start : 54 * end]
            if not w.limit:
                w.rolling.finish()

    def report_rows(self, counts, group, rows, keep):
        # Report four scalars per wave in lieu of the entire permutation.
        # Preview-only rows remain active without consuming a step.
        active = group <= 2
        fields = torch.stack(
            (
                active,
                active & (group != 1),
                rows[:, 24],
                keep if keep is not None else torch.zeros_like(active),
            ),
            1,
        )
        ends = fields.cumsum(0).index_select(0, self.ends)
        return torch.cat((counts[:3], ends.flatten()))

    @latency.timed("schedule")
    def receive(self):
        ready, host = self.packet
        if ready is not None:
            wu_review.wait_report(ready, "prism_schedule_wait_ns")
        plan = self.planned
        plan.receive(host)
        ready, draft, forced = host[:3].tolist()
        ends = host[3 : 3 + 4 * len(self.waves)].view(-1, 4)
        self.selected = []
        last = [0] * 4
        for wave, row in zip(self.waves, ends.tolist(), strict=True):
            wave.limit, wave.moved, wave.terminal, count = (
                x - y for x, y in zip(row, last, strict=True)
            )
            self.selected.append(count)
            last = row
        self.limit = ready + draft + forced
        if self.limit != last[0] or ready + forced != last[1]:
            raise RuntimeError("WU PRISM group counts disagree")
        self.jobs = []
        requests = []
        if forced:
            ids = self.order[ready + draft : ready + draft + forced]
            slots = self.slot.index_select(0, ids)
            self.jobs.append(
                torch.stack(
                    (
                        slots,
                        slots ^ 1,
                        self.walls.index_select(0, ids),
                        torch.zeros_like(slots),
                    ),
                    1,
                ).int()
            )
        model = self.models[0]
        for group, ids in enumerate(
            (self.order[:ready], self.order[ready : ready + draft])
        ):
            if not len(ids):
                continue
            dispatch = _Dispatch(plan, group, ids)
            wt_batch.prefetch_inputs(model, dispatch)
            packet, finish = dispatch.prepared_inputs
            del dispatch.prepared_inputs
            finish()
            packet.builder.branch_only = True
            builder = packet.builder.encode(
                model, None, stage=True, preview_stage="draft" if group else "ready"
            )
            if not group and last[3]:
                take = (~self.keep[:ready]).int().argsort(stable=True)[: last[3]]
                dispatch.rollin = (self.rollin, take, ids.index_select(0, take))
            requests.append(
                joint.Request(
                    model, builder, dispatch, rolling=self.rolling, draft=bool(group)
                )
            )
        self.planned = None
        accel.count("prism_joined_ticks")
        accel.count("prism_joined_waves", len(self.waves))
        return requests

    def record(self, dispatch, actions, lp):
        # Stable grouping by physical lane makes the archived rows contiguous
        # per wave. Pack just once, then credit each row against its own arm.
        archive, take, ids = dispatch.rollin
        offset, ids, picked, logs = archive.pack(
            dispatch.rollin_inputs, actions, lp, take, ids
        )
        pos = 0
        for w, base, n in zip(self.waves, self.starts, self.selected, strict=True):
            if n:
                span = slice(pos, pos + n)
                w.rollin.parts.append(
                    (offset + pos, ids[span] - base, picked[span], logs[span])
                )
                pos += n
        if pos != len(ids):
            raise RuntimeError("WU PRISM lost roll-in rows")

    @latency.timed("prism_step")
    def play(self, requests):
        for work in requests:
            if work.draft:
                continue
            d = work.dispatch
            u = self.uniforms.index_select(0, self.order[: len(d.tables)])
            actions, lp = sample_actions(d.joint_logits, u)
            if getattr(self.engine, "trials", None) is not None:
                wu_link.trial_reply(self.engine, d.specs, actions, d.rollin_inputs)
            if d.rollin is not None:
                self.record(d, actions, lp)
            slot, wall = d.specs[:, 0], d.specs[:, 1]
            if not self.engine.cuda:
                slot, wall = torch.as_tensor(slot), torch.as_tensor(wall)
            self.jobs.append(torch.stack((slot, slot ^ 1, wall, actions.int()), 1))
            accel.count("sampled_steps", len(actions))
        if self.jobs:
            transition(self.engine, torch.cat(self.jobs))
        self.jobs.clear()


class Pool:
    def __init__(self):
        self.current = None
        self.active = {}
        self.requests = []

    def receive(self):
        if self.current is not None:
            self.requests = self.current.receive()

    @latency.timed("prism_pool")
    def flush(self):
        if self.current is not None:
            self.current.play(self.requests)
            self.requests.clear()
            if self.current.waves != list(self.active.values()):
                self.current.detach()
                self.current = None
        if self.active:
            if self.current is None:
                self.current = Joined(list(self.active.values()))
            self.current.advance()
