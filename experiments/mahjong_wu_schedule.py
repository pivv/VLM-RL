"""WU self-play schedule and settlement ledger, local to a collector device.

Each table owns a stable pair of rows in wu_table.hpp. One tick steps each
ready table exactly once. Follow-up-only rows keep their current slot. Neither settlement nor a change of policy owns a
new trajectory. The host needs the ordered batches for observation objects
and review callbacks, but does not choose seats or calculate training pay.
"""

import math
import os
from dataclasses import replace
from random import Random

import torch

from experiments import mahjong_grp, mahjong_wu_rolling
from experiments import mahjong_wu_graph as accel
from vlm_rl.envs.mahjong import latency, wu_jobs, wu_review, wu_wall


def _use_streams(states):
    return os.getenv("WU_DEVICE_RNG", "1" if states.is_cuda else "0") != "0"


def check_history(device_games, reference_games):
    """Audit every hand and seat. Only final uma points use floating point."""
    device = sorted(device_games, key=lambda game: game["seed"])
    reference = sorted(reference_games, key=lambda game: game["seed"])
    if len(device) != len(reference):
        raise ValueError(
            f"WU settlement history mismatch: matches device={len(device)} "
            f"reference={len(reference)}"
        )
    for actual, expected in zip(device, reference, strict=True):
        prefix = f"WU settlement history mismatch: seed={expected['seed']}"
        for key in ("seed", "length", "ranks", "boundaries", "points"):
            left, right = actual[key], expected[key]
            if left == right:
                continue
            if key in ("boundaries", "points"):
                if len(left) != len(right):
                    raise ValueError(
                        f"{prefix} {key} count device={len(left)} reference={len(right)}"
                    )
                for i, (x, y) in enumerate(zip(left, right, strict=True)):
                    if x == y:
                        continue
                    # The native settlement has units of 0.1. On CUDA the
                    # division by 10 can multiply by 0.1 before adding uma.
                    # Allow only roundoff, including cancellation against uma.
                    if key == "points" and math.isfinite(x) and math.isfinite(y):
                        tenth = round(y * 10) / 10
                        tol = 4 * math.ulp(abs(tenth) + 20)
                        if abs(x - tenth) <= tol and abs(y - tenth) <= tol:
                            continue
                    raise ValueError(
                        f"{prefix} {key}[{i}] device={x!r} reference={y!r}"
                    )
                continue
            raise ValueError(f"{prefix} {key} device={left!r} reference={right!r}")


def live_tick(states, slots, active, held, collect, ids, count, last, single, admitted):
    """Advance live lanes, assign learner rows and refill a bounded table pool."""
    before = states[:, :20].index_select(0, slots)
    turn = before[:, 17].long().clamp(0, 3)
    move = active & ~held if held is not None else active
    keep = move & (before[:, 19] > 1) & collect[ids, turn]
    index = count + keep.cumsum(0)
    values = torch.where(keep, index, last[ids, turn])
    last = last.scatter(1, turn[:, None], values[:, None])
    slots = slots ^ move.long()
    rows = states[:, :38].index_select(0, slots)
    closed = move & (rows[:, 23] != 0)
    done = closed if single else closed & (rows[:, 24] != 0)
    active = active & ~done
    if admitted is not None:
        old = admitted
        admitted = (old + done.sum()).clamp_max(len(ids))
        active = active | ((ids >= old) & (ids < admitted))
    return index[-1], last, slots, rows, done, closed & ~done, active, admitted


def branch_tick(states, slot, ended, held, owner, ids, models, tick):
    """Freeze completed arms and pending previews. Forced turns skip the model."""
    live = ended == 0
    if held is not None:
        live = live & ~held
    slot = slot ^ live.long()
    rows = states[:, :25].index_select(0, slot)
    closed = rows[:, 23] != 0
    ended = torch.where(live & closed, tick, ended)
    group = owner[ids, rows[:, 17].long().clamp(0, 3)]
    group = torch.where(rows[:, 19] == 1, models, group)
    return slot, ended, rows, torch.where(closed, models + 1, group)


class Progress:
    def __init__(
        self,
        engine,
        tables,
        owners,
        tracked,
        *,
        grp,
        utility,
        scale,
        rank_only,
        single_round,
        record,
        round_rewards=True,
        focus_only=False,
        practice_limit=0,
        normal_limit=0,
    ):
        self.keys = list(tables)
        self.lanes = list(tables.values())
        self.n = len(tables)
        self.engine = engine
        self.rolling = None
        self.auto_deal = False
        self.ahead = False
        self.utilities = None
        self.group_ids = sorted({seat for row in owners for seat in row})
        if practice_limit < 0 or (practice_limit and not single_round):
            raise ValueError("active table limits apply only to single-hand practice")
        if normal_limit < 0 or (normal_limit and single_round):
            raise ValueError("normal table limits apply only to full matches")
        self.capacity = self.limit = min(
            practice_limit or normal_limit or self.n, self.n
        )
        self.states = torch.as_tensor(engine.states)
        d = self.states.device
        self.ids = torch.arange(self.n, device=d)
        self.rng = (
            wu_wall.Uniforms(
                [Random(seed * 4 + (seat or 0)) for seed, seat in self.keys], d
            )
            if _use_streams(self.states)
            else None
        )
        self.slots = torch.tensor([t.slot for t in self.lanes], device=d)
        self.walls = torch.tensor(
            [engine.walls.slot[t._state.game] for t in self.lanes], device=d
        )
        self.owner = torch.tensor(owners, dtype=torch.long, device=d)
        self.tracked = torch.tensor(tracked, dtype=torch.bool, device=d)
        self.active = self.ids < self.capacity
        # Openings and their RNGs already live on device. Waiting tables do
        # not move, earn credit, or draw a uniform until their first turn.
        self.admitted = (
            self.ids.new_full((), self.capacity) if self.capacity < self.n else None
        )
        self.collect = self.tracked if focus_only else self.owner == 0
        self.round_rewards = round_rewards
        self.single = single_round
        self.rank_only = rank_only
        self.utility = torch.as_tensor(utility, device=d, dtype=torch.float64)
        self.scale = scale
        self.model = grp
        self.record = record
        self.games = []
        if record:
            self.seeds = torch.tensor([k[0] for k in self.keys], device=d)
            self.results = torch.zeros((self.n, 8), dtype=torch.float64, device=d)
        self.stats = torch.zeros((), device=d, dtype=torch.float64)
        self.boundaries = 0
        # Drills can start mid-hand with a riichi deposit already deducted.
        self.scores = torch.tensor([t.start_scores for t in self.lanes], device=d)
        a, b = self.lanes[0].board.rules.uma
        self.uma = torch.tensor([a, b, -b, -a], dtype=torch.float64, device=d)
        self.last = torch.zeros_like(self.owner)
        self.count = torch.zeros((), dtype=torch.long, device=d)
        self.paid = torch.zeros_like(self.owner, dtype=torch.float64)
        self.payments = []
        initial = self.states[:, :38].index_select(0, self.slots)
        if grp is not None:
            self.previous = mahjong_grp.placement(
                grp, self.board(initial, self.scores), self.utility
            ).double()
        self._schedule(initial, self.active & False, self.active & False, first=True)

    @staticmethod
    def board(rows, scores):
        length = 4 + (rows[:, 25:26] & 8) // 2
        return torch.cat((length, rows[:, 0:1], rows[:, 2:3], scores), 1)

    def _schedule(self, rows, deal, done, *, first=False):
        # Only the dealer can have the first offer after a fresh deal.
        turn = torch.where(deal, rows[:, 1], rows[:, 17]).long().clamp(0, 3)
        owner = self.owner[self.ids, turn]
        bucket = torch.where(self.active, owner, 2)
        routes = self.slots
        if self.auto_deal:
            self.engine.auto_deal(self.slots, self.walls, deal)
            routes = self.slots ^ deal.long()
            self.next_slots = routes
        if self.rolling:
            self.planned = self.rolling.schedule(
                self.engine, routes, self.walls, bucket, 2
            )
            bucket = self.planned.group
        else:
            self.planned = wu_jobs.Scheduled.build(
                self.engine,
                routes,
                self.walls,
                bucket,
                2,
                None if self.auto_deal else deal,
            )
        # No nonzero()/masked_select() on the CUDA hot path. Transfer a fixed
        # size routing report on the copy stream alongside public observations.
        order = (bucket * self.n + self.ids).argsort()
        closed = torch.where(deal, 0, torch.where(done, 1, 2))
        edges = (closed * self.n + self.ids).argsort()
        sizes = torch.stack(
            [
                *((bucket == i).sum() for i in range(4 if self.rolling else 2)),
                deal.sum(),
                done.sum(),
            ]
        )
        if self.rng is not None and not first:
            self.uniforms = self.rng.draw(self.ids.masked_fill(bucket >= 2, -1))
        self.order = order
        if self.planned is not None:
            self.planned.set_order(order, sizes)
        self.edges = edges
        plan = torch.cat((sizes, order, edges))
        if self.ahead and self.planned is not None:
            self.planned.enqueue(
                self.group_ids, self.limit, labels=True, utilities=self.utilities
            )
            if self.rolling:
                self.planned.enqueue(
                    [g + 2 for g in self.group_ids],
                    min(self.limit, max(32, self.limit // 3)),
                    utilities=self.utilities * 2,
                )
        # The caller selects the initial prefetch mode after construction.
        # Include the opening's input sizes in this same schedule transfer.
        if first:
            self.opening = plan
        else:
            self.opening = None
            self._publish(plan)

    def _publish(self, plan):
        if self.planned is not None:
            plan = self.planned.attach(plan)
        self.packet = wu_review.stage_report(plan) if plan.is_cuda else (None, plan)

    @torch.no_grad()
    @latency.timed("schedule")
    def advance(self):
        # Called after all live policy groups issued their writes. Capture
        # positions are one-based, in learner group order (stable table ID).
        (
            self.count,
            self.last,
            self.slots,
            rows,
            done,
            deal,
            self.active,
            self.admitted,
        ) = accel.dispatch(
            live_tick,
            self.states,
            self.slots,
            self.active,
            self.rolling.held if self.rolling else None,
            self.collect,
            self.ids,
            self.count,
            self.last,
            self.single,
            self.admitted,
        )
        self._schedule(rows, deal, done)
        self.post = rows

    @latency.timed("schedule")
    def read(self):
        if self.opening is not None:
            if self.rng is not None:
                ready = (
                    self.active & ~self.rolling.held if self.rolling else self.active
                )
                self.uniforms = self.rng.draw(self.ids.masked_fill(~ready, -1))
            self._publish(self.opening)
            self.opening = None
        ready, host = self.packet
        if ready is not None:
            wu_review.wait_report(ready, "schedule_wait_ns")
        if self.planned is not None:
            self.planned.receive(host)
        k = 6 if self.rolling and self.planned.groups == 4 else 4
        *counts, c, f = host[:k].tolist()
        self.limit = sum(counts)
        self.batch_ids = self.order[: self.limit].split(counts)
        order = host[k : k + self.limit].tolist()
        groups = []
        pos = 0
        for i, count in enumerate(counts):
            if count:
                groups.append((i, [self.keys[j] for j in order[pos : pos + count]]))
                pos += count
        if counts[0] and counts[1] and order[counts[0]] < order[0]:
            groups[0], groups[1] = groups[1], groups[0]
        self.deals = self.edges[:c]
        self.final = self.edges[c : c + f]
        ids = host[k + self.n : k + self.n + c + f].tolist()
        return groups, [self.lanes[i] for i in ids[:c]], [self.keys[i] for i in ids[c:]]

    def decisions(self, n):
        """Select learner rows from pre-action states, before either bank advances."""
        ids = self.batch_ids[0]
        slots = self.slots.index_select(0, ids)
        rows = self.states[:, :20].index_select(0, slots)
        turn = rows[:, 17].long().clamp(0, 3)
        keep = (rows[:, 19] > 1) & self.collect[ids, turn]
        positions = (~keep).int().argsort(stable=True)[:n]
        tags = (ids * 4 + turn).index_select(0, positions)
        return positions, tags

    def routes(self, owner):
        # Re-read slots after redeal, using the previous device order.
        ids = self.batch_ids[owner]
        routes = torch.stack((self.slots[ids], self.walls[ids]), 1).int()
        return routes if routes.is_cuda else routes.numpy()

    def bind(self, dispatch, owner):
        if self.planned is None:
            dispatch.routes = self.routes(owner)
        else:
            dispatch.front = self.planned.fronts.pop(owner, None)
            dispatch.routes, dispatch.planned = self.planned.take(
                owner, self.batch_ids[owner]
            )

    def jobs(self):
        """Launch the native redeals using the slots selected on device."""
        ids = self.deals
        old = self.slots[ids]
        self.slots[ids] = old ^ 1
        return torch.stack(
            (old, old ^ 1, self.walls[ids], torch.full_like(old, -1)), 1
        ).int()

    def _pay(self, ids, amount):
        last = self.last[ids]
        actual = torch.where((last > 0) & self.tracked[ids], amount, 0.0)
        self.paid[ids] += actual
        self.payments.append((last, actual))

    @torch.no_grad()
    @latency.timed("credit")
    def settle(self):
        """Calculate PPO payments from native output, before the next deal."""
        delta = None
        for terminal, ids in ((False, self.deals), (True, self.final)):
            if not ids.numel():
                continue
            rows = self.post.index_select(0, ids)
            scores = rows[:, 4:8].long() * 100
            rank = (-scores).argsort(stable=True).argsort()
            if terminal and not self.single:
                points = rows[:, 30:34].double() / 10 + self.uma[rows[:, 34:38].long()]
                target = self.utility[rank] / 1000 if self.rank_only else points
                self._pay(ids, target / self.scale - self.paid[ids])
                if self.record:
                    self.results[ids] = torch.cat((rank + 1, points), 1)
                continue
            payment = (scores - self.scores[ids]).double()
            self.scores[ids] = scores
            if self.rank_only:
                payment.zero_()
            if self.model is not None or self.record:
                board = self.board(rows, scores)
                if self.record:
                    self.games.append((ids, board))
                if self.model is not None:
                    updated = mahjong_grp.placement(
                        self.model, board, self.utility
                    ).double()
                    delta = updated - self.previous[ids]
                    self.previous[ids] = updated
                    payment += delta
                    self.stats += (delta.abs() * self.tracked[ids]).sum()
                    self.boundaries += len(ids)
            if self.round_rewards:
                self._pay(ids, payment / (1000 * self.scale))
        return delta

    @latency.timed("credit")
    def history(self, capture):
        """Retain the device rows and make one archive copy for resume/drills."""
        if not self.games:
            return []
        ids, boards = zip(*self.games, strict=True)
        lanes = torch.cat(ids)
        packed = torch.cat(
            (self.seeds[lanes, None], torch.cat(boards), self.results[lanes]), 1
        )
        if capture is not None:
            capture.grp = packed
        games = {}
        for seed, length, *v in packed.tolist():
            key = int(seed)
            if key not in games:
                games[key] = {
                    "seed": key,
                    "length": int(length),
                    "boundaries": [],
                    "ranks": list(map(int, v[6:10])),
                    "points": v[10:],
                }
            games[key]["boundaries"].append(list(map(int, v[:6])))
        return list(games.values())

    def prepare_targets(self, paths, capture, linked):
        """Enqueue only real-game settlement, VRPO traces and hidden labels.

        The collector continues draining branches on the original stream.
        Neither the roll-in archive nor the comparison dictionary is accessed
        on the preparation stream. The caller waits on the returned event
        before consuming any of the results.
        """
        device = self.states.device
        main = torch.cuda.current_stream(device)
        work = torch.cuda.Stream(device=device)
        work.wait_stream(main)
        with torch.cuda.stream(work):
            # finish() and resolve() retire these input lists. Prevent the
            # next branch allocation on the main stream from reusing them.
            for parts in (capture.records, capture.trajectory):
                for tensor in parts:
                    tensor.record_stream(work)
            if linked is not None:
                for parts in (linked.events, linked.truth):
                    for tensor in parts:
                        tensor.record_stream(work)
            self.finish(paths, capture)
            if linked is not None:
                linked.resolve()
                linked.metrics()
                linked.truth.record_stream(main)
            for tensor in (capture.rewards, capture.device_order, *capture.records):
                if tensor is not None:
                    tensor.record_stream(main)
            return work.record_event()

    @latency.timed("credit")
    def finish(self, paths, capture, *, audit=False, order=None):
        # A player can miss every decision in a hand. Multiple boundary
        # payments may therefore target the same earlier decision. Slot zero
        # is a sink for seats with no recorded decision yet.
        lookup = order if capture is None else capture.lookup
        n = len(lookup)
        rewards = self.paid.new_zeros(n + 1)
        if self.payments:
            ids, values = zip(*self.payments, strict=True)
            rewards.index_add_(0, torch.cat(ids).flatten(), torch.cat(values).flatten())
        mismatch = "WU decision schedule and captured steps differ"
        if rewards.is_cuda and not audit and hasattr(torch, "_assert_async"):
            torch._assert_async(self.count == n, mismatch)
        elif int(self.count) != n:
            raise ValueError(mismatch)
        if capture is not None:
            capture.rewards = rewards[1:]
            if getattr(capture, "trace_lambdas", None) is not None:
                from vlm_rl.envs.mahjong import vrpo

                # Fold each boundary into the last table decision, regardless
                # of mover. Re-use the same GRP and terminal settlement.
                pay = rewards.new_zeros(n + 1, 4)
                if self.payments:
                    pay.index_add_(0, torch.cat(ids).amax(1), torch.cat(values))
                data = torch.cat(capture.records)
                result = vrpo.targets(
                    torch.cat(capture.trajectory),
                    data[:, 3:7],
                    data[:, 7:11],
                    pay[1:],
                    *capture.trace_lambdas,
                )
                capture.records = [torch.cat((data[:, :3], result), 1)]
            if getattr(capture, "trajectory", None):
                capture.order_paths(self.keys, paths)
            if rewards.is_cuda and not audit:
                return
        positions = (
            {oid: i for i, oid in enumerate(lookup)} if capture is None else None
        )
        values = rewards[1:].tolist()
        for path in paths.values():
            for i, s in enumerate(path):
                paid = values[
                    positions[id(s.obs)]
                    if positions is not None
                    else lookup[id(s.obs)][2]
                ]
                if audit:
                    if abs(s.reward - paid) > 1e-7:
                        raise ValueError(f"WU reward mismatch {s.reward} vs {paid}")
                else:
                    path[i] = replace(s, reward=paid)


class TrialSchedule:
    """PRISM ends each arm at its first settlement, without any redeal."""

    def __init__(
        self,
        engine,
        active,
        roots,
        model_for,
        *,
        rotate=False,
        rollin=None,
        paired_rng=False,
        trial_walls=False,
    ):
        self.engine = engine
        self.states = torch.as_tensor(engine.states)
        d = self.states.device
        models = {}
        owners = [
            [models.setdefault(model_for(r.seed, s), len(models)) for s in range(4)]
            for r in roots
        ]
        self.models = list(models)
        self.utilities = None
        if getattr(engine, "cuda", False):
            from vlm_rl.envs.mahjong import wu_inputs
            from vlm_rl.envs.mahjong.wt_batch import backend_settings

            if (
                wu_inputs.enabled(engine)
                and not backend_settings()[1]
                and all(getattr(m, "decision_tokens", False) for m in self.models)
            ):
                self.utilities = [m.rank_utility for m in self.models]
        self.lanes = active
        self.rollin = None
        if rollin is not None:
            from vlm_rl.envs.mahjong.wu_rollin import Wave

            self.rollin = Wave(rollin, active, d)
        self.arms = [len(getattr(r, "actions", (0, 1))) for r in roots]
        self.limit = len(active)
        self.rng = None
        paired_ids = None
        trials = {}
        if paired_rng:
            # All actions of a trial start at the same RNG state. Upload it
            # once and materialize private per-arm cursors on the device.
            def streams(i, trial):
                return [Random(f"{roots[i].nonce}:{trial}:{s}") for s in range(4)]

            if _use_streams(self.states):
                expand = [
                    trials.setdefault((i, trial), len(trials))
                    for i, trial, *_ in active
                ]
                self.rng = wu_wall.Uniforms(
                    [s for key in trials for s in streams(*key)], d
                )
                state = self.rng.state
                paired_ids = torch.tensor(expand, dtype=torch.long).to(
                    d, non_blocking=True
                )
                self.rng.state = (
                    state.view(len(trials), 4, -1)
                    .index_select(0, paired_ids)
                    .flatten(0, 1)
                )
            else:
                self.lanes = [
                    (i, trial, arm, t, streams(i, trial))
                    for i, trial, arm, t, _ in active
                ]
        elif _use_streams(self.states) and all(row[-1] is not None for row in active):
            self.rng = wu_wall.Uniforms(
                [stream for *_, streams in active for stream in streams], d
            )

        def upload(data):
            return torch.tensor(data, dtype=torch.long).to(d, non_blocking=True)

        if trial_walls:
            # Trials are enumerated in the same root-major order as paired
            # streams. All arms read one immutable wall and advance separately.
            if paired_ids is None or len(trials) != len(engine.walls.data):
                raise ValueError("WU trial walls require paired device streams")
            self.walls = paired_ids
        else:
            self.walls = upload(
                [engine.walls.slot[t._state.game] for _, _, _, t, _ in active]
            )
        self.rows = torch.arange(len(active), device=d)
        index = upload([i for i, *_ in active])
        self.owner = upload(owners).index_select(0, index)
        self.seats = upload([r.table.turn for r in roots]).index_select(0, index)
        self.initial = upload(
            [r.table.start_scores[r.table.turn] for r in roots]
        ).index_select(0, index)
        self.slot = self.rows * 2
        # One increment per transition, including the initial forced arm.
        # Joining waves can replace states, so retain only the initial counters.
        self.version_at_fork = self.states[::2, 38].clone()
        self.ended = torch.zeros_like(self.rows)
        self.rolling = mahjong_wu_rolling.Rolling(self.rows) if rotate else None
        self.tick = self.ended.new_zeros(())

    def arm_jobs(self, roots):
        actions = torch.tensor(
            [roots[i].actions[arm] for i, _, arm, _, _ in self.lanes], dtype=torch.long
        ).to(self.slot.device, non_blocking=True)
        return torch.stack((self.slot, self.slot ^ 1, self.walls, actions), 1).int()

    @latency.timed("schedule")
    def advance(self):
        self.tick += 1
        forced = len(self.models)
        self.slot, self.ended, r, group = accel.dispatch(
            branch_tick,
            self.states,
            self.slot,
            self.ended,
            self.rolling.held if self.rolling else None,
            self.owner,
            self.rows,
            forced,
            self.tick,
        )
        if self.rolling:
            self.planned = self.rolling.schedule(
                self.engine, self.slot, self.walls, group, forced
            )
            group = self.planned.group
            forced *= 2
        else:
            self.planned = wu_jobs.Scheduled.build(
                self.engine, self.slot, self.walls, group, forced
            )
        counts = torch.stack(
            [(group == i).sum() for i in range(forced + 1)] + [r[:, 24].sum()]
        )
        if self.rng is not None:
            cursor = self.rows * 4 + r[:, 17].long().clamp(0, 3)
            self.uniforms = self.rng.draw(
                cursor.masked_fill(group >= len(self.models), -1)
            )
        self.order = (group * len(group) + self.rows).argsort()
        if self.planned is not None:
            self.planned.set_order(self.order, counts)
        if self.rollin is not None:
            from vlm_rl.envs.mahjong.wu_rollin import eligible

            keep = eligible(
                self.rollin.arms,
                self.seats,
                r[:, 17],
                r[:, 19],
                group,
                len(self.models),
            )
            self.keep = keep.index_select(0, self.order)
            # Piggyback counts on the existing scheduling packet. Compact
            # indices on device, without nonzero() or a second size wait.
            counts = torch.cat(
                (
                    counts,
                    torch.stack(
                        [(keep & (group == i)).sum() for i in range(len(self.models))]
                    ),
                )
            )
        plan = self.report_rows(
            counts, group, r, keep if self.rollin is not None else None
        )
        if self.planned is not None:
            if getattr(self.engine, "cuda", False):
                self.planned.enqueue(
                    range(len(self.models)), self.limit, utilities=self.utilities
                )
                if self.rolling:
                    self.planned.enqueue(
                        range(len(self.models), forced),
                        min(self.limit, max(32, self.limit // 3)),
                        utilities=self.utilities * 2,
                    )
            plan = self.planned.attach(plan)
        self.packet = wu_review.stage_report(plan) if plan.is_cuda else (None, plan)

    def report_rows(self, counts, group, rows, keep):
        return torch.cat((counts, self.order))

    @latency.timed("schedule")
    def batches(self):
        ready, host = self.packet
        if ready is not None:
            wu_review.wait_report(ready, "prism_schedule_wait_ns")
        if self.planned is not None:
            self.planned.receive(host)
        k = len(self.models) * (2 if self.rolling else 1) + 2
        *counts, forced, self.terminal = host[:k].tolist()
        self.selections = {}
        if self.rollin is not None:
            selected = host[k : k + len(self.models)].tolist()
            k += len(self.models)
        groups = {}
        self.routes = {}
        self.layouts = {}
        self.draws = {}
        pos = 0
        for group_id, n in enumerate(counts):
            if n:
                draft = group_id >= len(self.models)
                model = self.models[group_id % len(self.models)]
                if draft:
                    model = (model, group_id)
                group = []
                for i in host[k : k + n].tolist():
                    _, _, _, t, streams = self.lanes[i]
                    group.append(
                        (
                            t,
                            None
                            if self.rng is not None or draft
                            else streams[t.turn].random(),
                        )
                    )
                groups[model] = group
                ids = self.order[pos : pos + n]
                if self.rollin is not None and not draft and selected[group_id]:
                    take = (
                        (~self.keep[pos : pos + n])
                        .int()
                        .argsort(stable=True)[: selected[group_id]]
                    )
                    self.selections[model] = (
                        self.rollin,
                        take,
                        ids.index_select(0, take),
                    )
                if self.rng is not None:
                    self.draws[model] = self.uniforms.index_select(0, ids)
                if self.planned is not None:
                    self.routes[model], self.layouts[model] = self.planned.take(
                        group_id, ids
                    )
                else:
                    self.routes[model] = torch.stack(
                        (self.slot[ids], self.walls[ids]), 1
                    ).int()
                pos += n
                k += n
        self.limit = sum(counts) + forced
        self.forced = None
        if forced:
            ids = self.order[pos : pos + forced]
            slots = self.slot[ids]
            self.forced = torch.stack(
                (slots, slots ^ 1, self.walls[ids], torch.zeros_like(slots)), 1
            ).int()
        moves = [(self.lanes[i][3], 0) for i in host[k : k + forced].tolist()]
        return groups, moves, sum(counts[: len(self.models)]) + forced

    @latency.timed("credit")
    def outcomes(
        self,
        grp,
        rank_only,
        utility,
        repeats,
        counts,
        *,
        deferred=False,
        with_cost=False,
        rank_labels=False,
        all_seat_ranks=False,
    ):
        """Evaluate full native settlement rows and transfer only paired metrics."""
        r = self.states[:, :39].index_select(0, self.slot)
        seats = self.seats
        scores = r[:, 4:8].long() * 100
        raw = scores[self.rows, seats] - self.initial
        pay = raw.double()
        if grp is not None:
            # Preserve settlement-time order within the GRP evaluation batch.
            order = (self.ended + (r[:, 24] != 0) * (self.tick + 1)).argsort(
                stable=True
            )
            n = len(order) - self.terminal
            if n:
                ids = order[:n]
                boards = Progress.board(r[ids], scores[ids])
                values = mahjong_grp.placement(grp, boards, utility)
                if not rank_only:
                    values = boards[:, 3:] - 25000 + values
                pay[ids] = values.gather(1, seats[ids, None]).flatten().double()
                counts["branch_grp_predicted"] += n
            if self.terminal:
                ids = order[n:]
                seat = seats[ids]
                if rank_only:
                    rank = (-scores[ids]).argsort(stable=True).argsort()
                    pay[ids] = pay.new_tensor(utility)[
                        rank.gather(1, seat[:, None]).flatten()
                    ]
                else:
                    a, b = self.lanes[0][3].board.rules.uma
                    uma = pay.new_tensor((a, b, -b, -a))
                    pay[ids] = 1000 * (
                        r[ids, 30 + seat].double() / 10 + uma[r[ids, 34 + seat].long()]
                    )
                counts["branch_grp_terminal"] += self.terminal
        if self.rollin is not None:
            self.rollin.settle(pay, self.arms, repeats)
        # A common anchor was actually played just once on each trial wall.
        # Reuse its outcome when computing all other deltas at the same root.
        if max(self.arms) == 2:
            totals = raw.view(-1, repeats, 2).sum(1)
            pairs = pay.view(-1, repeats, 2)
        else:
            pairs_ix = []
            base = 0
            for width in self.arms:
                for other in range(1, width):
                    pairs_ix.append(
                        [
                            (base + j * width, base + j * width + other)
                            for j in range(repeats)
                        ]
                    )
                base += width * repeats
            indices = self.rows.new_tensor(pairs_ix)
            totals = raw[indices].sum(1)
            pairs = pay[indices]
        gaps = pairs[:, :, 1] - pairs[:, :, 0]
        if not deferred:
            return totals.tolist(), gaps.tolist()
        # Keep additions in the same trial order as the scalar evaluator.
        score = gaps[:, 0]
        for other in gaps.unbind(1)[1:]:
            score = score + other
        report = torch.cat((totals.double(), (score / repeats)[:, None], gaps), 1)
        if rank_labels:
            # Preserve exact seat order on ties, including repeated hands.
            first = (r[:, 1] - r[:, 0]) % 4
            tie = (torch.arange(4, device=r.device) - first[:, None]) % 4
            # Smaller seat offset breaks score ties. Encode in the same
            # low three bits as legacy trials, followed by 3 clockwise ranks.
            order = (scores * 4 - tie).argsort(descending=True).argsort()
            code = order[self.rows, seats] + 4 * (r[:, 24] != 0)
            if all_seat_ranks:
                for j in (1, 2, 3):
                    code |= order[self.rows, (seats + j) % 4] << (2 * j + 1)
            # Only alternatives need new labels. The actual action already
            # has both ranks from the original match.
            alt = (
                code.view(-1, repeats, 2)[:, :, 1]
                if max(self.arms) == 2
                else code[indices[..., 1]]
            )
            report = torch.cat((report, alt.double()), 1)
        if with_cost:
            moved = r[:, 38] - self.version_at_fork
            cost = moved.view(-1, repeats, 2) if max(self.arms) == 2 else moved[indices]
            report = torch.cat((report, cost.sum(1).double()), 1)
        if report.is_cuda:
            return wu_review.stage_report(report)
        return None, report
