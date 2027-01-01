"""Budgeted, paired training rollouts. Only public choices and point gaps reach the loss."""

from collections import defaultdict, deque
from copy import deepcopy
from dataclasses import dataclass, replace
from math import log
from queue import Empty, SimpleQueue
from random import Random

import numpy as np
import torch
from torch.nn import functional as F

from experiments import mahjong_grp
from experiments import mahjong_wu_effect as effect
from experiments import mahjong_wu_graph as accel
from experiments import mahjong_wu_joint as joint
from experiments import mahjong_wu_push_fold as response
from experiments import mahjong_wu_rolling as rolling
from experiments.mahjong_parallel import infer
from experiments.mahjong_wu_schedule import TrialSchedule
from experiments.mahjong_wu_standings import Commitment, Standing
from vlm_rl.envs.mahjong import (
    latency,
    placement,
    wu_inputs,
    wu_link,
    wu_resident,
    wu_review,
    wu_rollout,
    wu_table,
    wu_turn,
    wu_wall,
)
from vlm_rl.envs.mahjong.safety import tile_safety
from vlm_rl.envs.mahjong.wt_batch import backend_settings, encode_batch


@dataclass(frozen=True)
class Comparison:
    played: int
    alternative: int
    gap: float  # alternative minus played, in raw point units
    kind: str = ""
    trial_gaps: tuple[float, ...] = ()
    seed: int | None = None
    wall_seeds: tuple[int, ...] = ()
    q_target_gap: float | None = None
    additional: tuple["Comparison", ...] = ()
    audit: dict | None = None
    effect_tags: tuple[str, ...] = ()
    rank_trials: tuple[int, ...] = ()  # placement.trial_code, one per wall

    response_trials: bytes = b""  # root only, [wall, physical action, private outcome]

    def contrasts(self):
        return (self, *self.additional)


def contrast(view, encoded, played, rng, proposal=None):
    """Choose a legal alternative from public information before settlement.

    Return (kind, relative sampling weight, alternative). These initial
    priorities are heuristics, not estimates of the benefit of branching.
    """
    if proposal is not None:
        # Keep precisely the same RNG draws (even for singleton choice lists).
        kind, mask = map(int, proposal[:2])
        if not kind:
            return None
        if not mask:
            raise ValueError("empty WU PRISM contrast")
        options = [i for i in range(len(view.choices)) if mask & (1 << i)]
        if kind == 1:
            return view.choices[1].kind, 8, 0 if played else rng.choice(options)
        if kind == 2:
            return "riichi", 32, options[0]
        label, weight = {
            3: ("defense", 16),
            4: ("tenpai", 16),
            5: ("pressure", 3),
            6: ("discard", 1),
        }[kind]
        return label, weight, rng.choice(options)
    legal = np.flatnonzero(encoded.choices[:, 0]).tolist()
    if len(legal) < 2:
        return None
    if view.choices[0].kind == "pass":
        # One offer at a time. Passing can expose another offer in this engine.
        kind = view.choices[1].kind
        return kind, 8, 0 if played else rng.choice(legal[1:])
    tile = view.choices[played].tiles[0]
    if encoded.choices[played, 1]:
        other = next(
            i for i in legal if i != played and view.choices[i].tiles[0] == tile
        )
        return "riichi", 32, other
    options = [i for i in legal if i != played and view.choices[i].kind == "discard"]
    if not options:
        return None
    threats = [i for i in range(3) if view.seats[(view.seat + i + 1) % 4].reached]
    if threats:
        safety = encoded.safety if encoded.safety is not None else tile_safety(view)
        safe = (safety[:, threats] != 0).all(axis=1)
        hand = encoded.choices[:, 2] - 1
        opposite = [i for i in options if safe[hand[i]] != safe[hand[played]]]
        if opposite:
            # Compare push/fold at equal shanten if possible. Do not prescribe
            # the winner. Dangerous discards can be correct when chasing.
            if encoded.shape is not None:
                shanten = encoded.shape[hand, 0]
                same = [i for i in opposite if shanten[i] == shanten[played]]
                opposite = same or opposite
            return "defense", 16, rng.choice(opposite)
    if encoded.shape is not None:
        # Early self-play rarely wins. A comparison across the tenpai
        # boundary can also earn a nonzero signal on exhaustive draws.
        ready = encoded.shape[encoded.choices[:, 2] - 1, 2]
        boundary = [i for i in options if ready[i] != ready[played]]
        if boundary:
            return "tenpai", 16, rng.choice(boundary)
    # Avoid spending a trial just changing tsumogiri to an identical hand tile.
    different = [i for i in options if view.choices[i].tiles[0] // 4 != tile // 4]
    if not different:
        return None
    pressure = threats or any(
        len(p.melds) >= 2 for i, p in enumerate(view.seats) if i != view.seat
    )
    return (
        "pressure" if pressure else "discard",
        3 if pressure else 1,
        rng.choice(different),
    )


@dataclass
class Root:
    seed: int
    obs_id: int
    kind: str
    actions: tuple[int, ...]
    table: object
    nonce: int
    guard_tags: tuple[str, ...] = ()
    sampling: tuple = ()
    standing: Standing | None = None
    commitment: Commitment | None = None
    response_tags: tuple[str, ...] = ()


def risk_contrast(view, encoded, played, risk, proposal=None):
    """Same shanten and public safety, different predicted ron risk."""
    if proposal is not None:
        other = int(proposal[3])
        if other < 0:
            return None
        j, k = encoded.choices[[played, other], 2] - 1
        return abs(float(risk[k] - risk[j])), other
    if view.choices[played].kind != "discard" or len(view.history) < 16:
        return None
    if any(s.reached for s in view.seats):
        return None
    slots = encoded.choices[:, 2] - 1
    j = slots[played]
    pairs = []
    for i, c in enumerate(view.choices):
        if (
            not encoded.choices[i, 0]
            or c.kind != "discard"
            or c.tiles[0] // 4 == view.choices[played].tiles[0] // 4
        ):
            continue
        k = slots[i]
        if (
            encoded.shape[j, 0] != encoded.shape[k, 0]
            or encoded.safety[j].any()
            or encoded.safety[k].any()
        ):
            continue
        gap = abs(float(risk[k] - risk[j]))
        if gap > 0:
            pairs.append((gap, i))
    return max(pairs, default=None)


class Selector:
    """Weighted reservoir per match. Never draw from the actual game RNG."""

    def __init__(self, seed, budget, *, late_wins=False, prism=False):
        self.seed = seed
        self.rng = Random(f"mahjong-branches:{seed}")
        self.budget = budget
        self.saved = []
        self.late_wins = late_wins
        self.prism = prism
        self.finals = []
        self.required = False
        self.riichi_ankan = None
        self.riichi_ankan_seen = 0

    def offer_riichi_ankan(self, table, encoded, played):
        """Uniformly keep one optional closed kan across all reached seats."""
        if (
            len(table.choices) != 2
            or table.choices[0].kind != "pass"
            or table.choices[1].kind != "ankan"
            or not table.observation.seats[table.turn].reached
        ):
            return
        # Neither the ordinary reservoir nor the live policy shares this stream.
        self.riichi_ankan_seen += 1
        rng = Random(f"wu-riichi-ankan:{self.seed}:{self.riichi_ankan_seen}")
        if rng.randrange(self.riichi_ankan_seen) == 0:
            self.riichi_ankan = Root(
                self.seed,
                id(encoded),
                "riichi_ankan",
                (played, 1 - played),
                fork_table(table),
                rng.getrandbits(64),
            )

    def add_riichi_ankan(self, groups, counts):
        """Preserve all existing nominations, including an identical Q pair."""
        counts["riichi.ankan.matches"] += 1
        root, self.riichi_ankan = self.riichi_ankan, None
        if root is None:
            return
        counts["riichi.ankan.eligible"] += 1
        if any(r.obs_id == root.obs_id for group in groups for r in group):
            counts["riichi.ankan.collision"] += 1
            return
        groups[0].append(root)

    def apply_pick(self, table, encoded, played, decision):
        """Bind a native selection to a replay observation and immutable fork."""
        tag = int(decision[0])
        if not tag:
            return
        alt, erase, insert = map(int, decision[1:4])
        if tag == 8:
            kind = "final_" + table.choices[1].kind
        elif tag == 1:
            kind = table.choices[1].kind
        else:
            kind = ("riichi", "defense", "tenpai", "pressure", "discard", "belief")[
                tag - 2
            ]
        nonce = int(decision[4:6].view(np.uint64)[0])
        root = Root(
            self.seed, id(encoded), kind, (played, alt), fork_table(table), nonce
        )
        if tag == 8:
            self.finals.append(root)
            return
        if erase >= 0:
            self.saved.pop(erase)
        if insert < 0 or insert > len(self.saved) or len(self.saved) >= self.budget:
            raise RuntimeError("PRISM reservoir and replay have diverged")
        self.saved.insert(insert, (float(decision[6:].view(np.float64)[0]), root))

    def observe(
        self,
        table,
        encoded,
        played,
        logp=0.0,
        *,
        drill=None,
        risk=None,
        practice=False,
        proposal=None,
    ):
        if self.required:
            return
        if practice and drill is None:
            # The first meaningful learner decision of a shape/defense
            # exercise takes precedence over a fallback from another seat.
            pair = contrast(table.observation, encoded, played, self.rng, proposal)
            if pair is not None:
                kind, _, other = pair
                drill = (kind, (played, other))
        if drill:
            if practice:
                self.required = True
                self.saved.clear()
            # A fixed legal contrast, including when the sampled action is a
            # third choice. Neither branch is inserted into the PPO rollout.
            kind, actions = drill
            self.saved.append(
                (
                    2.0,
                    Root(
                        self.seed,
                        id(encoded),
                        kind,
                        actions,
                        fork_table(table),
                        self.rng.getrandbits(64),
                    ),
                )
            )
            return
        if self.prism:
            view = table.observation
            offer = view.choices[0].kind == "pass"
            kind = view.choices[1].kind if offer else "discard"
            if (
                kind in ("ron", "tsumo")
                and view.round_index >= table.board.num_round - 1
            ):
                # These roots never compete for or evict a general review.
                self.finals.append(
                    Root(
                        self.seed,
                        id(encoded),
                        "final_" + kind,
                        (played, 1 - played),
                        fork_table(table),
                        self.rng.getrandbits(64),
                    )
                )
                return
            critical = (
                bool(proposal[2])
                if proposal is not None
                else (
                    offer
                    or any(c.kind == "riichi" for c in view.choices)
                    or any(
                        s.reached for i, s in enumerate(view.seats) if i != view.seat
                    )
                )
            )
            # Screening only. Actual non-final coverage is lower after the
            # reservoir budget. This draw never touches the policy's RNG.
            if self.rng.random() >= (0.10 if critical else 0.02):
                return
        if risk is not None and self.budget >= 2:
            candidate = risk_contrast(
                table.observation, encoded, played, risk, proposal
            )
            if candidate is not None:
                gap, alt = candidate
                # Reserve at most one slot for the strongest disagreement.
                priority = 1 + gap / 4
                if not self.saved or self.saved[-1][0] < priority:
                    if self.saved and self.saved[-1][0] >= 1:
                        self.saved.pop()
                    if len(self.saved) == self.budget:
                        self.saved.pop(0)
                    self.saved.append(
                        (
                            priority,
                            Root(
                                self.seed,
                                id(encoded),
                                "belief",
                                (played, alt),
                                fork_table(table),
                                self.rng.getrandbits(64),
                            ),
                        )
                    )
                    return
        pair = contrast(table.observation, encoded, played, self.rng, proposal)
        if pair is None:
            return
        kind, weight, alternative = pair
        priority = self.rng.random() ** (1 / weight)
        # At most one reserved slot for a skipped or still-uncertain win.
        # In a two-action offer, exp(logp) is P(the sampled choice).
        # Release it once acceptance is reliable. Never consult the result.
        # The first exercise decision must survive even if the player
        # later sees another ron. Later offers can use the normal reservoir.
        exercise = self.late_wins and not self.saved and kind == "ron"
        reserve = (
            self.budget >= 2
            and kind in ("tsumo", "ron")
            and (played == 0 or logp < log(0.95))
        )
        if exercise:
            priority = 2
        elif reserve:
            priority += 1
            if self.saved and self.saved[-1][0] >= 1:
                if priority <= self.saved[-1][0]:
                    return
                self.saved.pop()
        if len(self.saved) == self.budget:
            if priority <= self.saved[0][0]:
                return
            self.saved.pop(0)
        root = Root(
            self.seed,
            id(encoded),
            kind,
            (played, alternative),
            fork_table(table),
            self.rng.getrandbits(64),
        )
        self.saved.append((priority, root))
        self.saved.sort(key=lambda item: item[0])


def finalize_match(selector, defense, tactics, rare, changes, counts, *, split):
    """Resolve duplicate candidates after the final settlement of one match."""
    base = [r for _, r in selector.saved] + selector.finals
    threats = defense.extra(selector, counts) if defense else []
    used = {r.obs_id for r in base + threats}
    folds = defense.sacrifice(used, counts) if defense and split else []
    used.update(r.obs_id for r in folds)
    extra = tactics.extra(used, counts, split=split) if tactics else []
    used.update(r.obs_id for r in extra)
    uncommon = rare.extra(used, counts) if rare else []
    if changes:
        used.update(r.obs_id for r in uncommon)
        for i, root in enumerate(extra):
            if root.kind in ("tactics_wide", "tactics_narrow"):
                extra[i] = changes.replace_width(root, used - {root.obs_id}, counts)
    return base, threats, folds, extra, uncommon


def rollout_budget(share, stats=None, previous=None):
    """Estimate branch rollouts per match from the last complete normal update.

    The cold-start estimate is specific to the first paired WU H100 log.
    Durations are stochastic, so the target is an expectation, never a cutoff
    inside a paired comparison.
    """
    if not share:
        return None
    if not stats:
        steps, duration = 1209.7, 26.79
    elif (
        stats.get("branch_steps")
        and stats.get("branch_rollouts")
        and stats.get("matches")
    ):
        steps = stats["env_steps"] / stats["matches"]
        duration = stats["branch_steps"] / stats["branch_rollouts"]
    else:
        return previous
    estimate = steps * share / ((1 - share) * duration)
    if previous is None:
        return estimate
    return (previous + estimate) * 0.5


def budgeted(groups, seed, repeats, budget):
    """Sample whole action sets. Final wins are always kept, even over budget."""
    if budget is None:
        return groups
    roots = [root for group in groups for root in group]
    rng = Random(f"wu-review-budget:{seed}")
    rng.shuffle(roots)
    roots.sort(key=lambda r: not r.kind.startswith("final_"))
    selected = set()
    for root in roots:
        cost = repeats * len(root.actions)
        if not root.kind.startswith("final_") and budget <= 0:
            break
        if (
            root.kind.startswith("final_")
            or budget >= cost
            or rng.random() < budget / cost
        ):
            selected.add(root.obs_id)
        budget -= cost
    return tuple([r for r in group if r.obs_id in selected] for group in groups)


def _wall_spec(root, trial):
    table = root.table
    game = table._state.game
    start, stop = getattr(
        table, "branch_wall_bounds", (game.tile_index, len(game.mahjong_tiles))
    )
    key = getattr(table, "branch_pair_seed", root.nonce)
    seed = Random(f"wc-wall-v1:{key}:{trial}").getrandbits(53)
    # If a protected curriculum suffix starts before the cursor, the
    # shufflable interval is empty, just like an empty Python slice.
    first = max(start, game.tile_index)
    return game.mahjong_tiles, first, max(first, stop), seed


def _paired(roots, repeats, pool, *, resident_only=False):
    if not backend_settings()[0] or any(
        hasattr(r.table._state.game, "shuffle_future") for r in roots
    ):
        return None
    specs = [_wall_spec(r, j) for r in roots for j in range(repeats)]
    walls = wu_wall.pairs(specs, pool=pool, resident_only=resident_only)
    if resident_only:
        return [(None, spec[-1]) for spec in specs]
    return (
        [(wall, spec[-1]) for wall, spec in zip(walls, specs, strict=True)]
        if specs
        else []
    )


@latency.timed("fork")
def fork_table(table):
    # Public observations and past actions are immutable. The rule engine
    # replaces history tuples on append and log entries are append-only.
    if isinstance(table, wu_table.Lane):
        return table.fork()
    from play.mahjong.table import Table

    if (
        type(table) is not Table
        or not backend_settings()[0]
        or table.player_history is not None
    ):
        return deepcopy(table)
    memo = {
        id(x): x
        for x in (
            table.observation,
            table.choices,
            table._state.history,
            table._state.previous,
        )
    }
    memo[id(table.log)] = table.log.copy()
    return deepcopy(table, memo)


def trial_wall(root, trial):
    """One future wall per paired trial, without touching the original game.

    The local engine draws tiles, kan indicators and ura from one lazy
    permutation. There is no fixed 14-tile dead wall to shuffle in isolation.
    """
    table = root.table
    game = table._state.game
    wall = game.mahjong_tiles.copy()
    start, stop = getattr(table, "branch_wall_bounds", (game.tile_index, len(wall)))
    key = getattr(table, "branch_pair_seed", root.nonce)
    seed = Random(f"wc-wall-v1:{key}:{trial}").getrandbits(53)
    if hasattr(game, "shuffle_future"):
        game.shuffle_future(wall, Random(seed))
    else:
        Random(seed).shuffle(wall[max(start, game.tile_index) : stop])
    return wall, seed


@torch.no_grad()
def evaluate(*args, **kwargs):
    """Synchronous reference and non-resident collectors."""
    for _ in trial_batches(*args, **kwargs):
        pass


def trial_batches(
    roots,
    repeats,
    model_for,
    predict,
    labels,
    counts,
    *,
    grp=None,
    rank_only=False,
    rank_utility=placement.BONUS,
    paired_walls=False,
    timer=None,
    notify=None,
    pipeline=False,
    coalesce=False,
    rollin=None,
    joined=False,
    rank_labels=False,
    all_seat_ranks=False,
    response_labels=False,
):
    """Run every arm to settlement, batching by frozen model across tables.

    Couple continuations by seat and decision count. Repetitions vary
    policy sampling and optionally the unused wall, never hidden hands.
    Nothing here appends PPO steps.
    """
    if rank_only and grp is None:
        raise ValueError("rank-only branches need a frozen GRP for unfinished matches")
    active = []
    steps = 0
    initial = []
    resident = bool(roots) and isinstance(roots[0].table, wu_table.Lane)
    scheduled_rng = resident and pipeline and predict is infer
    source_ids = {} if not resident and repeats > 1 and backend_settings()[0] else None
    walls = wu_wall.WallPool()
    paired = (
        _paired(roots, repeats, walls, resident_only=joined) if paired_walls else None
    )
    direct = joined and paired is not None
    wall_seeds = [[] for _ in roots]
    for index, root in enumerate(roots):
        for trial in range(repeats):
            if paired_walls:
                wall, seed = (
                    trial_wall(root, trial)
                    if paired is None
                    else paired[index * repeats + trial]
                )
                wall_seeds[index].append(seed)
            for arm, action in enumerate(root.actions):
                if direct:
                    # The immutable lane supplies opening metadata. Native banks
                    # hold the arm's own state and address the trial wall by ID.
                    active.append((index, trial, arm, root.table, None))
                    steps += 1
                    continue
                t = fork_table(root.table)
                if paired_walls:
                    # Install before play: ron may read ura immediately.
                    t._state.game.mahjong_tiles[:] = wall
                if paired is not None:
                    walls.slot[t._state.game] = index * repeats + trial
                if source_ids is not None:
                    source_ids[id(t)] = index
                initial.append((t, action))
                steps += 1
                streams = (
                    None
                    if scheduled_rng
                    else [Random(f"{root.nonce}:{trial}:{s}") for s in range(4)]
                )
                active.append((index, trial, arm, t, streams))

    if paired is None:
        walls.reset(t for t, _ in initial)
    schedule = None
    if active and resident:
        if direct:
            engine = wu_table.Engine(
                [r.table for r in roots],
                walls,
                branch_sources=[row[0] for row in active],
            )
        else:
            engine = wu_table.Engine((t for t, _ in initial), walls)
        if pipeline and predict is infer:
            schedule = TrialSchedule(
                engine,
                active,
                roots,
                model_for,
                rotate=bool(coalesce and rolling.enabled()),
                rollin=rollin,
                paired_rng=True,
                trial_walls=direct,
            )
    trial_trace = response_labels and resident and active and predict is infer
    if trial_trace:
        wu_link.begin_trials(engine, [roots[i].actions[a] for i, _, a, *_ in active])
    if rollin is not None and active and schedule is None:
        raise ValueError("WU roll-in requires the resident PRISM schedule")
    device_moves = pipeline and resident and engine.cuda
    if joined:
        if schedule is None or schedule.rng is None or schedule.rolling is None:
            raise ValueError("joined PRISM requires a rolling schedule with device RNG")
        from experiments.mahjong_wu_branches import transition

        transition(engine, schedule.arm_jobs(roots))
        schedule.branch_steps = steps
        yield schedule
        # The pool retires a complete wave before returning its original banks.
        steps = schedule.branch_steps
        # The schedule still references the lanes for terminal UMA rules.
        active = []
    elif device_moves:
        if schedule is not None:
            commit = engine.defer_jobs(
                *zip(*initial, strict=True), schedule.arm_jobs(roots)
            )
            schedule.advance()
        else:
            commit = engine.prepare(*zip(*initial, strict=True), deferred=True)
        yield steps
        commit()
        del commit
    else:
        wu_turn.play_batch(initial, walls=walls, roots=source_ids)
        if schedule is not None:
            schedule.advance()
    initial.clear()
    root_steps = [len(r.actions) * repeats for r in roots]
    width = max((len(r.actions) for r in roots), default=2)
    totals = [[0] * width for _ in roots]
    scores = (
        []
        if schedule is not None
        else [[[0.0] * width for _ in range(repeats)] for _ in roots]
    )
    settled = {} if rank_labels else None
    final_slots = {} if trial_trace and schedule is None else None
    pending = []
    previous_steps = steps if device_moves else 0
    while active:
        if timer:
            timer.switch("environment")
        if schedule is not None:
            groups, moves, n = schedule.batches()
            if not n and not groups:
                if schedule.rolling:
                    schedule.rolling.finish()
                break
            steps += n
            next_active = active
        else:
            groups = defaultdict(list)
            next_active = []
            moves = []
            for row in active:
                index, trial, arm, t, streams = row
                if t.phase != "play":
                    seat = roots[index].table.turn
                    if final_slots is not None:
                        final_slots[t.slot // 2] = t.slot
                    if rank_labels and arm:
                        start = (t.board.oya - t.board.current_round) % 4
                        settled[index, arm, trial] = placement.trial_code(
                            t.scores(),
                            seat,
                            start,
                            t.result["points"] is not None,
                            all_seat_ranks,
                        )
                    totals[index][arm] += t.result["delta"][seat]
                    scores[index][trial][arm] = t.result["delta"][seat]
                    if grp is not None:
                        if t.result["points"] is not None:
                            # The engine has already awarded all deposits and placement.
                            scores[index][trial][arm] = (
                                rank_utility[placement.index(t.scores(), seat)]
                                if rank_only
                                else 1000 * t.result["points"][seat]
                            )
                            counts["branch_grp_terminal"] += 1
                        else:
                            board = [
                                t.board.num_round,
                                t.result["next_round"],
                                t.result["next_honba"],
                                *t.scores(),
                            ]
                            pending.append((index, trial, arm, seat, board))
                    continue
                next_active.append(row)
                root_steps[index] += 1
                steps += 1
                if len(t.choices) == 1:
                    moves.append((t, 0))
                else:
                    model = model_for(roots[index].seed, t.turn)
                    groups[model].append((t, streams[t.turn].random()))
        submitted = []
        waiting = []
        for key, group in groups.items():
            draft = isinstance(key, tuple)
            model = key[0] if draft else key
            lanes = [t for t, _ in group] if resident else None
            dispatch = (
                wu_resident.Dispatch(lanes)
                if resident
                and predict is infer
                and (
                    trial_trace
                    or lanes[0].pool.cuda
                    or wu_inputs.enabled(lanes[0].pool)
                    or rollin is not None
                )
                else None
            )
            if dispatch is not None:
                dispatch.link_previews = True
                dispatch.device_inputs = (
                    wu_inputs.enabled(dispatch.pool) and not backend_settings()[1]
                )
                dispatch.pipeline = pipeline
                dispatch.joint = coalesce and dispatch.device_inputs and pipeline
                if dispatch.joint and schedule and schedule.rolling:
                    dispatch.preview_stage = "draft" if draft else "ready"
                if schedule is not None:
                    dispatch.rollin = schedule.selections.get(key)
                    routes = schedule.routes[key]
                    dispatch.routes = (
                        routes.numpy()
                        if torch.is_tensor(routes) and not routes.is_cuda
                        else routes
                    )
                    dispatch.planned = schedule.layouts.get(key)
                    if schedule.planned is not None and schedule.planned.fronts:
                        from vlm_rl.envs.mahjong.wt_batch import prefetch_inputs

                        dispatch.front = schedule.planned.fronts.pop(
                            key[1] if draft else schedule.models.index(model)
                        )
                        prefetch_inputs(model, dispatch)
            obs = encode_batch(
                model,
                (t.observation for t, _ in group),
                tables=lanes,
                dispatch=dispatch,
            )
            draws = (
                schedule.draws[key]
                if schedule is not None and schedule.rng is not None
                else [u for _, u in group]
            )
            if getattr(dispatch, "joint", False):
                request = joint.Request(
                    model,
                    obs,
                    dispatch,
                    rolling=schedule.rolling if schedule else None,
                    draft=draft,
                )
                waiting.append((request, draws))
                continue
            batch = predict(
                model,
                obs,
                draws,
                False,
                actor_only=True,
                **({"dispatch": dispatch} if dispatch is not None else {}),
            )
            if dispatch is not None and pipeline and callable(batch):
                submitted.append((dispatch, batch))
                continue
            if dispatch is not None:
                _commit_branch(dispatch, batch)
                continue
            for (t, _), (action, *_) in zip(group, batch, strict=True):
                moves.append((t, action))
        staged = bool(waiting)
        if waiting:
            yield joint.Pending(
                steps - previous_steps,
                [j for j, _ in waiting],
                schedule.limit if schedule is not None else len(next_active),
            )
            for work, draws in waiting:
                if work.draft:
                    continue
                batch = predict(
                    work.model,
                    work.obs,
                    draws,
                    False,
                    actor_only=True,
                    dispatch=work.dispatch,
                )
                if callable(batch):
                    submitted.append((work.dispatch, batch))
                else:
                    _commit_branch(work.dispatch, batch)
            waiting.clear()
            del work, obs
        forced = None
        if device_moves and moves:
            if schedule is not None:
                forced = engine.defer_jobs(*zip(*moves, strict=True), schedule.forced)
            else:
                forced = engine.prepare(*zip(*moves, strict=True), deferred=True)
        if schedule is not None and device_moves:
            schedule.advance()
        if pipeline and (staged or steps > previous_steps):
            # Keep all per-seat RNGs and the paired wall private to this wave.
            # Another wave or the live tables can issue work before our D2H wait.
            yield steps - previous_steps
        for dispatch, receive in submitted:
            _commit_branch(dispatch, receive())
        if forced is not None:
            forced()
        else:
            wu_turn.play_batch(moves, walls=walls)
        if schedule is not None and not device_moves:
            schedule.advance()
        active = next_active
        if timer:
            timer.switch("other")
            timer.batch(steps - previous_steps)
        previous_steps = steps
        if notify:
            notify(pending_steps=steps)

    if not roots:
        return
    outcomes = None
    if trial_trace:
        slots = (
            schedule.slot
            if schedule is not None
            else torch.tensor(
                [final_slots[i] for i in range(len(engine.trials))],
                device=torch.as_tensor(engine.states).device,
            )
        )
        pending_outcomes, outcomes = wu_link.finish_trials(engine, slots)
    means = None
    if schedule is not None:
        ready, metrics = schedule.outcomes(
            grp,
            rank_only,
            rank_utility,
            repeats,
            counts,
            deferred=True,
            with_cost=True,
            rank_labels=rank_labels,
            all_seat_ranks=all_seat_ranks,
        )
        if ready is not None:
            # Permit another PRISM wave or a live tick to run while the small
            # result archive travels to the accounting code on the copy stream.
            yield 0
            wu_review.wait_report(ready, "prism_outcomes_wait_ns")
        totals = metrics[:, :2].long().tolist()
        means = metrics[:, 2].tolist()
        trials_by_root = metrics[:, 3 : 3 + repeats].tolist()
        costs = metrics[:, -2:].long().tolist()
        if rank_labels:
            ranks = metrics[:, 3 + repeats : -2].long().tolist()
    else:
        device = backend_settings()[0] or "cpu"
        # Retain float64 subtraction for paired point gaps, including mixed
        # terminal / unfinished trials. Only copy the final trial gaps to labels.
        rewards = torch.as_tensor(scores, dtype=torch.float64, device=device)
        if pending:
            # Average the predictions, not the boards. Rank changes are nonlinear.
            boards = torch.tensor([row[-1] for row in pending], device=device)
            values = mahjong_grp.placement(grp, boards, rank_utility)
            if not rank_only:
                values = boards[:, 3:] - 25000 + values
            indices = torch.tensor([row[:4] for row in pending], device=device)
            i, j, a, seat = indices.unbind(1)
            rewards[i, j, a] = values.gather(1, seat[:, None]).flatten().double()
            counts["branch_grp_predicted"] += len(pending)
        # Flatten only genuine alternatives, never padded entries.
        pairs = [(i, j) for i, r in enumerate(roots) for j in range(1, len(r.actions))]
        totals = [(totals[i][0], totals[i][j]) for i, j in pairs]
        by_root = (rewards[..., 1:] - rewards[..., :1]).transpose(1, 2).tolist()
        trials_by_root = [by_root[i][j - 1] for i, j in pairs]
        if rank_labels:
            ranks = [[settled[i, j, t] for t in range(repeats)] for i, j in pairs]

    if outcomes is not None:
        if pending_outcomes is not None:
            wu_review.wait_report(pending_outcomes, "prism_outcomes_wait_ns")
        counts["prism_response_trials"] += len(outcomes)
        outcomes = outcomes.numpy()
    if rank_labels:
        counts["prism_hand_rank_trials"] += len(ranks) * repeats
        counts["prism_final_rank_trials"] += sum(
            bool(x & 4) for row in ranks for x in row
        )
    counts["branch_steps"] += steps
    counts["branch_rollouts"] += sum(len(r.actions) for r in roots) * repeats
    counts["branch_pairs"] += len(roots)
    cursor = offset = 0
    for i, root in enumerate(roots):
        comparisons = []
        if schedule is not None:
            # The first arm is shared by every alternative of this root.
            root_steps[i] = costs[cursor][0]
        for other in root.actions[1:]:
            if schedule is not None:
                root_steps[i] += costs[cursor][1]
            played, alt = totals[cursor]
            trials = tuple(trials_by_root[cursor])
            if len(trials) > 1:
                counts["prism_repeated_contrasts"] += 1
                counts["prism_sign_reversals"] += int(min(trials) < 0 < max(trials))
            gap = means[cursor] if means is not None else sum(trials) / repeats
            cursor += 1
            if grp is not None and not comparisons:
                old_gap = (alt - played) / repeats
                counts["branch_grp_ties_broken"] += int(old_gap == 0 and gap != 0)
                counts["branch_grp_reversed"] += int(old_gap * gap < 0)
            comparisons.append(
                Comparison(
                    root.actions[0],
                    other,
                    gap,
                    root.kind,
                    trials,
                    root.seed,
                    tuple(wall_seeds[i]),
                    rank_trials=tuple(ranks[cursor - 1]) if rank_labels else (),
                )
            )
        end = offset + repeats * len(root.actions)
        first = replace(
            comparisons[0],
            response_trials=outcomes[offset:end].tobytes()
            if outcomes is not None
            else b"",
            additional=tuple(comparisons[1:]),
            effect_tags=effect.tags(root),
        )
        offset = end
        labels["branch", root.obs_id] = first
        if first.additional:
            counts["branch_extra_actions"] += len(first.additional)
            counts["branch_wide_roots"] += 1
            counts["branch_extra_best"] += int(
                max(c.gap for c in first.additional) > max(0, first.gap)
            )
        # Preserve primary-pair diagnostics across wide and paired runs.
        trials, gap = first.trial_gaps, first.gap
        if paired_walls:
            counts["branch_wall_trials"] += len(trials)
            counts["branch_wall_reversals"] += int(min(trials) < 0 < max(trials))
        counts["branch_kind." + root.kind] += 1
        if root.kind == "riichi_ankan":
            # Pair gaps are alternative minus played. Pass is action zero.
            delta = gap if first.played == 0 else -gap
            outcome = "kan" if delta > 0 else "pass" if delta < 0 else "tie"
            counts["riichi.ankan.better." + outcome] += 1
            counts["riichi.ankan.gap"] += delta
        if root.sampling:
            from vlm_rl.envs.mahjong.wu_contrasts import account

            account(root, comparisons, counts)
        if root.standing is not None:
            root.standing.account(root, comparisons, counts)
        if root.commitment is not None:
            root.commitment.account(root, comparisons, counts)
        if root.response_tags:
            response.record(counts, first, root.response_tags)
        if root.guard_tags:
            for tag in root.guard_tags:
                counts["defense.executed." + tag] += 1
            counts["defense.mix_actions"] += len(root.actions)
            counts[
                "defense.mix_"
                + ("retreat" if gap > 0 else "advance" if gap < 0 else "tie")
            ] += 1
        prefix = "prism_kind." + root.kind + "."
        counts[prefix + "steps"] += root_steps[i]
        counts[prefix + "trials"] += len(root.actions) * repeats
        counts[prefix + "changed"] += int(any(c.gap != 0 for c in comparisons))
        counts[prefix + "alt_better"] += int(any(c.gap > 0 for c in comparisons))
        if repeats > 1:
            counts[prefix + "repeated"] += 1
            counts[prefix + "consistent"] += int(
                any(min(c.trial_gaps) > 0 for c in comparisons)
            )
            counts[prefix + "reversed"] += int(
                any(min(c.trial_gaps) < 0 < max(c.trial_gaps) for c in comparisons)
            )
        if root.kind.startswith(("prediction_", "control_")):
            cohort = "prediction_prism." + root.kind.split("_", 1)[0]
            counts[cohort + ".roots"] += 1
            counts[cohort + ".trials"] += len(root.actions) * repeats
            counts[cohort + ".changed"] += int(any(c.gap != 0 for c in comparisons))
            counts[cohort + ".alt_better"] += int(any(c.gap > 0 for c in comparisons))
        counts["branch_alt_better"] += int(gap > 0)
        counts["branch_ties"] += int(gap == 0)
        counts["branch_abs_gap"] += abs(gap)


def _commit_branch(dispatch, batch):
    reports = dispatch.finish(batch)
    for t, (action, *_) in zip(dispatch.tables, batch, strict=True):
        t.commit(action, reports.pop(id(t)))


def waves(roots, limit):
    """Use the budget in concurrent actions, never splitting a root."""
    offset = used = 0
    for i, root in enumerate(roots):
        if used and used + len(root.actions) > limit:
            yield offset, roots[offset:i]
            offset = i
            used = 0
        used += len(root.actions)
    if used:
        yield offset, roots[offset:]


class PairedPipeline:
    """Run finalized PRISM pairs between live ticks on the same frozen policies.

    The CPU reviewer publishes one whole match at a time in FIFO order. Only
    the collector advances generators or touches CUDA. With a known number
    of sources, completed review batches can seal a short wave before join.
    Cuts follow the producer's ordered publications, never polling time.
    """

    def __init__(
        self,
        limit,
        run,
        *,
        repeats=1,
        refill=False,
        sources=0,
        arm_budget=0,
        joined=False,
        refill_parts=3,
    ):
        if refill_parts not in (3, 4):
            raise ValueError("PRISM refill_parts must be 3 or 4")
        self.refill_parts = refill_parts
        self.pool = None
        if joined:
            from experiments.mahjong_wu_branches import Pool

            self.pool = Pool()
        self.inbox = SimpleQueue()
        self.waiting = deque()
        self.active = deque()
        self.staged = []
        self.width = max(1, limit // 2)
        self.capacity = min(2, limit)
        self.repeats = repeats
        # Small practice packs can have more than two actions per root.
        # Limit their wave width separately from the actual device budget.
        self.budget = arm_budget or limit * 2 * repeats
        # Keep the old active-arm limit even when replacing finished lanes.
        # Bound the number of retained tables/archives when there are stragglers.
        self.overlap = sources > 0
        self.max_waves = (
            (8 if self.overlap else 2 + int(refill)) if self.capacity == 2 else 1
        )
        self.dense = self.overlap and self.width >= 16 and accel.enabled("REFILL")
        self.draining = False
        self.remaining = sources
        self.published = 0
        self.next_cut = min(self.width // 4, sources // 4)
        self.cuts = deque()
        self.early_waves = self.early_roots = 0
        self.live = {}
        self.resident = {}
        self.blocked = self.idle = self.queued_budget = 0
        self.peak = self.refills = self.waves = 0
        self.run = run
        self.launched = self.completed = self.live_steps = self.pending_steps = 0

    @property
    def running(self):
        return sum(self.live.values())

    def publish(self, groups):
        roots = tuple(r for group in groups for r in group)
        self.published += len(roots)
        self.inbox.put(roots)
        if self.overlap:
            # Each match publishes once, including those without a candidate.
            # A reserved practice decision closes its source at the first offer.
            self.remaining -= 1
            if self.remaining < 0:
                raise RuntimeError("duplicate PRISM source")
            if not self.remaining:
                self.end_batch()

    def end_batch(self):
        """Producer only. Shrink the last few waves at logical batch boundaries."""
        if not self.overlap or self.remaining > self.next_cut:
            return
        self.inbox.put(None)
        self.next_cut = self.remaining // 4 if self.remaining else -1

    def requests(self):
        if self.pool is not None:
            yield from self.pool.requests
        for _, pending in self.staged:
            yield from pending.requests

    @latency.timed("joint")
    def flush(self, live=()):
        if not self.staged and not live and self.pool is None:
            return
        joint.resolve([*live, *self.requests()])
        if self.pool is not None:
            self.pool.flush()
        for wave, pending in self.staged:
            if next(wave, None) != pending.steps:
                raise RuntimeError("unbalanced joint PRISM turn")
        self.staged.clear()

    def _admit(self, drain):
        while True:
            try:
                item = self.inbox.get_nowait()
            except Empty:
                break
            if item is not None:
                self.waiting.extend(item)
            elif self.waiting:
                end = self.launched + len(self.waiting)
                if not self.cuts or end > self.cuts[-1]:
                    self.cuts.append(end)
        if drain and not self.draining and not self.remaining:
            self.draining = True
            accel.finish_live()
            # After all producers have joined, only the not-yet-started roots
            # can be reordered. Keep each root's actions, RNGs and walls intact.
            # Group similar public wall lengths so a single long trial doesn't
            # hold the finished lanes of many short trials in resident storage.
            if (
                self.dense
                and self.waiting
                and all(
                    isinstance(getattr(r, "table", None), wu_table.Lane)
                    for r in self.waiting
                )
            ):
                self.waiting = deque(
                    sorted(self.waiting, key=lambda r: r.table.remaining, reverse=True)
                )
                # Producer cuts only release short waves before the join.
                self.cuts.clear()
                accel.count("prism_sorted_roots", len(self.waiting))
        while len(self.active) < self.max_waves and self.waiting:
            topping_up = len(self.active) >= self.capacity
            until = self.cuts[0] - self.launched if self.cuts else None
            # Start with two dense waves. Then admit smaller refills
            # instead of waiting for half of all arms to finish. Base the
            # cut on the FIFO position rather than a racing completion count.
            target = 2 * self.width
            if self.overlap and self.width >= 4 and self.waves >= 2:
                target = 4 * self.width // (self.refill_parts if self.dense else 3)
                if self.dense and not drain and self.waves < 6:
                    # Small initial refills share inference with live games.
                    # Later, keep fixed waves to amortize admissions and
                    # settlement even when their transitions run together.
                    target = self.width
            if (
                topping_up
                and until is None
                and not drain
                and (self.running + target * self.repeats > self.budget)
            ):
                accel.count("prism_block_live")
                break
            # Charge actual arms against the historical two-action capacity.
            # Never split one root across waves or duplicate its anchor.
            n = used = 0
            for root in self.waiting:
                cost = len(getattr(root, "actions", (0, 1)))
                if n and used + cost > target:
                    break
                used += cost
                n += 1
                if used >= target or n == until:
                    break
            short = used < target and n == until
            if not drain and not short and used < target and n == len(self.waiting):
                accel.count("prism_block_roots")
                break
            size = used * self.repeats
            if (
                (topping_up or self.overlap)
                and self.running
                and self.running + size > self.budget
            ):
                accel.count("prism_block_live")
                break
            # Finished arms retain their wall and roll-in offsets until
            # settlement of the whole wave. Bound that storage separately.
            if (
                self.overlap
                and self.resident
                and sum(self.resident.values()) + size > 2 * self.budget
            ):
                accel.count("prism_block_resident")
                break
            if n == until:
                self.cuts.popleft()
            if short and not drain:
                self.early_waves += 1
                self.early_roots += n
            roots = [self.waiting.popleft() for _ in range(n)]
            wave = self.run(roots)
            self.live[wave] = size
            self.resident[wave] = size
            self.peak = max(self.peak, self.running)
            self.refills += int(topping_up)
            self.active.append((wave, n, 0))
            self.waves += 1
            self.launched += n

    def tick(self, *, drain=False):
        """Stage each admitted wave exactly once before a shared inference."""
        self._admit(drain)
        if self.waiting:
            if len(self.active) == self.max_waves:
                accel.count("prism_block_waves")
            accel.count("prism_queued_budget", self.budget)
            accel.count("prism_queued_live", self.running)
            self.queued_budget += self.budget
            self.idle += max(0, self.budget - self.running)
            self.blocked += int(self.running * 2 < self.budget)
        if not self.active:
            return None
        timer = latency.current()
        if timer and timer.phase:
            timer.native["prism_ticks"] += 1
            timer.native["prism_wave_steps"] += len(self.active)
        if self.pool is not None:
            self.pool.receive()
        return sum(self._step(drain) for _ in range(len(self.active)))

    def advance(self, *, drain=False):
        self._admit(drain)
        if not self.active:
            return None
        return self._step(drain)

    @latency.timed("prism_wave")
    def _step(self, drain):
        wave, n, issued = self.active.popleft()
        schedule = self.pool.active.get(wave) if self.pool is not None else None
        if schedule is not None:
            steps = schedule.moved
            schedule.branch_steps += steps
            self.live[wave] = schedule.limit
            if not schedule.limit:
                # Pool.flush returns the final banks before settlement resumes.
                del self.pool.active[wave]
        else:
            steps = next(wave, None)
        if steps is None:
            del self.live[wave]
            del self.resident[wave]
            self.completed += n
            self.pending_steps -= issued
            return 0
        if isinstance(steps, TrialSchedule):
            self.pool.active[wave] = steps
            steps = steps.limit
        elif schedule is not None:
            pass  # Already counted including preview-only lanes.
        elif isinstance(steps, joint.Pending):
            self.staged.append((wave, steps))
            self.live[wave] = steps.live if steps.live is not None else steps.steps
            steps = steps.steps
        else:
            # The first CPU-only yield can also include the forced root move.
            self.live[wave] = min(self.live[wave], steps)
        self.pending_steps += steps
        if not drain:
            self.live_steps += steps
        self.active.append((wave, n, issued + steps))
        return steps


@torch.no_grad()
def review_before(
    policy,
    paths,
    supervision,
    *,
    tempo_gain=None,
    scale=None,
    batch_size=None,
    practice=False,
    audit_batches=None,
    metrics=None,
):
    """Freeze pre-update scores for measured roots, preferring the live decision."""
    rows = [
        (s, comparison)
        for path in paths
        for s in path.steps
        if (comparison := supervision.get(("branch", id(s.obs)))) is not None
    ]
    if not rows:
        return None
    # Keep the original order and freeze every TEMPO target before PPO. Only
    # the compact, measured rows need batching, not a second rollout lookup.
    previous, entropy, legal = [], [], []
    limit = batch_size or len(rows)
    if metrics is not None:
        metrics["prism_review_reused"] = 0
    for start in range(0, len(rows), limit):
        part = rows[start : start + limit]
        old, uncertainty, counts = _review_batch(
            policy,
            part,
            supervision,
            tempo_gain,
            scale,
            practice,
            audit_batches,
            metrics,
        )
        rows[start : start + limit] = part
        previous.extend(old)
        entropy.extend(uncertainty)
        legal.extend(counts)
    return rows, previous, entropy, legal


def _review_batch(
    policy, rows, supervision, tempo_gain, scale, practice, audit_batches, metrics
):
    obs = [s.obs for s, _ in rows]
    cached = None
    inputs = None
    if (
        not practice
        and isinstance(obs[0], wu_rollout.Row)
        and obs[0].bank.review is not None
    ):
        inputs = policy._inputs(obs)
        cached = wu_rollout.review_scores(obs, inputs[2])
        if cached is not None and metrics is not None:
            metrics["prism_review_reused"] += len(obs)
    if tempo_gain is None:
        logits = policy.action_logits(obs) if cached is None else cached[0]
    else:
        if not (0 < tempo_gain <= 1 and scale and scale > 0):
            raise ValueError("invalid TEMPO gain or Q scale")
        # Freeze once before the first PPO minibatch. Retain the unsmoothed
        # observations for actor preference, audits and review selection.
        if inputs is None:
            inputs = policy._inputs(obs)
        central = getattr(policy, "central", None) is not None
        vectors = central and not practice
        kwargs = (
            ({"practice": True} if practice else {"vector_q": True}) if central else {}
        )
        if cached is None:
            logits, _, q = policy(inputs, action_values=True, **kwargs)
        else:
            logits, q = cached
        audit = None
        if getattr(policy, "decision_tokens", False):
            # One bounded read per review batch. The learner still uses only
            # the acting seat's Q for TEMPO and never consumes these records.
            q_all = q if vectors else q.unsqueeze(-1)
            q = q_all[..., 0]
            preferred = q.masked_fill(~logits.isfinite(), -torch.inf).argmax(-1)
            from experiments.mahjong_wu_diagnostics import ReviewBatch

            audit = ReviewBatch(
                inputs,
                logits.softmax(-1),
                q_all,
                observations=obs if audit_batches is not None else None,
            )
            preferred = preferred.tolist()
            if audit_batches is not None:
                audit_batches.append(audit)
        indices = [
            (i, c.alternative, c.played)
            for i, (_, pair) in enumerate(rows)
            for c in pair.contrasts()
        ]
        ix, alt, base = torch.tensor(indices, device=q.device).unbind(1)
        priors = iter(((q[ix, alt] - q[ix, base]) * scale).tolist())
        for i, (step, pair) in enumerate(rows):
            updated_group = [
                replace(
                    c, q_target_gap=(1 - tempo_gain) * next(priors) + tempo_gain * c.gap
                )
                for c in pair.contrasts()
            ]
            updated = replace(updated_group[0], additional=tuple(updated_group[1:]))
            if audit is not None:
                detail = {"q_top": preferred[i]}
                if audit_batches is None:
                    detail.update(audit.detail(i, preferred[i]))
                updated = replace(updated, audit=detail)
            supervision["branch", id(step.obs)] = updated
            rows[i] = (step, updated)
    # Compare like decision types. Padding and masked duplicate tile copies
    # do not count as legal options. A forced choice has zero uncertainty.
    n = logits.isfinite().sum(-1)
    entropy = torch.distributions.Categorical(logits=logits).entropy()
    normalized = entropy / n.clamp_min(2).log()
    return logits.argmax(-1).tolist(), normalized.clamp(0, 1).tolist(), n.tolist()


@torch.no_grad()
def review_after(policy, review, *, batch_size=None, audit_batches=None):
    """Separate sampled mistakes, changes in argmax, and pairwise outcomes."""
    if review is None:
        return {}
    rows, previous, entropy, legal = review
    # Read the compact decisions once instead of stalling every GPU batch.
    current = []
    limit = batch_size or len(rows)
    for i in range(0, len(rows), limit):
        logits = policy.action_logits([s.obs for s, _ in rows[i : i + limit]])
        top = logits.argmax(-1)
        if audit_batches:
            batch = audit_batches[i // limit]
            picked = batch.arena_pick(logits.float().softmax(-1))
            top = torch.stack((top, batch.arena_before, picked), dim=1)
        current.append(top)
    current = torch.cat(current).tolist()
    stats = defaultdict(float)
    records = []
    for (step, pair), old, new, h, count in zip(
        rows, previous, current, entropy, legal, strict=True
    ):
        if audit_batches:
            new, arena_before, arena_after = new
            effect.account(stats, pair, step.action, arena_before, arena_after)
        else:
            effect.account(stats, pair, step.action, old, new)
        prefix = f"review.{pair.kind}."
        stats[prefix + "compared"] += 1
        stats[prefix + "argmax_changed"] += int(old != new)
        actions = (pair.played, pair.alternative)
        record = {
            "seed": pair.seed,
            "kind": pair.kind,
            "legal": count,
            "entropy": h,
            "sample": step.action,
            "before": old,
            "after": new,
            "actions": actions,
            "gaps": pair.trial_gaps,
            **(
                {
                    "additional": [
                        {
                            "action": c.alternative,
                            "gaps": c.trial_gaps,
                            "q_target_gap": c.q_target_gap,
                        }
                        for c in pair.additional
                    ]
                }
                if pair.additional
                else {}
            ),
            **({"wall_seeds": pair.wall_seeds} if pair.wall_seeds else {}),
            **(
                {"q_target_gap": pair.q_target_gap}
                if pair.q_target_gap is not None
                else {}
            ),
            "review": False,
        }
        if pair.audit is not None:
            from experiments.mahjong_wu_diagnostics import q_outcomes

            q_outcomes(stats, record, pair)
        records.append(record)
        if step.action in actions:
            gap = pair.gap if step.action == pair.played else -pair.gap
            stats[prefix + "sample_compared"] += 1
            stats[prefix + "sample_outperformed"] += int(gap > 0)
        # A prescribed pair sometimes excludes the policy's top action.
        # Do not infer regret against an unmeasured action or a tied pair.
        if old in actions and pair.gap:
            winner = actions[int(pair.gap > 0)]
            stats[prefix + "decisive"] += 1
            if old != winner:
                stats[prefix + "misses"] += 1
                stats[prefix + "miss_gap"] += abs(pair.gap)
                stats[prefix + "switched_to_winner"] += int(new == winner)
                # Even across walls the opponents' hands remain fixed.
                # No call, reward change or automatic imitation follows.
                if (
                    old == new
                    and len(pair.trial_gaps) >= 2
                    and all(d * pair.gap > 0 for d in pair.trial_gaps)
                ):
                    stats[prefix + "persistent"] += 1
                    record["review"] = True
    return dict(
        stats,
        branch_reviews=records,
        prism_effect_version=effect.VERSION,
        prism_effect_declare_first=bool(audit_batches),
    )


def placement_bank(steps, supervision, device, *, responses=False):
    """Keep repeated rank labels sparse. Only observations with PRISM get trial rows."""
    roots, trials, comparisons = [], [], []
    for i, step in enumerate(steps):
        pair = supervision.get(("branch", id(step.obs)))
        if pair is not None and pair.rank_trials:
            roots.append(i)
            if responses:
                comparisons.append(pair)
            trials.append(
                [
                    (c.alternative, rank)
                    for c in pair.contrasts()
                    for rank in c.rank_trials
                ]
            )
    if not roots:
        return (None, None, None) if responses else (None, None)
    index = np.zeros(len(steps), dtype=np.int32)
    index[roots] = np.arange(1, len(roots) + 1)
    # Index zero is the common empty row. A missing trial is not first place.
    packed = np.full((len(roots) + 1, max(map(len, trials)), 2), -1, dtype=np.int16)
    for i, row in enumerate(trials, 1):
        packed[i, : len(row)] = row
    result = (
        torch.from_numpy(index).to(device, non_blocking=True),
        torch.from_numpy(packed).to(device, non_blocking=True),
    )
    if responses:
        from vlm_rl.envs.mahjong import wu_trial_loss

        return *result, wu_trial_loss.bank(comparisons, device)
    return result


def comparison_bank(steps, supervision, device):
    """Upload only tested pairs once per rollout, then shuffle with the PPO indices."""
    return _pack_comparisons(
        (
            (i, supervision.get(("branch", id(step.obs))))
            for i, step in enumerate(steps)
        ),
        len(steps),
        device,
    )


def _pack_comparisons(indexed, length, device):
    rows = []
    n = width = 0
    for i, pair in indexed:
        if pair is None:
            continue
        n += 1
        width = max(width, 1 + len(pair.additional))
        for j, c in enumerate(pair.contrasts()):
            rows.append(
                (
                    i,
                    j,
                    c.played,
                    c.alternative,
                    c.gap,
                    c.gap if c.q_target_gap is None else c.q_target_gap,
                    1,
                )
            )
    if not rows:
        return None, 0
    sparse = torch.tensor(rows, dtype=torch.float64).to(device, non_blocking=True)
    table = sparse.new_zeros((length * width, 5))
    table.index_copy_(
        0, sparse[:, 0].long() * width + sparse[:, 1].long(), sparse[:, 2:]
    )
    return (table if width == 1 else table.view(length, width, 5)), n


def _wide_loss(values, comparisons, *, scale=None):
    if not torch.is_tensor(comparisons):
        if not any(c is not None and c.additional for c in comparisons):
            return None
        comparisons, _ = _pack_comparisons(
            enumerate(comparisons), len(comparisons), values.device
        )
    if comparisons.ndim == 2:
        return None
    # Normalize once per selected observation, including ties. A pass against
    # three distinct chi choices has the same total weight as a binary offer.
    n, width, _ = comparisons.shape
    left, right = (
        values.gather(1, comparisons[..., :2].long().reshape(n, -1))
        .view(n, width, 2)
        .unbind(-1)
    )
    valid = comparisons[..., 4].bool()
    count = valid.sum(1).clamp_min(1)
    gap = comparisons[..., 2 if scale is None else 3].to(values.dtype)
    keep = valid & gap.ne(0) if scale is None else valid
    margin = right.masked_fill(~keep, 0) - left.masked_fill(~keep, 0)
    if scale is None:
        terms = (gap.abs() / 8000).clamp_max(1) * F.softplus(-gap.sign() * margin)
    else:
        terms = (margin - gap / scale).square()
    return (terms.sum(1) / count).sum()


def _pair_differences(values, comparisons, *, critic):
    # Both indices of an absent row are zero. Clear their scores *before*
    # subtraction, since padded action scores can be negative infinity.
    selected = values.gather(1, comparisons[:, :2].long())
    present = comparisons[:, 4].bool()
    gap = comparisons[:, 3 if critic else 2].to(values.dtype)
    if not critic:
        present = present & comparisons[:, 2].ne(0)
    left, right = selected.masked_fill(~present[:, None], 0).unbind(1)
    return right - left, gap.masked_fill(~present, 0)


def preference_sum(logits, comparisons):
    """Pairwise logistic loss. Each branch contributes once, regardless of M."""
    if (wide := _wide_loss(logits, comparisons)) is not None:
        return wide
    if torch.is_tensor(comparisons):
        margin, gap = _pair_differences(logits, comparisons, critic=False)
        return (
            (gap.abs() / 8000).clamp_max(1) * F.softplus(-gap.sign() * margin)
        ).sum()
    rows = [(i, c) for i, c in enumerate(comparisons) if c is not None and c.gap]
    if not rows:
        # Padded logits include -inf. Do not multiply the entire tensor by zero.
        return logits[:, :0].sum()
    indices = torch.tensor(
        [(i, c.played, c.alternative) for i, c in rows], device=logits.device
    )
    i, played, alt = indices.unbind(1)
    gap = logits.new_tensor([c.gap for _, c in rows])
    margin = logits[i, alt] - logits[i, played]
    return ((gap.abs() / 8000).clamp_max(1) * F.softplus(-gap.sign() * margin)).sum()


def q_gap_sum(q, comparisons, *, scale):
    """One squared difference error per tested pair, including measured ties.

    The two arms can both differ from the action taken in the PPO episode.
    Gaps are in raw points, whereas the critic uses normalized returns.
    """
    if (wide := _wide_loss(q, comparisons, scale=scale)) is not None:
        return wide
    if torch.is_tensor(comparisons):
        margin, gap = _pair_differences(q, comparisons, critic=True)
        return (margin - gap / scale).square().sum()
    rows = [(i, c) for i, c in enumerate(comparisons) if c is not None]
    if not rows:
        return q[:, :0].sum()
    indices = torch.tensor(
        [(i, c.played, c.alternative) for i, c in rows], device=q.device
    )
    i, played, alt = indices.unbind(1)
    gap = (
        q.new_tensor(
            [c.gap if c.q_target_gap is None else c.q_target_gap for _, c in rows]
        )
        / scale
    )
    return (q[i, alt] - q[i, played] - gap).square().sum()
