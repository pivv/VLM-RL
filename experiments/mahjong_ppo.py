"""Four-seat on-policy self-play, with an independent frozen-opponent benchmark."""

import argparse
import hashlib
import json
import os
from collections import Counter, defaultdict
from contextlib import nullcontext
from copy import deepcopy
from dataclasses import replace
from functools import partial
from pathlib import Path
from random import Random
from time import monotonic_ns, perf_counter, thread_time_ns, time

import numpy as np
import torch

from experiments import mahjong_counterfactual as cf
from experiments import (
    mahjong_grp,
    mahjong_tactics,
    mahjong_wu_adam,
    mahjong_wu_graph,
    mahjong_wu_kan,
    mahjong_wu_prism,
    mahjong_yaku_drills,
)
from experiments import mahjong_wu_rolling as rolling
from experiments import mahjong_wu_scale as wu
from experiments.mahjong_aux_replay import AuxiliaryReplay, narrow, stage_replay
from experiments.mahjong_changes import ChangeReview
from experiments.mahjong_curriculum import (
    SHAPE_DRILLS,
    WC_SCHEDULE,
    deal_near_ready,
    defense_table,
    endgame_table,
    pao_table,
    practice_contexts,
    practice_gap,
    practice_table,
    shanten,
    training_stage,
    transform_wall,
)
from experiments.mahjong_decision_drills import DRILLS, decision_table
from experiments.mahjong_defense import DefenseReview
from experiments.mahjong_parallel import ParallelTables, infer, policy_forward
from experiments.mahjong_rare import FLAT, SCORED, RareReview
from experiments.mahjong_recipe import S_UTILITY
from experiments.mahjong_wu_args import (
    EVENT_RATES,
    LEGACY_EVIDENCE,
    LEGACY_REPLAY,
    UPGRADES,
    check_event_rates,
    evidence_options,
)
from experiments.mahjong_wu_prism import response_weight
from experiments.mahjong_wu_riichi import record_choice as record_riichi_choice
from experiments.mahjong_wu_schedule import Progress, check_history
from experiments.mahjong_yaku_review import HandReview, YakuWatch
from experiments.mahjong_yaku_starts import YakuStart
from play.mahjong.table import Table
from vlm_rl import ppo
from vlm_rl.envs.mahjong import (
    discard_calls,
    hand_forecast,
    latency,
    open_yaku,
    opponents,
    placement,
    rival_shape,
    vrpo,
    wu_contrasts,
    wu_inputs,
    wu_resident,
    wu_review,
    wu_rollin,
    wu_rollout,
    wu_table,
    wu_wall,
)
from vlm_rl.envs.mahjong.constants import YAKUS
from vlm_rl.envs.mahjong.hand_observer import JOINT_MODES, TABLE_MODES
from vlm_rl.envs.mahjong.hands import ORPHANS
from vlm_rl.envs.mahjong.policy import (
    ARCHITECTURES,
    ATTENTION_ARCHITECTURES,
    DIRECT_ARCHITECTURES,
    FORECAST_ARCHITECTURES,
    PLAN_ARCHITECTURES,
    PUBLIC_ARCHITECTURES,
    MahjongPolicy,
)
from vlm_rl.envs.mahjong.wt_batch import (
    backend_settings,
    encode_batch,
    feature_backend,
    prefetch_inputs,
)
from vlm_rl.rollout import PolicyStep, Rollout

POINT_SCALE = 50.0


def _metric_scalar(value):
    """Keep compact rollout scalars numeric in both JSONL and stdout."""
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.floating):
        return float(value)
    if isinstance(value, np.bool_):
        return bool(value)
    raise TypeError(f"unsupported metric type {type(value).__name__}")


def log_metrics(path, row):
    line = json.dumps(row, default=_metric_scalar, allow_nan=False)
    summary = json.dumps(
        {
            k: v
            for k, v in row.items()
            if "." not in k
            and k not in ("results", "grp", "branch_reviews", "predictor_metrics")
        },
        default=_metric_scalar,
        allow_nan=False,
    )
    with path.open("a") as f:
        print(line, file=f)
    print(summary, flush=True)


def _actor_win(counts, win):
    """Count wins once per learner, with separate tags for stacked yaku."""
    counts["actor_yaku.wins"] += 1
    if win["limit"] == 5:
        counts["actor_yaku.yakuman"] += 1
        if not win["yakuman"]:
            counts["actor_yaku.counted"] += 1
    # Count one winning seat once per tag, even with two value winds.
    for tag in {YAKUS[k] for k, _ in win["yaku"]}:
        counts["actor_yaku." + tag.replace(" ", "_")] += 1


def _south4_offer(counts, view, kind, decline):
    """Use only the public single-win quote visible at this decision."""
    win = view.win
    if not win or not win.payments:
        return
    first = (view.dealer - view.round_index) % 4
    rank = placement.index(view.scores, view.seat, first)
    projected = [s + d for s, d in zip(view.scores, win.payments, strict=True)]
    if placement.index(projected, view.seat, first) != rank:
        return
    group = f"south4.{kind}.{rank + 1}." + ("end" if win.ends else "continue")
    counts[group] += 1
    counts[group + ".pass"] += int(decline)


def _south4_result(counts, table, tracked):
    """One actual payer per ron hand, including double ron and shared liability."""
    counts["south4.hands"] += 1
    wins = table.result["wins"]
    if not wins or wins[0]["kind"] != "ron":
        return
    payer = wins[0]["from"]
    if payer not in tracked:
        return
    first = (table.dealer - table.round) % 4
    after = table.scores()
    # Reverse only the actual settlement. Already deposited sticks stay out.
    before = after.copy()
    for win in wins:
        before[win["seat"]] -= win["received"]
        for seat, paid in enumerate(win["payments"]):
            before[seat] += paid
    rank = placement.index(before, payer, first)
    group = f"south4.deal_in.{rank + 1}"
    counts[group] += 1
    if placement.index(after, payer, first) == rank:
        counts[group + ".stay"] += 1
        counts[group + ".stay_end"] += int(table.phase == "end")


def _riichi_offer(counts, decisions, table, choice, after):
    """Anchor comparisons to this seat's first riichi opportunity in the hand."""
    seat = table.turn
    prefix = record_riichi_choice(counts, table.observation, choice)
    declared = choice.kind == "riichi"
    if seat not in decisions:
        held = None
        if prefix.endswith(".hold."):
            held = wu_table.tenpai_signature(after, seat)
        decisions[seat] = (declared, declared, prefix, len(table.log), held)
    elif declared:
        first, _, original, index, held = decisions[seat]
        if held is not None:
            hand, waits = wu_table.tenpai_signature(after, seat)
            counts["riichi.hold.same_hand"] += int(hand == held[0])
            counts["riichi.hold.same_wait"] += int(waits == held[1])
            tile = table.log[index]["tiles"][0]
            counts["riichi.hold.same_discard"] += int(tile // 4 == choice.tiles[0] // 4)
        decisions[seat] = (first, True, original, index, held)


def _riichi_settlement(counts, decisions, log, wins, *, exercise=None):
    """One entry per learner who had a choice. Multiple ron claims share a payer."""
    payer = next((w["from"] for w in wins if "from" in w), None)
    for seat, (first, declared, *context) in decisions.items():
        if context:
            prefix, index = context[:2]
            counts[prefix + "first"] += 1
            if declared and not first:
                counts[prefix + "redeclaration"] += 1
            if any(w["seat"] == seat for w in wins):
                counts[prefix + "won"] += 1
            if payer == seat:
                # The first choice can be followed by many holds or a later
                # declaration. Identify the actual paying discard by log index.
                last = next(
                    i for i in reversed(range(len(log))) if log[i]["seat"] == seat
                )
                counts[prefix + ("direct" if index == last else "later")] += 1
        counts["riichi.first"] += 1
        counts["riichi.first_declared"] += first
        if exercise:
            # Later re-declarations after holding the first tile belong to
            # the overall totals, not to this opening's declaration cohort.
            prefix = f"scenario.{exercise}."
            counts[prefix + "first_opportunities"] += 1
            counts[prefix + "first_declared"] += first
        if not declared:
            continue
        counts["riichi.declared"] += 1
        if payer == seat:
            move = next(m for m in reversed(log) if m["seat"] == seat)
            outcome = "direct" if move["kind"] == "riichi" else "later"
            counts["riichi." + outcome] += 1
            if exercise and first:
                counts[prefix + outcome] += 1


def credit_round(steps, score_delta, final_points, *, bonus_delta=0.0):
    """Pay table score changes early, preserving the exact final objective.

    Score and expected placement changes are in raw points. At gamma=1
    the final residual cancels every advance, even a bad GRP forecast.
    final_points is the settlement in thousands or the placement bonus
    alone in rank-only runs. Without a decision, defer to settlement.
    """
    if not steps:
        return
    payment = (
        (score_delta + bonus_delta) / (1000 * POINT_SCALE)
        if final_points is None
        else final_points / POINT_SCALE - sum(s.reward for s in steps)
    )
    steps[-1] = replace(steps[-1], reward=steps[-1].reward + payment)


def _offer_q(picks, seed, obs_id, table, action, review, stop, q2):
    """Keep the rotating Q maxima and one runner-up for the dedicated gap slot."""
    for j, kind in enumerate(vrpo.REASONS):
        score, alternative = review[stop - 6 + 2 * j : stop - 4 + 2 * j]
        key = kind
        if q2 and kind == "policy_gap" and score <= picks.get(kind, (0,))[0]:
            key = "runner_up"
        if score <= picks.get(key, (0,))[0] or alternative == action:
            continue
        if q2 and key == "policy_gap" and key in picks:
            picks["runner_up"] = picks[key]
        root = cf.Root(
            seed,
            obs_id,
            "vrpo_" + kind,
            (action, int(alternative)),
            cf.fork_table(table),
            31000 + j,
        )
        # A winning gap can move to the second slot. Expand only at nomination
        # with the final wall nonce, without retaining the whole review batch.
        hint = review[stop:].copy() if stop < len(review) else None
        picks[key] = (score, root, hint)


def _nominate_q(groups, seed, picks, counts, *, extra=False):
    taken = {r.obs_id for group in groups for r in group}
    if extra:
        order = ("policy_gap", "runner_up")
    else:
        i = seed % len(vrpo.REASONS)
        order = vrpo.REASONS[i:] + vrpo.REASONS[:i]
    for key in order:
        if key not in picks:
            continue
        _, root, hint = picks[key]
        if root.obs_id in taken:
            continue
        if extra:
            root.kind = mahjong_wu_prism.EXTRA_GAP
            root.nonce = 31000 + len(vrpo.REASONS)
        wu_contrasts.expand(root, hint)
        groups[0].append(root)
        counts["vrpo_nominated." + root.kind.removeprefix("vrpo_")] += 1
        return


@torch.no_grad()
@mahjong_wu_graph.collection()
def play(
    policy,
    seeds,
    *,
    reference=None,
    game_type=161,
    start="normal",
    round_rewards=False,
    shuffle_opening=False,
    supervision=None,
    rival=None,
    predict=infer,
    compact=False,
    suit_swap=False,
    branches_per_match=0,
    branch_repeats=2,
    grp_checkpoint=None,
    grp_branches=False,
    rank_only=False,
    record_grp=False,
    drill_block=None,
    call_offset=None,
    riichi_offset=None,
    coverage=None,
    shape_pass=0,
    single_round=False,
    contexts=None,
    focus_only=False,
    prism_selection=False,
    paired_walls=False,
    risk_branches=False,
    defense_prism=False,
    tactics_prism=False,
    rare_prism=False,
    review_contrasts=False,
    yaku_focus=None,
    native=None,
    window=0,
    prism_batch=0,
    practice_limit=0,
    normal_limit=0,
    async_review=None,
    native_prism=None,
    prediction_prism=True,
    guard_prism=True,
    prism_pipeline=None,
    progress=None,
    timer=None,
    prepare_only=False,
    prepared=None,
    rollout_cache=None,
    trace_lambdas=(0.8, 0.95),
    prism_budget=None,
    prism_rollin=False,
):
    """Train all four seats or rotate one candidate through all four positions.

    Each table is independent. The table adapter handles the same simultaneous
    ron and deal transitions as the web game. Models receive only seat views.
    """
    init_start = perf_counter()
    training = reference is None
    if (prepare_only or prepared is not None) and not (
        focus_only and single_round and training and native is None
    ):
        raise ValueError("only focused one-hand drills can be prepared in advance")
    if focus_only and not single_round:
        raise ValueError("a designated seat requires a single-hand drill")
    if contexts is not None and (not single_round or start not in SHAPE_DRILLS):
        raise ValueError("practice contexts are only for single-hand shape drills")
    if (riichi_offset is not None or start == "riichi_drill") and not (
        focus_only
        and start in ("wait_drill", "riichi_drill")
        and drill_block is not None
        and riichi_offset is not None
    ):
        raise ValueError("mixed riichi starts require focused wait drills")
    if single_round:
        if not training or start == "normal" or not round_rewards:
            raise ValueError(
                "one-hand drills require a training start and round rewards"
            )
        # The synthetic board has no preceding match. Both PPO and the
        # paired comparison settle only the score change of this hand.
        grp_checkpoint = None
        rank_only = grp_branches = record_grp = False
    if grp_checkpoint and not (training and round_rewards):
        raise ValueError("GRP rewards require round-based self-play")
    if grp_branches and not (grp_checkpoint and branches_per_match):
        raise ValueError("GRP branch comparisons require a frozen GRP and branches")
    if rank_only and (
        not training or not round_rewards or (branches_per_match and not grp_branches)
    ):
        raise ValueError(
            "rank-only training needs round rewards and consistent branches"
        )
    use_wu = (
        native is None
        and getattr(policy, "decision_tokens", False)
        and bool(backend_settings()[0])
    )
    grp_device = backend_settings()[0] if use_wu else "cpu"
    if grp_device == "cuda":
        grp_device = torch.device("cuda", torch.cuda.current_device())
    grp = grp_checkpoint
    if grp_checkpoint and grp_checkpoint != mahjong_grp.PROGRESS:
        grp = mahjong_grp.frozen(*grp_checkpoint, device=grp_device)
    if branches_per_match and (
        not training or supervision is None or branch_repeats < 1
    ):
        raise ValueError(
            "branches require self-play, fresh labels and positive repeats"
        )
    if start not in (
        *DRILLS,
        "riichi_drill",
        "endgame",
        "defense",
        "tenpai",
        "one_away",
        "mixed",
        "yaku",
        "normal",
    ) or (not training and (start != "normal" or rival is not None or suit_swap)):
        raise ValueError("benchmarks require normal starts")

    rank_utility = policy.rank_utility

    def transform(dealer, focus=None, gap=0):
        if start == "normal":
            return None
        return partial(
            deal_near_ready,
            one_away=start == "one_away",
            gap=gap,
            mixed=start == "mixed",
            focus=focus,
            shuffle_from=dealer if shuffle_opening else None,
        )

    # One or two historic seats, rotated across seeds. A rival is held
    # fixed throughout a match. Only live decisions can enter PPO.
    def live(seed, seat):
        first = seed
        n = 1 + (seed // 4) % 2
        if seed in drill_seats:
            # Fix the league seats for the entire match, keeping the first
            # decision on policy even when its starting seat is prescribed.
            learner = drill_seats[seed]
            if (learner - first) % 4 < n:
                first = learner + 1
        return rival is None or (seat - first) % 4 >= n

    def mirror(seed):
        return suit_swap and Random(seed ^ 0x5A17).random() < 0.5

    if native is not None:
        if start != "normal" or not training or game_type != 169:
            raise ValueError("Native tables require ordinary red four-player hanchans")
        native.reset(seeds, mirror)

    tables = {}
    pending_deals = []
    pending_credit = []
    scenarios = {}
    endgame_offers = {}
    exercises = {}
    yaku_exercises = {}
    liability_exercises = {}
    drill_seats = {}
    exercise_rows = {}
    riichi_choices = {} if use_wu and training else None
    kan_study = (
        mahjong_wu_kan.Study() if use_wu and training and start == "normal" else None
    )
    riichi_starts = {}
    selectors = {}
    defense = {}
    tactics = {}
    changes = {}
    rare = {}
    watch = yaku_focus is not None
    if watch and not (
        training
        and start == "normal"
        and getattr(policy, "calculated_hand", False)
        and supervision is not None
    ):
        raise ValueError(
            "predictor reviews require a natural calibrated training match"
        )
    hands = defaultdict(HandReview)
    samples = []
    if rare_prism and not (
        training
        and start == "normal"
        and rank_only
        and grp_branches
        and prism_selection
        and paired_walls
        and branch_repeats >= 2
        and policy.extended_plans
        and policy.discard_context
    ):
        raise ValueError(
            "rare PRISM requires normal paired rank training with extended routes"
        )
    if tactics_prism and not (
        training
        and start == "normal"
        and prism_selection
        and branches_per_match
        and paired_walls
        and branch_repeats >= 2
        and policy.has_forecast
    ):
        raise ValueError(
            "tactics PRISM requires normal paired self-play with forecasts"
        )
    if defense_prism and not (
        training
        and start == "normal"
        and prism_selection
        and branches_per_match
        and paired_walls
        and policy.has_forecast
        and policy.tile_safety
    ):
        raise ValueError(
            "defense PRISM requires normal paired self-play with risk predictions"
        )
    paths = defaultdict(list)
    later = defaultdict(open_yaku.LaterYaku)
    # In focused practice the only labels are settlement and PRISM outcomes.
    # Observers still run in the policy, but no hidden-hand targets are made.
    turns = getattr(policy, "turn_forecasts", False)
    label_predictors = training and supervision is not None and not focus_only
    track_calls = (
        label_predictors
        and policy.opponents is not None
        and policy.opponents.calls is not None
    )
    pending_calls = {}
    track_forecast = label_predictors and policy.has_forecast
    rounds = defaultdict(partial(hand_forecast.RoundLabels, turn_forecasts=turns))
    forecast_rows = {}
    counts = Counter()
    if riichi_choices is not None and start == "normal":
        # Retain measured zeros so old checkpoints can be shown as unmeasured.
        counts["south4.hands"] = 0
        counts["actor_yaku.wins"] = 0
        if rare_prism:
            counts["rare.wins.total"] = 0
        counts["riichi.hold.same_hand"] = counts["riichi.hold.same_wait"] = 0
        counts["riichi.hold.same_discard"] = 0
        counts["riichi.ankan.offers"] = counts["riichi.ankan.taken"] = 0
        counts["offers.yao9"] = counts["actions.yao9"] = 0
        for n in range(9, 14):
            counts[f"offers.yao9.{n}"] = counts[f"actions.yao9.{n}"] = 0
    results = []
    boundaries = defaultdict(list)
    hand_start = defaultdict(int)
    grp_games = []
    pao_rate = (
        mahjong_wu_prism.pao_rate()
        if rare_prism and use_wu and policy.whole_waits
        else 0.0
    )
    for seed in seeds:
        if progress:
            progress("탁 초기화", current=len(tables), total=len(seeds))
        if defense_prism:
            defense[seed] = DefenseReview(
                seed, branches_per_match, contrast=review_contrasts, risk_errors=watch
            )
        if rare_prism:
            rare[seed] = RareReview(
                seed,
                branches_per_match + 2 * int(review_contrasts),
                pao_rate=pao_rate,
                wu=getattr(policy, "decision_tokens", False),
            )
        if tactics_prism:
            tactics[seed] = mahjong_tactics.TacticsReview(
                seed, branches_per_match + int(review_contrasts)
            )
            if review_contrasts and getattr(policy, "score_routes", False):
                changes[seed] = ChangeReview(seed, break_ready=watch)
        if branches_per_match:
            selectors[seed] = cf.Selector(
                seed,
                branches_per_match,
                late_wins=start == "endgame",
                prism=prism_selection and start == "normal",
            )
        if prepared is not None:
            continue
        for focus in [None] if training else range(4):
            if coverage is not None and seed >= coverage[0]:
                if start != "yaku" or not single_round or not focus_only:
                    raise ValueError("yaku catalogue is limited to focused practice")
                first_extra, offset, course_seed = coverage
                k, early = mahjong_yaku_drills.target(
                    offset + seed - first_extra, course_seed
                )
                table, pair, phase = mahjong_yaku_drills.exercise(
                    seed, game_type, k, early
                )
                tables[seed, focus] = table
                drill_seats[seed] = table.turn
                name = "catalogue_" + mahjong_yaku_drills.name(k) + "_" + phase
                yaku_exercises[seed, focus] = name
                exercises[seed, focus] = name, pair
                counts[f"scenario.{name}.offers"] += 1
                continue
            if start in DRILLS or start == "riichi_drill":
                block = drill_block if drill_block is not None else seed // 8 * 8
                # Larger practice batches contain independent eight-case
                # groups. Calls instead use one continuous schedule index.
                if single_round and start != "call_drill":
                    block += (seed - block) // 8 * 8
                # WU devotes eight of 32 pressure starts to real, still
                # interruptible ippatsu offers. Keep all ordinary games.
                ippatsu = (
                    start == "pressure_drill"
                    and focus_only
                    and getattr(policy, "decision_tokens", False)
                    and (seed - (drill_block if drill_block is not None else block))
                    % 32
                    < 8
                )
                if riichi_offset is not None:
                    from experiments.mahjong_riichi_drills import (
                        focused_table,
                        wait_table,
                    )

                    index = riichi_offset + seed - drill_block
                    table, name, pair = (
                        focused_table(seed, game_type, index)
                        if start == "riichi_drill"
                        else wait_table(seed, game_type, block, index)
                    )
                else:
                    table, name, pair = decision_table(
                        seed,
                        game_type,
                        "ippatsu_drill" if ippatsu else start,
                        block,
                        call_offset=call_offset,
                    )
                tables[seed, focus] = table
                drill_seats[seed] = table.turn
                exercises[seed, focus] = (name, pair)
                counts[f"scenario.{name}.offers"] += 1
                continue
            if start == "endgame":
                seats = [s for s in range(3) if live(seed, s)]
                seat = Random(seed).choice(seats)
                tables[seed, focus], name = endgame_table(
                    seed, game_type, mirror(seed), seat
                )
                if focus_only:
                    drill_seats[seed] = seat
                endgame_offers[seed, focus] = name
                counts[f"scenario.endgame_{name}.offers"] += 1
                continue
            if start == "defense":
                # Four of 32 WO defense hands. Index by seed, not worker.
                offset = seed - drill_block if drill_block is not None else seed
                if (
                    focus_only
                    and getattr(policy, "action_payments", False)
                    and offset % 8 == 0
                ):
                    case = offset // 8 % 4
                    table, name, pair = pao_table(
                        seed,
                        game_type,
                        mirror(seed),
                        winds=case >= 2,
                        control=bool(case % 2),
                    )
                    tables[seed, focus] = table
                    drill_seats[seed] = table.turn
                    exercises[seed, focus] = name, pair
                    liability_exercises[seed, focus] = name
                    counts[f"scenario.{name}.offers"] += 1
                    continue
                tables[seed, focus], name = defense_table(seed, game_type, mirror(seed))
                if single_round:
                    drill_seats[seed] = (tables[seed, focus].dealer + 1) % 4
                counts["scenario.defense_" + name] += 1
                continue
            gap = practice_gap(seed, shape_pass) if contexts is not None else 0
            if contexts is not None:
                learners = [s for s in range(4) if live(seed, s)]
                seat = drill_seats[seed] = Random(f"learner:{seed}").choice(learners)
            if start == "yaku":
                scenarios[seed, focus] = YakuStart(
                    gap=gap,
                    swap=mirror(seed),
                    advanced=drill_block is not None,
                    learners=[seat]
                    if contexts is not None
                    else [s for s in range(4) if live(seed, s)]
                    if single_round
                    else None,
                    sample=(seed - drill_block, drill_block)
                    if single_round and drill_block is not None
                    else None,
                )
            if contexts is not None:
                make_hand = scenarios.get((seed, focus)) or transform(
                    contexts[seed][0] % 4, seat, gap
                )
                # Four equal turn bands per 32-table batch, independent of workers.
                laps = 4 * (seed % 4) + Random(f"turn:{seed}").randrange(4)
                t = tables[seed, focus] = practice_table(
                    seed,
                    game_type,
                    contexts[seed],
                    transform_wall(make_hand, mirror(seed)),
                    seat,
                    laps,
                )
                counts[f"practice_start.turn_{len(t.log) // 4 + 1}"] += 1
                if shape_pass:
                    actual = shanten([int(tid) // 4 for tid in t.observation.hand[:-1]])
                    counts[f"practice_start.shanten_{actual}"] += 1
                counts["practice_start.discards"] += len(t.log)
                counts["practice_start.tsumogiri"] += sum(m["tsumogiri"] for m in t.log)
                counts[f"practice_start.round_{t.round}"] += 1
                counts["practice_start.honba"] += int(t.honba > 0)
                counts["practice_start.deposits"] += int(t.board.reach_stick > 0)
                counts["practice_start.unequal_scores"] += int(
                    len(set(t.start_scores)) > 1
                )
            elif native is not None:
                tables[seed, focus] = native.tables[seed]
            else:
                wall_transform = transform_wall(
                    scenarios.get((seed, focus)) or transform(0), mirror(seed)
                )
                tables[seed, focus] = (
                    wu_table.Lane(seed, game_type, wall_transform=wall_transform)
                    if use_wu
                    else Table((), seed, game_type, wall_transform=wall_transform)
                )
                if use_wu:
                    pending_deals.append(tables[seed, focus])
            if single_round and start == "yaku":
                # This seat was sampled from the current league's live seats.
                drill_seats[seed] = scenarios[seed, focus].seat
    # No wall uploads, model calls, branch selection or targets until collection.
    if prepare_only:
        return (
            tables,
            pending_deals,
            scenarios,
            endgame_offers,
            exercises,
            yaku_exercises,
            liability_exercises,
            drill_seats,
            counts,
        )
    staged = None
    if prepared is not None:
        from experiments.mahjong_wu_practice import StagedOpening

        if isinstance(prepared, StagedOpening):
            staged = prepared
            prepared = staged.prepared
        (
            tables,
            pending_deals,
            scenarios,
            endgame_offers,
            exercises,
            yaku_exercises,
            liability_exercises,
            drill_seats,
            counts,
        ) = prepared
    if timer:
        timer.details["build_seconds"] = perf_counter() - init_start
        timer.start("practice" if single_round else "normal")
    eligible = training and use_wu and predict is infer
    resident_deals = (
        eligible
        and start == "normal"
        and bool(tables)
        and len(pending_deals) == len(tables)
    )
    if not resident_deals:
        wu_wall.deal(pending_deals)
    walls = wu_wall.WallPool()
    if staged is not None:
        if (
            not use_wu
            or torch.device(grp_device).type != "cuda"
            or staged.engine.states.device != grp_device
        ):
            raise ValueError("prefetched WU opening belongs to a different device")
        engine = staged.acquire()
        walls = engine.walls
    elif use_wu:
        for key, t in tables.items():
            if not isinstance(t, wu_table.Lane):
                tables[key] = wu_table.Lane.from_table(t)
        walls.reset(tables.values())
        if resident_deals:
            walls.persist([mirror(seed) for seed, _ in tables])
        engine = wu_table.Engine(tables.values(), walls)
        engine.deal(pending_deals)
    pending_deals.clear()
    # Index by absolute seat in initial East order, including past-policy seats.
    # A synthetic South 4 start can already have a large score disparity.
    flow = None
    audit_progress = False
    host_order = {}
    if eligible and tables:
        seats = [[live(seed, s) for s in range(4)] for seed, _ in tables]
        owners = [
            [int(not yes and rival is not policy) for yes in row] for row in seats
        ]
        tracked = (
            [[s == drill_seats[seed] for s in range(4)] for seed, _ in tables]
            if focus_only
            else seats
        )
        flow = Progress(
            engine,
            tables,
            owners,
            tracked,
            grp=grp,
            utility=rank_utility,
            scale=POINT_SCALE,
            rank_only=rank_only,
            single_round=single_round,
            round_rewards=round_rewards,
            focus_only=focus_only,
            record=record_grp and start == "normal",
            practice_limit=practice_limit,
            normal_limit=normal_limit,
        )
        audit_progress = (
            rollout_cache is not None and rollout_cache.check
        ) or os.getenv("WU_CHECK_PROGRESS") == "1"
    shared_critic = training and getattr(policy, "central", None) is not None
    central = shared_critic and start == "normal"
    if shared_critic:
        if flow is None or rollout_cache is None or rival is not None:
            raise ValueError(
                "VRPO requires WU device rollouts and four live policy seats"
            )
        if not central and not single_round:
            raise ValueError("VRPO practice must settle at the end of one hand")
        rollout_cache.central_hands = True
        rollout_cache.trace_lambdas = trace_lambdas if central else None
    device_pay = flow is not None and not audit_progress
    previous_bonus = {}
    if grp is not None and not device_pay:
        initial = [
            [t.board.num_round, t.round, t.honba, *t.start_scores]
            for t in tables.values()
        ]
        previous_bonus = dict(
            zip(
                tables,
                mahjong_grp.placement(
                    grp, torch.as_tensor(initial, device=grp_device), rank_utility
                ).tolist(),
                strict=True,
            )
        )
    device_rng = flow is not None and flow.rng is not None
    if not device_rng:
        rngs = {key: Random(key[0] * 4 + (key[1] or 0)) for key in tables}
    cuts = defaultdict(list)
    tick = 0
    table_count = len(tables)

    def report(phase, *, pending_steps=0, **fields):
        if progress:
            if paired is not None and paired.launched:
                fields.update(
                    prism_live=paired.running,
                    prism_peak=paired.peak,
                    prism_queue=len(paired.waiting),
                    prism_refills=paired.refills,
                    prism_early_roots=paired.early_roots,
                )
            progress(
                phase,
                tables=table_count,
                active_limit=flow.capacity if flow else table_count,
                prism_limit=prism_batch,
                done=table_count - len(tables),
                unit="국" if single_round else "반장",
                rounds=counts.get("rounds", 0),
                steps=counts.get("env_steps", 0)
                + counts.get("branch_steps", 0)
                + pending_steps,
                **fields,
            )

    # One ordered consumer owns the label timelines, PRISM RNGs and reservoirs.
    # Only immutable pre-action views and completed host columns cross threads.
    defer = eligible and (
        (engine.cuda and os.environ.get("WU_ASYNC_REVIEW", "1") != "0")
        if async_review is None
        else async_review
    )
    actions_mode = os.getenv("WU_PRISM_ACTIONS", "pair")
    wide = eligible and bool(selectors) and actions_mode in ("wide", "six", "seven")
    ranked = wide and actions_mode in ("six", "seven")
    hint_width = {
        "seven": wu_contrasts.SEVEN_HINTS,
        "six": wu_contrasts.SIX_HINTS,
    }.get(actions_mode, wu_contrasts.HINTS)
    hints = defaultdict(dict)
    keep_rates = {}
    review_ankan = (
        use_wu
        and start == "normal"
        and bool(selectors)
        and prism_selection
        and paired_walls
    )
    q2 = central and prism_selection and os.getenv("WU_PRISM_LAYOUT") == "q2"
    if start == "normal" and selectors and os.getenv("WU_PRISM_KEEP"):
        keep_rates = mahjong_wu_prism.parse_keep(os.environ["WU_PRISM_KEEP"])
    reservoir = None
    if native_prism is None:
        native_prism = (
            eligible and engine.cuda and os.environ.get("WU_NATIVE_PRISM", "1") != "0"
        )
    if eligible and selectors and start == "normal" and native_prism:
        reservoir = wu_resident.Reservoir(
            engine, tables, selectors, risk=risk_branches and track_forecast
        )
    special = None
    if (
        reservoir is not None
        and (defense or tactics or rare)
        and os.getenv("WU_SPECIAL_PRISM", "1") != "0"
    ):
        from experiments.mahjong_wu_special import Specialty

        reservoir.special = special = Specialty(
            reservoir,
            flow,
            defense,
            tactics,
            changes,
            rare,
            review_contrasts,
            yaku_focus,
            rank_utility,
            prediction=prediction_prism,
            coverage=ranked and guard_prism,
            compare_waits=keep_rates.get("wait_switch", 0) > 0,
            standings=ranked and central and os.getenv("WU_RANK_PRISM") == "1",
            # The reference mirror exercises the original sacrifice sampler.
            push_fold=q2 and ranked and os.getenv("WU_CHECK_SPECIAL") != "1",
        )
    audit_special = special is not None and os.getenv("WU_CHECK_SPECIAL") == "1"
    legacy_reviews = special is None or audit_special
    linked = None
    if (
        rollout_cache is not None
        and eligible
        and start == "normal"
        and track_calls
        and track_forecast
        and policy.calculated_hand
    ):
        from vlm_rl.envs.mahjong import wu_link

        linked = rollout_cache.timeline = wu_link.Timeline(
            engine, policy.action_outcomes, interaction=policy.public_interaction
        )
    use_linked = linked is not None and not rollout_cache.check
    archive = wu_review.Snapshots(engine, table_count) if defer and selectors else None
    oracle_picks = defaultdict(dict)
    review_counts = Counter()
    # Measure only the review thread's CPU consumption. This excludes CUDA
    # waits, other thread work and time preempted by unrelated CPU processes.
    review_times = Counter()
    time_selection = bool(timer and selectors)

    def annotate(
        key, t, o, a, logp, forecast, learner, drill, ours, lane, targets, reviews
    ):
        seed = key[0]
        seat = t.turn
        c = t.choices[a]
        counts = review_counts
        proposal = (
            reviews[lane, :32] if reviews is not None and len(t.choices) <= 28 else None
        )
        risk = None
        signal = None
        if defense_prism and forecast is not None:
            forecast, signal = forecast
            if risk_branches:
                risk = signal[0]
        elif risk_branches and forecast is not None:
            forecast, risk = forecast
        if forecast is not None:
            forecast_rows[id(o)] = forecast
        if track_forecast and not use_linked:
            rounds[key].record(o, a, t, learn=learner)
        if track_calls and not use_linked:
            pending_calls[key] = discard_calls.observe(
                pending_calls.get(key), seat, c.kind
            )
        if training and learner and len(t.choices) > 1:
            if time_selection:
                started = thread_time_ns()
            if review_ankan and t.choices[1].kind == "ankan":
                selectors[seed].offer_riichi_ankan(t, o, a)
            if central and selectors and reviews is not None:
                stop = len(reviews[lane]) - (hint_width if wide else 0)
                _offer_q(oracle_picks[seed], seed, id(o), t, a, reviews[lane], stop, q2)
            if (
                wide
                and reviews is not None
                and (
                    reservoir is None
                    or reviews[lane, 32]
                    or (special and reviews[lane, 40])
                )
            ):
                # Copy only the hint columns. Retaining a NumPy row would pin the
                # entire report to this match until the last settlement.
                hints[seed][id(o)] = reviews[lane, -hint_width:].copy()
            if special is not None and reviews is not None and reviews[lane, 40]:
                special.remember(seed, t, o)
            if tactics_prism and legacy_reviews:
                tactics[seed].observe(t, o, a, proposal=proposal)
                if seed in changes:
                    changes[seed].observe(t, o, a, proposal=proposal)
            if time_selection:
                main_start = thread_time_ns()
                review_times["special_cpu_ns"] += main_start - started
            if reservoir is not None:
                selectors[seed].apply_pick(t, o, a, reviews[lane, 32:40])
            elif selectors:
                was_reserved = selectors[seed].required
                selectors[seed].observe(
                    t,
                    o,
                    a,
                    logp,
                    drill=drill,
                    risk=risk,
                    proposal=proposal,
                    practice=single_round and seat == drill_seats.get(seed, seat),
                )
                if (
                    paired is not None
                    and single_round
                    and not was_reserved
                    and selectors[seed].required
                ):
                    # A required practice contrast permanently closes this
                    # selector. Both arms can start before the hand ends.
                    root = selectors[seed].saved[0][1]
                    if wide:
                        wu_contrasts.expand(root, hints[seed].get(root.obs_id))
                    paired.publish(([root],))
            if time_selection:
                review_times["selector_cpu_ns"] += thread_time_ns() - main_start
            if (
                label_predictors
                and policy.opponents is not None
                and t.choices[0].kind == "discard"
            ):
                # Separate, rollout-local labels. No hidden information in o.
                supervision[id(o)] = (
                    targets.discard(lane, t)
                    if targets is not None
                    else opponents.discard_targets(
                        t.board,
                        t.observation,
                        points=policy.opponents.points is not None,
                        public_players=policy.public_players,
                        calls=track_calls,
                        opponent_tiles=policy.opponent_tiles,
                        opponent_shanten=getattr(policy, "opponent_shanten", False),
                        turn_forecasts=turns,
                        rank_changes=policy.rank_changes,
                    )
                )
                if track_calls and not use_linked:
                    pending_calls[key] = discard_calls.begin(
                        supervision[id(o)],
                        seat,
                        t.observation.hand.index(c.tiles[0]),
                    )
            if time_selection:
                started = thread_time_ns()
            if watch:
                hands[key].observe(
                    t,
                    o,
                    a,
                    yaku_focus if rare_prism else {},
                    rare.get(seed) if legacy_reviews else None,
                    forecast,
                    proposal=proposal,
                )
            if rare_prism and legacy_reviews:
                rare[seed].observe(t, o, a, supervision.get(id(o)), proposal=proposal)
            if time_selection:
                review_times["special_cpu_ns"] += thread_time_ns() - started
            if label_predictors and policy.open_hand is not None:
                labels = (
                    targets.opened(lane, t, o)
                    if targets is not None
                    else open_yaku.targets(t.board, t.observation, o)
                )
                if labels is not None:
                    if policy.structured_aux and not use_linked:
                        labels = np.pad(labels, ((0, 0), (0, 1)), constant_values=-1)
                        later[key, seat].observe(c, a, labels)
                    if t.choices[0].kind == "pass":
                        known = labels[:, 1]
                        group = (
                            "with_yaku"
                            if (known == 1).any()
                            else ("no_yaku" if (known == 0).any() else "other")
                        )
                        counts["call_offers." + group] += 1
                        counts["calls." + group] += int(a != 0)
                    # Keep the diagnostic classification above, but WG
                    # only trains the chosen row, including in replay.
                    if getattr(policy, "independent_hand", False):
                        labels[np.arange(len(labels)) != a] = -1
                    if not use_linked:
                        supervision[("open", id(o))] = labels
        elif (key, seat) in later and later[key, seat].pending and c.kind == "discard":
            # Forced discards can resolve a past call but are not PPO examples.
            labels = (
                targets.opened(lane, t, o)
                if targets is not None
                else open_yaku.targets(t.board, t.observation, o)
            )
            later[key, seat].observe(c, a, labels)
        if defense_prism and ours:
            if time_selection:
                started = thread_time_ns()
            if legacy_reviews:
                defense[seed].observe(
                    t, o, a, signal, supervision, counts, proposal=proposal
                )
            elif (
                reviews is not None
                and c.kind in ("discard", "riichi")
                and signal is not None
            ):
                if reviews[lane, 4]:
                    counts["defense.ron_contrasts"] += 1
                if reviews[lane, 5]:
                    counts["defense.ron_errors"] += 1
                    supervision["risk_error", id(o)] = True

            if time_selection:
                review_times["special_cpu_ns"] += thread_time_ns() - started

    def after_action(key, seat, c, t, row, settled):
        counts = review_counts
        if (
            turns
            and track_forecast
            and not use_linked
            and c.kind in ("discard", "riichi")
        ):
            # Also record league players and forced tsumogiri. Read the
            # real post-discard waits before dealing the next hand.
            board = t.board if t is not None else wu_table.LabelView(row)
            player = board.players[seat]
            rounds[key].timeline.advance(
                seat,
                player.waiting_type,
                declared=c.kind == "riichi",
                reached=player.is_reached,
            )
        if settled is None:
            return
        seed, t = key[0], settled
        pending_calls.pop(key, None)
        result = t.result
        if time_selection:
            started = thread_time_ns()
        if defense_prism and legacy_reviews:
            defense[seed].settle(t)
        if tactics_prism and legacy_reviews:
            tactics[seed].settle(t)
        if time_selection:
            review_times["special_cpu_ns"] += thread_time_ns() - started
        if key in rounds:
            rounds.pop(key).settle(
                result["wins"],
                t.board.remain_tile_num,
                supervision,
                final_scores=t.board.player_scores if policy.rank_changes else None,
                board=t.board,
            )
        if watch:
            samples.extend(
                hands.pop(key, HandReview()).settle(
                    result["wins"], supervision, counts, linked=use_linked
                )
            )
        if later:
            for s in range(4):
                pending = later.pop((key, s), None)
                if pending and any(w["seat"] == s for w in result["wins"]):
                    pending.success()

    def process_notes(notes, targets, reviews, sidecar):
        if sidecar is not None:
            reviews = sidecar.receive()
        for (
            key,
            before,
            o,
            a,
            logp,
            forecast,
            learner,
            drill,
            ours,
            lane,
            row,
            settled,
        ) in notes:
            annotate(
                key,
                before,
                o,
                a,
                logp,
                forecast,
                learner,
                drill,
                ours,
                lane,
                targets,
                reviews,
            )
            after_action(key, before.turn, before.choices[a], None, row, settled)
        if paired is not None and single_round:
            paired.end_batch()

    # Candidate collisions are local to a match. All learnable observations
    # remain alive in paths until the learner is done, so their ids are unique.
    selected = {}
    # In audit mode the native sampler already counts the same settlements.
    settlement_counts = Counter() if audit_special else review_counts

    def review_edges(ready, flags, views):
        if ready is not None:
            ready.synchronize()
        for (seed, t), flat in zip(views, flags.tolist(), strict=True):
            rare[seed].settle(t, None, rank_utility, settlement_counts, flat=flat)

    def finish_reviews(credits, completed, report=None):
        if time_selection:
            started = thread_time_ns()
        if legacy_reviews:
            for seed, t, delta in credits:
                rare[seed].settle(t, delta, rank_utility, settlement_counts)
        if report is not None:
            ready, rows = report
            if ready is not None:
                ready.synchronize()
                rows = rows.numpy()
        for i, seed in enumerate(completed):
            if legacy_reviews:
                mirror_counts = Counter() if audit_special else review_counts
                expected = cf.finalize_match(
                    selectors[seed],
                    defense.pop(seed, None),
                    tactics.pop(seed, None),
                    rare.pop(seed, None),
                    changes.pop(seed, None),
                    mirror_counts,
                    split=review_contrasts,
                )
            if special is not None:
                selected[seed] = special.bind(
                    seed,
                    selectors[seed],
                    rows[i],
                    review_counts,
                    expected=expected if audit_special else None,
                )
            else:
                selected[seed] = expected
            if q2:
                mahjong_wu_prism.limit_base(selected[seed][0], seed)
            if wide:
                options = hints.pop(seed, {})
                for family in selected[seed]:
                    for root in family:
                        hint = options.get(root.obs_id)
                        if root.commitment is not None:
                            root.commitment.include(root, hint)
                        else:
                            wu_contrasts.expand(root, hint)
            if central:
                picks = oracle_picks.pop(seed, {})
                _nominate_q(selected[seed], seed, picks, review_counts)
            if special is not None and (
                candidate := special.nominations.pop(seed, None)
            ):
                if any(
                    r.obs_id == candidate.obs_id
                    for group in selected[seed]
                    for r in group
                ):
                    review_counts["prediction_prism.collision"] += 1
                else:
                    if wide:
                        wu_contrasts.expand(candidate, options.get(candidate.obs_id))
                    selected[seed][0].append(candidate)
            if special is not None and (guard := special.guards.pop(seed, None)):
                if any(
                    r.obs_id == guard.obs_id for group in selected[seed] for r in group
                ):
                    review_counts["defense.mix_collision"] += 1
                else:
                    wu_contrasts.expand(guard, options.get(guard.obs_id))
                    selected[seed][1].append(guard)
            if special is not None and (wait := special.waits.pop(seed, None)):
                # Preserve exactly two tenpai arms. Expanding discards here
                # would confound the wait contrast with breaking tenpai.
                if any(
                    r.obs_id == wait.obs_id for group in selected[seed] for r in group
                ):
                    review_counts["wait_switch.collision"] += 1
                else:
                    selected[seed][0].append(wait)
            if special is not None and (rank := special.placements.pop(seed, None)):
                if any(
                    r.obs_id == rank.obs_id for group in selected[seed] for r in group
                ):
                    review_counts["standing.collision"] += 1
                else:
                    rank.standing.include(rank, options.get(rank.obs_id))
                    selected[seed][0].append(rank)
            if q2:
                # Do not displace a wait, placement, defense or predictor review.
                _nominate_q(selected[seed], seed, picks, review_counts, extra=True)
            if review_ankan:
                selectors[seed].add_riichi_ankan(selected[seed], review_counts)
            if start == "normal":
                # Distinct nominated decisions, before retention and rollout budget.
                for group in selected[seed]:
                    for root in group:
                        review_counts["prism_selected." + root.kind] += 1
            if keep_rates:
                selected[seed] = mahjong_wu_prism.retain(
                    selected[seed], keep_rates, review_counts
                )
            if start == "normal" and prism_budget is not None:
                review_counts["prism_nominated"] += sum(map(len, selected[seed]))
                selected[seed] = cf.budgeted(
                    selected[seed], seed, branch_repeats, prism_budget
                )
            if paired is not None and not (single_round and selectors[seed].required):
                paired.publish(selected[seed])

        if paired is not None:
            paired.end_batch()
        if time_selection:
            review_times["finalize_cpu_ns"] += thread_time_ns() - started

    pipeline = eligible and engine.cuda and os.environ.get("WU_PIPELINE", "1") != "0"

    if prism_pipeline is None:
        prism_pipeline = pipeline and os.environ.get("WU_PRISM_PIPELINE", "1") != "0"
    limit = (
        max(1, prism_batch // (2 * branch_repeats)) if selectors and prism_batch else 0
    )
    if single_round:
        # At most one required contrast per drill. Even a small practice
        # group should be able to fill its first wave before the last offer.
        limit = min(limit, table_count)
    rollin = None
    if prism_rollin and selectors and start == "normal":
        from vlm_rl.envs.mahjong.wu_rollin import Archive

        if not eligible or not limit or rollout_cache is None or branch_repeats < 2:
            raise ValueError(
                "roll-in requires resident WU, PRISM batches and repeated trials"
            )
        prism_pipeline = True
        rollin = rollout_cache.rollin = Archive(ipc=rollout_cache.ipc)
    trial_args = {
        "rollin": rollin,
        "repeats": branch_repeats,
        "model_for": lambda seed, seat: policy if live(seed, seat) else rival,
        "predict": predict,
        "labels": supervision,
        "counts": counts,
        "grp": grp if grp_branches else None,
        "paired_walls": paired_walls,
        "response_labels": use_linked
        and start == "normal"
        and track_forecast
        and getattr(policy, "placement_outcomes", False)
        and not getattr(policy, "public_interaction", False)
        and response_weight() > 0,
        "all_seat_ranks": getattr(policy, "all_seat_ranks", False),
        "rank_labels": track_forecast
        and getattr(policy, "placement_outcomes", False)
        and start == "normal",
        "rank_only": rank_only,
        "rank_utility": rank_utility,
    }
    coalesce = (
        eligible
        and prism_pipeline
        and limit
        and wu_inputs.enabled(engine)
        and not backend_settings()[1]
        and os.getenv("WU_JOINT_INFERENCE", "1") != "0"
    )
    overlap = coalesce and os.getenv("WU_PRISM_OVERLAP", "1") != "0"
    joined = (
        overlap
        and rival is None
        and rolling.enabled()
        and mahjong_wu_graph.enabled("JOIN_PRISM")
        and os.getenv("WU_DEVICE_RNG", "1" if engine.cuda else "0") == "1"
        and os.getenv("WU_DEVICE_JOBS", "1") != "0"
        and os.getenv("WU_LAYOUT_AHEAD", "1" if engine.cuda else "0") != "0"
    )
    paired = (
        cf.PairedPipeline(
            limit,
            partial(
                cf.trial_batches,
                pipeline=True,
                coalesce=coalesce,
                joined=joined,
                **trial_args,
            ),
            joined=joined,
            repeats=branch_repeats,
            refill=coalesce and prism_batch >= 2048,
            sources=table_count if overlap else 0,
            arm_budget=prism_batch if overlap else 0,
            refill_parts=int(os.getenv("WU_PRISM_REFILL_PARTS", "3"))
            if joined and start == "normal"
            else 3,
        )
        if eligible and prism_pipeline and limit
        else None
    )

    ahead = (
        flow is not None
        and flow.planned is not None
        and defer
        and (pipeline or not engine.cuda)
        and (resident_deals or single_round)
        and not backend_settings()[1]
        and os.getenv("WU_NEXT_INPUTS", "1") != "0"
    )
    # Full Encoded records are only needed by the scalar audit, durable
    # replay or a nonresident label/PRISM implementation.
    device_inputs = bool(
        eligible
        and rollout_cache is not None
        and not backend_settings()[1]
        and wu_inputs.enabled(engine)
        and (not label_predictors or use_linked)
        and not (legacy_reviews and (defense or tactics or rare))
    )
    ahead_forward = (
        device_inputs and ahead and os.getenv("WU_AHEAD_FORWARD", "1") != "0"
    )
    if ahead:
        flow.ahead = True
        flow.auto_deal = resident_deals and not single_round
        if device_inputs:
            flow.utilities = [(m or policy).rank_utility for m in (policy, rival)]
        if ahead_forward and rolling.enabled():
            flow.rolling = rolling.Rolling(flow.ids)
            initial = flow.states[:, :38].index_select(0, flow.slots)
            flow._schedule(
                initial, flow.active & False, flow.active & False, first=True
            )
        else:
            flow.planned.enqueue(
                flow.group_ids, flow.limit, labels=True, utilities=flow.utilities
            )
    if flow is not None:
        scheduled, _, _ = flow.read()
    prepared_groups = {}

    def setup(model, keys, group_id=None):
        targets = (
            wu_resident.Targets(backend_settings()[1])
            if (
                use_wu
                and model is policy
                and (group_id is None or group_id < 2)
                and track_calls
                and turns
                and policy.rank_changes
                and policy.public_players
                and policy.opponent_tiles
                and not policy.opponent_shanten
                and policy.whole_waits
                and not policy.opponent_history
                and policy.match_format
            )
            else None
        )
        lanes_in = [tables[key] for key in keys] if use_wu else None
        dispatch = (
            wu_resident.Dispatch(
                lanes_in,
                targets,
                prism=bool(selectors) or defense_prism,
                defer=defer,
                reservoir=reservoir if model is policy else None,
            )
            if use_wu and predict is infer
            else None
        )
        if dispatch is not None:
            live_critic = shared_critic and (group_id is None or group_id < 2)
            dispatch.central = live_critic and central
            dispatch.practice = live_critic and not central
            dispatch.link_previews = True
            dispatch.wide = wide and model is policy
            dispatch.ranked = ranked and model is policy
            dispatch.seven = dispatch.ranked and actions_mode == "seven"
            dispatch.device_inputs = device_inputs
        if flow is not None and dispatch is not None:
            flow.bind(
                dispatch, group_id if group_id is not None else int(model is not policy)
            )
        return targets, lanes_in, dispatch

    rotating = bool(flow and flow.rolling)
    per_lane_clock = rotating or bool(flow and flow.admitted is not None)
    lane_steps = Counter()

    def forecast_for(model):
        if not track_forecast or model is not policy:
            return False
        return "defense" if defense_prism else "risk" if risk_branches else True

    @latency.timed("prepare_groups")
    def prepare_groups(groups):
        # Branch waves have disjoint tables. A staged wave has already built
        # its actor inputs but has not consumed a draw or advanced its lane.
        pending_models = {j.model for j in paired.requests()} if paired else set()
        live_jobs = []
        for group, upcoming in groups:
            draft = group >= 2
            next_model = (policy, rival)[group % 2]
            future = setup(next_model, upcoming, group)
            if not draft:
                prepared_groups[next_model] = future
            targets, lanes_in, dispatch = future
            prefetch_inputs(next_model, dispatch)
            if not ahead_forward:
                continue
            # The GPU has the committed position, including any automatic
            # deal. Its host mirrors still describe the previous turn. Never
            # use those choices for sampling, labels or trajectory ownership.
            packet, _ = dispatch.prepared_inputs
            split = rotating and flow.planned.groups == 4
            if (
                not split
                and engine.cuda
                and getattr(packet.builder, "ready", None) is not None
            ):
                # Overflow needs a new shape report. Overlap its transfer
                # with bookkeeping instead of introducing a wait here.
                continue
            dispatch.joint = split or next_model in pending_models
            if split:
                dispatch.preview_stage = "draft" if draft else "ready"
            obs = encode_batch(
                next_model, (), tables=lanes_in, targets=targets, dispatch=dispatch
            )
            if dispatch.joint:
                live_jobs.append(
                    cf.joint.Request(
                        next_model,
                        obs,
                        dispatch,
                        not draft,
                        False if draft else forecast_for(next_model),
                        rolling=flow.rolling if split else None,
                        draft=draft,
                    )
                )
                continue
            dispatch.prepared_obs = obs
            dispatch.prepared_forward = policy_forward(
                next_model, obs, forecast_for(next_model), dispatch
            )
            if timer and timer.phase:
                timer.native["ahead_forward_rows"] += len(obs)
        if paired is not None:
            paired.flush(live_jobs)
        elif live_jobs:
            cf.joint.resolve(live_jobs)
        if timer and timer.phase:
            timer.native["ahead_forward_rows"] += sum(
                len(j.obs) for j in live_jobs if not j.draft
            )

    if ahead:
        prepare_groups(scheduled)

    @latency.timed("submit")
    def submit(model, keys):
        targets, lanes_in, dispatch = prepared_groups.pop(model, None) or setup(
            model, keys
        )
        obs = getattr(dispatch, "prepared_obs", None)
        if obs is not None:
            dispatch.prepared_obs = None
            for row, lane in zip(obs, lanes_in, strict=True):
                row.decision = len(lane.choices) > 1
        else:
            obs = encode_batch(
                model,
                (tables[key].observation for key in keys),
                tables=lanes_in,
                targets=targets,
                dispatch=dispatch,
            )
        if compact and not isinstance(obs[0], wu_inputs.Key):
            obs[:] = [narrow(o) for o in obs]
        snapshots = None
        if defer:
            snapshots = (
                archive.capture(lanes_in, dispatch.specs)
                if archive and model is policy
                else None
            )
        capture = None
        if rollout_cache is not None and model is policy:
            keep = [
                i
                for i, k in enumerate(keys)
                if len(tables[k].choices) > 1
                and (not focus_only or tables[k].turn == drill_seats[k[0]])
            ]
            capture = (rollout_cache, keep)
            if keep and flow is not None:
                dispatch.decisions = flow.decisions(len(keep))
        if linked is not None:
            dispatch.timeline = linked
            dispatch.retain = (
                [(i, id(obs[i])) for i in keep] if capture is not None else []
            )
        if dispatch is not None:
            dispatch.pipeline = pipeline
        batch = predict(
            model,
            obs,
            flow.uniforms.index_select(0, flow.batch_ids[int(model is not policy)])
            if device_rng
            else [rngs[k].random() for k in keys],
            forecast_for(model),
            **({"dispatch": dispatch} if dispatch is not None else {}),
            **({"capture": capture} if capture is not None else {}),
        )
        return model, keys, targets, dispatch, obs, snapshots, batch

    @latency.timed("read_schedule")
    def read_schedule():
        groups, deals, finished = flow.read()
        delta = flow.settle()
        report = None
        if special is not None and (deals or finished):
            report = special.close(flow, delta, deals, finished)
        return groups, deals, finished, delta, report

    def apply_credit(settled, bonuses, credits):
        for (key, t, tracked, _), bonus in zip(settled, bonuses, strict=True):
            seed = key[0]
            delta = [
                new - old for new, old in zip(bonus, previous_bonus[key], strict=True)
            ]
            previous_bonus[key] = bonus
            counts["grp_boundaries"] += 1
            counts["grp_abs_bonus_delta"] += sum(abs(delta[s]) for s in tracked)
            if rare_prism and legacy_reviews:
                credits.append(
                    (seed, t.for_review() if defer and not pipeline else t, delta)
                )
            for s in tracked:
                credit_round(
                    paths[seed, s],
                    0 if rank_only else t.result["delta"][s],
                    None,
                    bonus_delta=delta[s],
                )

    deferred_credit = None
    live_start = perf_counter()
    if timer:
        timer.details["init_seconds"] = live_start - init_start
        timer.details["prism_wave_pairs"] = paired.width if paired else 0
    with wu_review.Reviews(defer, timer) as queue:
        while scheduled if flow is not None else tables:
            rare_credits = []
            completed_matches = []
            lanes = len(tables)
            report(
                "연습" if single_round else "자기대국",
                pending_steps=paired.pending_steps if paired else 0,
            )
            if not per_lane_clock and window and tick and tick % window == 0:
                for key, path in paths.items():
                    if path and (not cuts[key] or len(path) != cuts[key][-1]):
                        cuts[key].append(len(path))
            tick += 1
            groups = defaultdict(list)
            if flow is not None:
                for group, keys in scheduled:
                    if group < 2:
                        groups[(policy, rival)[group]] = keys
            else:
                for key, t in tables.items():
                    model = policy if training or t.turn == key[1] else reference
                    if not live(key[0], t.turn):
                        model = rival
                    groups[model].append(key)
            # Independent current and league seats can be submitted before
            # the CPU reads either result. Preserve the original commit order.
            pending = (submit(model, keys) for model, keys in groups.items())
            commit_deal = None
            if pipeline or ahead:
                pending = list(pending)
                if ahead and not pipeline:
                    # Exercise the same order in CPU compatibility tests.
                    for *_, dispatch, obs, snapshots, batch in pending:
                        dispatch.early = dispatch.finish(batch)
                if flow is not None:
                    flow.advance()
                if deferred_credit is not None:
                    ready, host, settled = deferred_credit
                    ready.synchronize()
                    prior = []
                    apply_credit(settled, host.tolist(), prior)
                    if prior:
                        queue.submit(finish_reviews, prior, [])
                    deferred_credit = None
            # The live decisions have been issued. Make progress on finalized
            # branches before reading the live report. No simultaneous writes
            # to the live tables, and never run inference on the review thread.
            if paired is not None:
                if paired.overlap:
                    issued = paired.tick()
                else:
                    waves = (
                        len(paired.active)
                        if coalesce or 2 * lanes <= table_count
                        else 1
                    )
                    issued = sum(paired.advance() or 0 for _ in range(max(1, waves)))
                if issued and timer:
                    if "prism_first_seconds" not in timer.details:
                        timer.details["prism_first_seconds"] = (
                            perf_counter() - live_start
                        )
                        timer.details["prism_first_finished"] = table_count - lanes
                    timer.native["prism_live_steps"] += issued
            if ahead:
                scheduled, pending_deals, finished, delta, report_special = (
                    read_schedule()
                )
                if flow.auto_deal:
                    flow.slots = flow.next_slots
                if pending_deals:
                    commit_deal = engine.mirror_deals(
                        pending_deals, flow.slots[flow.deals], flow.walls[flow.deals]
                    )
                prepare_groups(scheduled)
                if timer and timer.phase:
                    timer.native["ahead_ticks"] += 1
            elif paired is not None:
                paired.flush()
            for model, keys, targets, dispatch, obs, snapshots, batch in pending:
                if callable(batch):
                    batch = batch()
                if defer:
                    notes = []
                transitions = {}
                if use_wu:
                    transitions = (
                        dispatch.early
                        if ahead and not pipeline
                        else dispatch.finish(batch)
                        if dispatch is not None
                        else engine.prepare(
                            (tables[key] for key in keys), (row[0] for row in batch)
                        )
                    )
                for lane, (key, o, (a, logp, v, forecast)) in enumerate(
                    zip(keys, obs, batch, strict=True)
                ):
                    if timer:
                        timer.switch("labels")
                    seed, focus = key
                    t = tables[key]
                    seat = t.turn
                    learner = model is policy and (
                        not focus_only or seat == drill_seats[seed]
                    )
                    c = t.choices[a]
                    if per_lane_clock and window:
                        if lane_steps[key] and lane_steps[key] % window == 0:
                            for player in range(4):
                                seat_key = (seed, player)
                                path = paths.get(seat_key)
                                if path and (
                                    not cuts[seat_key]
                                    or len(path) != cuts[seat_key][-1]
                                ):
                                    cuts[seat_key].append(len(path))
                        lane_steps[key] += 1
                    drill = exercises.pop(key, None)
                    if drill:
                        name, pair = drill
                        chosen = (
                            "first"
                            if a == pair[0]
                            else "second"
                            if a == pair[1]
                            else "other"
                        )
                        if riichi_offset is not None and name.startswith("riichi_"):
                            riichi_starts[key] = name
                        counts[f"scenario.{name}.{chosen}"] += 1
                        exercise_rows[id(o)] = name
                    if key in endgame_offers:
                        name = endgame_offers.pop(key)
                        counts[f"scenario.endgame_{name}.{c.kind}"] += 1
                    if key in scenarios:
                        scenarios[key].log_choice(
                            counts, t.observation, c, learner=learner
                        )
                    counts["env_steps"] += 1
                    if learner:
                        counts["actions." + c.kind] += 1
                        for kind in {choice.kind for choice in t.choices}:
                            counts["offers." + kind] += 1
                            if (
                                kind == "yao9"
                                and use_wu
                                and training
                                and start == "normal"
                            ):
                                # The offer includes the first draw. Pairs count once.
                                n = len(
                                    {tile // 4 for tile in t.hand}.intersection(ORPHANS)
                                )
                                counts[f"offers.yao9.{n}"] += 1
                                counts[f"actions.yao9.{n}"] += int(c.kind == "yao9")
                            elif kind == "riichi" and riichi_choices is not None:
                                offered = riichi_choices.setdefault(key, {})
                                if start == "normal":
                                    _riichi_offer(
                                        counts, offered, t, c, transitions[id(t)]
                                    )
                                else:
                                    now = c.kind == "riichi"
                                    offered[seat] = (offered.get(seat, (now,))[0], now)
                            elif (
                                kind in ("ron", "tsumo")
                                and riichi_choices is not None
                                and start == "normal"
                                and t.round == 7
                            ):
                                _south4_offer(
                                    counts, t.observation, kind, c.kind == "pass"
                                )
                            elif (
                                kind == "ankan"
                                and riichi_choices is not None
                                and start == "normal"
                                and t.observation.seats[seat].reached
                            ):
                                counts["riichi.ankan.offers"] += 1
                                counts["riichi.ankan.taken"] += int(c.kind == "ankan")
                    if training and learner and len(t.choices) > 1:
                        if kan_study is not None:
                            kan_study.decision(seed, t)
                        paths[seed, seat].append(PolicyStep(o, a, 0.0, logp, v))
                        if flow is not None and rollout_cache is None:
                            host_order[id(o)] = None
                    if defer:
                        before = t.for_review(snapshots[lane] if snapshots else None)
                    else:
                        annotate(
                            key,
                            t,
                            o,
                            a,
                            logp,
                            forecast,
                            learner,
                            drill,
                            model is policy,
                            lane,
                            targets,
                            dispatch.review if dispatch else None,
                        )
                    if timer:
                        timer.switch("environment")
                    if use_wu:
                        t.commit(a, transitions.pop(id(t)))
                    elif native is None:
                        t.play(a)
                    else:
                        native.play(seed, t, a)
                    if timer:
                        timer.switch("other")
                    if defer:
                        settled = t.for_review() if t.phase != "play" else None
                        notes.append(
                            (
                                key,
                                before,
                                o,
                                a,
                                logp,
                                forecast,
                                learner,
                                drill,
                                model is policy,
                                lane,
                                t._row,
                                settled,
                            )
                        )
                    else:
                        after_action(
                            key, seat, c, t, None, t if t.phase != "play" else None
                        )
                    if t.phase == "play":
                        continue
                    counts["rounds"] += 1
                    result = t.result
                    if riichi_choices is not None and key in riichi_choices:
                        _riichi_settlement(
                            counts,
                            riichi_choices.pop(key),
                            t.log,
                            result["wins"],
                            exercise=riichi_starts.pop(key, None),
                        )
                    if key in scenarios:
                        scenarios[key].log_result(counts, result)
                    if key in liability_exercises:
                        # Distinguish offering the tile, becoming liable, and
                        # actually paying. Never count the quote as a settlement.
                        name = liability_exercises[key]
                        learner_seat = drill_seats[seed]
                        liable = {
                            s
                            for s, p in enumerate(t.board.players)
                            if p.pao_who == learner_seat
                        }
                        counts[f"scenario.{name}.liable"] += int(bool(liable))
                        counts[f"scenario.{name}.paid_points"] += sum(
                            w["payments"][learner_seat]
                            for w in result["wins"]
                            if w["seat"] in liable
                        )
                    if key in yaku_exercises:
                        name = yaku_exercises[key]
                        for win in result["wins"]:
                            if win["seat"] == drill_seats[seed]:
                                counts[f"scenario.{name}.wins"] += 1
                                counts[f"scenario.{name}.yakuman_{win['yakuman']}"] += (
                                    int(bool(win["yakuman"]))
                                )
                                for yaku_id, _ in win["yaku"]:
                                    counts[f"scenario.{name}.yaku_{yaku_id}"] += 1
                        if drill_seats[seed] in result["nagashi"]:
                            counts[f"scenario.{name}.nagashi"] += 1
                    if result["draw"]:
                        counts["draws." + result["draw"]] += 1
                    tracked = (
                        [drill_seats[seed]]
                        if focus_only
                        else [s for s in range(4) if live(seed, s)]
                        if training
                        else [focus]
                    )
                    if (
                        track_forecast
                        and not use_linked
                        and getattr(policy, "placement_outcomes", False)
                        and not single_round
                    ):
                        scores = t.scores()
                        for s in tracked:
                            steps = paths[seed, s]
                            rank = placement.index(scores, s)
                            if getattr(policy, "all_seat_ranks", False):
                                rivals = tuple(
                                    placement.index(scores, (s + j) % 4)
                                    for j in (1, 2, 3)
                                )
                            for step in steps[hand_start[seed, s] :]:
                                supervision["hand_rank", id(step.obs)] = rank
                                if getattr(policy, "all_seat_ranks", False):
                                    supervision["rival_hand", id(step.obs)] = rivals
                            hand_start[seed, s] = len(steps)
                    counts["seat_rounds"] += len(tracked)
                    if result["draw"] in ("exhaustive", "nm"):
                        counts["draw_seats"] += len(tracked)
                        counts["tenpai"] += sum(s in tracked for s in result["tenpai"])
                    counts["wins"] += sum(w["seat"] in tracked for w in result["wins"])
                    if kan_study is not None:
                        kan_study.settle(seed, t, tracked)
                        if t.round == 7:
                            _south4_result(counts, t, tracked)
                        for win in result["wins"]:
                            if win["seat"] in tracked:
                                _actor_win(counts, win)
                        if rare_prism:
                            for win in result["wins"]:
                                counts["rare.wins.total"] += 1
                                counts["rare.wins.yakuman_win"] += int(
                                    win["limit"] == 5
                                )
                                tags = {k for k, _ in win["yaku"]}
                                for name, code in SCORED.items():
                                    if code in tags:
                                        counts["rare.wins." + name] += 1
                    if training and drill_block is not None:
                        for win in result["wins"]:
                            if win["seat"] in tracked:
                                for kind, _ in win["yaku"]:
                                    yaku = YAKUS[kind].replace(" ", "_")
                                    counts[f"settled.learner_yaku.{yaku}"] += 1
                    # Each winning seat contributes once even when many earlier
                    # decisions received the same delayed forecast label.
                    if track_forecast:
                        for win in result["wins"]:
                            counts["settled.winners"] += 1
                            for goal, hit in zip(
                                hand_forecast.GOALS,
                                hand_forecast.goals(win),
                                strict=True,
                            ):
                                if hit:
                                    counts["settled." + goal] += 1
                    counts["dealt_in"] += any(
                        w.get("from") in tracked for w in result["wins"]
                    )
                    if single_round:
                        # Even a real South-4 ending here is a drill. Do not
                        # invent earlier rounds, final-rank labels or GRP rows.
                        if not device_pay:
                            for s in tracked:
                                credit_round(paths[seed, s], result["delta"][s], None)
                        counts["practice_rounds"] += 1
                        counts["practice_match_endings"] += int(t.phase == "end")
                        if selectors:
                            completed_matches.append(seed)
                        if flow is None:
                            del tables[key]
                        continue
                    if not device_pay and t.phase == "round":
                        boundary = [
                            int(result["next_round"]),
                            int(result["next_honba"]),
                            *t.scores(),
                        ]
                        if record_grp and training and start == "normal":
                            boundaries[seed].append(boundary)
                    if (
                        device_pay
                        and rare_prism
                        and legacy_reviews
                        and t.phase == "end"
                    ):
                        rare_credits.append(
                            (seed, t.for_review() if defer else t, None)
                        )
                    if not device_pay and training and round_rewards:
                        bonus_delta = [0.0] * 4
                        if grp is not None and t.phase == "round":
                            pending_credit.append(
                                (key, t, tracked, [t.board.num_round, *boundary])
                            )
                        else:
                            if rare_prism and legacy_reviews:
                                rare_credits.append(
                                    (seed, t.for_review() if defer else t, bonus_delta)
                                )
                            for s in tracked:
                                final = (
                                    None
                                    if result["points"] is None
                                    else result["points"][s]
                                )
                                if rank_only and final is not None:
                                    final = (
                                        rank_utility[placement.index(t.scores(), s)]
                                        / 1000
                                    )
                                credit_round(
                                    paths[seed, s],
                                    0 if rank_only else result["delta"][s],
                                    final,
                                )
                    if t.phase == "round":
                        if start in ("defense", "endgame"):
                            t._state.game.wall_transform = transform_wall(
                                None, mirror(seed)
                            )
                        elif (
                            not resident_deals
                            and shuffle_opening
                            and key not in scenarios
                        ):
                            t._state.game.wall_transform = transform_wall(
                                transform(t.board.oya), mirror(seed)
                            )
                        if native is None and flow is None:
                            pending_deals.append(t)
                        continue
                    points = result["points"]
                    scores = t.scores()
                    counts["ties"] += len(set(scores)) == 1
                    counts["matches"] += 1
                    # Settlement awards placement bonuses and initial-seat tiebreaks.
                    order = sorted(range(4), key=lambda i: (-scores[i], i))
                    if seed in boundaries:
                        grp_games.append(
                            {
                                "seed": seed,
                                "length": t.board.num_round,
                                "boundaries": boundaries.pop(seed),
                                "ranks": [order.index(s) + 1 for s in range(4)],
                                "points": points,
                            }
                        )
                    for s in tracked:
                        if training:
                            steps = paths[seed, s]
                            if (
                                track_forecast
                                and policy.rank_forecast
                                and not use_linked
                            ):
                                if getattr(policy, "all_seat_ranks", False):
                                    rivals = tuple(
                                        order.index((s + j) % 4) for j in (1, 2, 3)
                                    )
                                for step in steps:
                                    supervision["rank", id(step.obs)] = order.index(s)
                                    if getattr(policy, "all_seat_ranks", False):
                                        supervision["rival_final", id(step.obs)] = (
                                            rivals
                                        )
                            if steps and not round_rewards and not device_pay:
                                steps[-1] = replace(
                                    steps[-1], reward=points[s] / POINT_SCALE
                                )
                        else:
                            results.append(
                                {
                                    "seed": seed,
                                    "seat": s,
                                    "points": points[s],
                                    "score": scores[s],
                                    "rank": order.index(s) + 1,
                                }
                            )
                    if selectors:
                        completed_matches.append(seed)
                    if flow is None:
                        del tables[key]
                if defer:
                    queue.submit(
                        process_notes, notes, targets, dispatch.review, dispatch.sidecar
                    )
                    del notes, snapshots
            if flow is not None:
                if not ahead:
                    if not pipeline:
                        flow.advance()
                    scheduled, pending_deals, finished, delta, report_special = (
                        read_schedule()
                    )
                if device_pay and rare_prism and pending_deals and legacy_reviews:
                    # Only a comparison bit per seat is needed by PRISM.
                    flat = delta.abs() <= FLAT * (max(rank_utility) - min(rank_utility))
                    packet = (
                        wu_review.stage_report(flat) if flat.is_cuda else (None, flat)
                    )
                    views = [
                        (flow.keys[t.slot // 2][0], t.for_review())
                        for t in pending_deals
                    ]
                    queue.submit(review_edges, *packet, views)
                for key in finished:
                    del tables[key]
            if pending_credit:
                boards = torch.as_tensor(
                    [row[-1] for row in pending_credit], device=grp_device
                )
                bonuses = mahjong_grp.placement(grp, boards, rank_utility)
                if pipeline and bonuses.is_cuda:
                    # GRP changes the training reward only. Freeze metadata before
                    # the new deal and apply credit before appending the next step.
                    host = torch.empty_like(bonuses, device="cpu", pin_memory=True)
                    host.copy_(bonuses, non_blocking=True)
                    ready = torch.cuda.current_stream(bonuses.device).record_event()
                    settled = [
                        (k, t.for_review(), tracked, b)
                        for k, t, tracked, b in pending_credit
                    ]
                    deferred_credit = ready, host, settled
                else:
                    apply_credit(pending_credit, bonuses.tolist(), rare_credits)
                pending_credit.clear()
            if special is not None:
                if finished or (rare_credits and audit_special):
                    queue.submit(
                        finish_reviews,
                        rare_credits,
                        [key[0] for key in finished],
                        report_special,
                    )
            elif rare_credits or completed_matches:
                queue.submit(finish_reviews, rare_credits, completed_matches)
            if paired is not None and not defer and single_round:
                paired.end_batch()
            if pending_deals:
                if commit_deal:
                    commit_deal()
                elif use_wu:
                    if not resident_deals:
                        wu_wall.deal(pending_deals)
                        walls.refresh(pending_deals)
                    engine.deal(
                        pending_deals,
                        jobs=flow.jobs() if flow is not None else None,
                        schedule=flow,
                    )
                else:
                    for t in pending_deals:
                        t.deal()
                pending_deals.clear()
            if native is not None:
                # Advance all live lanes together, including historical seats.
                # New deals and settlement checks precede the next policy call.
                if timer:
                    timer.switch("environment")
                native.advance()
                if timer:
                    timer.switch("other")
            if timer:
                if flow is not None:
                    timer.native["live_slots"] += min(lanes, flow.capacity)
                    timer.native["slot_budget"] += flow.capacity
                timer.batch(sum(map(len, groups.values())) if per_lane_clock else lanes)
    if rotating:
        flow.rolling.finish()
    if timer:
        timer.details["live_seconds"] = perf_counter() - live_start
        timer.details["live_ticks"] = tick
    if deferred_credit is not None:
        raise RuntimeError("missing continuation after GRP boundary")
    if flow is not None and rollout_cache is not None:
        # First decisions can arrive in a different order as only some
        # tables need a preview. The archive stays in seed/seat order.
        paths = dict(sorted(paths.items()))

    def finish_history():
        nonlocal grp_games
        history = flow.history(rollout_cache)
        if audit_progress:
            check_history(history, grp_games)
        if device_pay:
            grp_games = history
            if flow.boundaries:
                counts["grp_boundaries"] = flow.boundaries
                counts["grp_abs_bonus_delta"] = float(flow.stats)

    prep_event = None
    if (
        paired is not None
        and paired.overlap
        and flow is not None
        and engine.cuda
        and rollout_cache is not None
        and not audit_progress
        and paired.completed < paired.published
    ):
        prep_event = flow.prepare_targets(paths, rollout_cache, linked)
    else:
        if flow is not None:
            flow.finish(paths, rollout_cache, audit=audit_progress, order=host_order)
            finish_history()
        if linked is not None:
            linked.resolve()
            if use_linked:
                linked.metrics()
    # All finalized matches have been published. Drain any remaining trials.
    counts.update(review_counts)
    if time_selection:
        timer.native.update(review_times)
    report("대국 정산 완료")
    if timer:
        timer.finish()
    if native is not None:
        counts.update(native.stats)
    if selectors:
        if single_round:
            counts["practice_reserved"] = sum(
                int(s.required) for s in selectors.values()
            )
            counts["practice_unavailable"] = (
                len(selectors) - counts["practice_reserved"]
            )
        if prism_selection and start == "normal":
            counts["final_win_reviews"] = sum(len(s.finals) for s in selectors.values())

        # Aggregate outcomes in family-major order independent of scheduling.
        def gathered(group):
            return [r for seed in selectors for r in selected[seed][group]]

        roots = gathered(0) + gathered(1) + gathered(2)
        extra = gathered(3)
        uncommon = gathered(4)
        candidates = roots + extra + uncommon
        if timer:
            timer.details["prism_begin_ns"] = monotonic_ns()
        if candidates and timer:
            timer.start("prism")
        if paired is not None:
            counts["prism_live_steps"] = paired.live_steps
            counts["prism_live_pairs"] = paired.completed
            tail_start = perf_counter()
            counts["prism_tail_steps"] = 0
            if timer:
                timer.details.update(
                    prism_pairs=len(candidates),
                    prism_live_pairs=paired.completed,
                    prism_live_steps=paired.live_steps,
                    prism_unstarted_pairs=len(candidates) - paired.launched,
                )
            if paired.remaining:
                raise RuntimeError(f"missing {paired.remaining} PRISM sources")
            counts["prism_early_waves"] = paired.early_waves
            counts["prism_early_roots"] = paired.early_roots
            counts["prism_unstarted_pairs"] = len(candidates) - paired.launched
            while True:
                issued = (
                    paired.tick(drain=True)
                    if paired.overlap
                    else paired.advance(drain=True)
                )
                if issued is None:
                    break
                if not paired.overlap and coalesce and issued:
                    for _ in range(len(paired.active) - 1):
                        issued += paired.advance(drain=True) or 0
                paired.flush()
                counts["prism_tail_steps"] += issued
                if issued and timer:
                    timer.batch(issued)
                report(
                    "PRISM 후보 평가",
                    current=paired.completed,
                    total=len(candidates),
                    pending_steps=paired.pending_steps,
                )
            counts["prism_tail_seconds"] = perf_counter() - tail_start
            counts["prism_queue_budget"] = paired.queued_budget
            counts["prism_queue_idle"] = paired.idle
            counts["prism_queue_below_half"] = paired.blocked
            counts["prism_overlap_workers"] = int(paired.overlap)
            counts["prism_refill_waves"] = paired.refills
            if timer:
                timer.details.update(
                    prism_tail_steps=counts["prism_tail_steps"],
                    prism_peak=paired.peak,
                    prism_limit=prism_batch,
                    prism_refills=paired.refills,
                    prism_early_roots=paired.early_roots,
                    prism_overlap=paired.overlap,
                )
            if paired.completed != len(candidates) or paired.pending_steps:
                raise RuntimeError("incomplete PRISM branch pipeline")
        else:
            tail_start = perf_counter()
            limit = limit or max(1, len(candidates))
            for offset, wave in cf.waves(candidates, 2 * limit):
                notify = partial(
                    report, "PRISM 후보 평가", current=offset, total=len(candidates)
                )
                notify()
                cf.evaluate(
                    wave,
                    **trial_args,
                    timer=timer,
                    notify=notify if progress else None,
                )
            if timer and eligible:
                counts["prism_tail_seconds"] = perf_counter() - tail_start
                counts["prism_tail_steps"] = counts["branch_steps"]
                timer.details.update(
                    prism_pairs=len(candidates),
                    prism_tail_steps=counts["branch_steps"],
                    prism_unstarted_pairs=len(candidates),
                    prism_live_steps=0,
                    prism_live_pairs=0,
                )
        if timer:
            timer.details["prism_end_ns"] = monotonic_ns()
        report(
            "PRISM 정산",
            current=len(candidates),
            total=len(candidates),
            prism_rollouts=counts["branch_rollouts"],
            prism_repeats=branch_repeats,
            prism_actions=counts["branch_rollouts"] // branch_repeats,
            prism_shuffle=paired_walls,
        )
        if candidates and timer:
            timer.finish()
        if prep_event is not None:
            # GPU-side dependency only. No policy update runs until both
            # real targets and all same-policy comparisons are available.
            counts["prism_prep_workers"] = 1
            counts["prism_prep_ready"] = int(prep_event.query())
            torch.cuda.current_stream(flow.states.device).wait_event(prep_event)
            finish_history()
        for root in roots:
            if root.kind == "defense_ron_error":
                gap = supervision["branch", root.obs_id].gap
                better = "no_ron" if gap > 0 else "ron_possible" if gap < 0 else "tie"
                counts["defense.ron_error_outcome." + better] += 1
            if root.kind == "defense_sacrifice":
                gap = supervision["branch", root.obs_id].gap
                better = "fold" if gap > 0 else "push" if gap < 0 else "tie"
                counts["defense.sacrifice." + better] += 1
        for root in extra:
            comparison = supervision["branch", root.obs_id]
            if root.kind.startswith("change_"):
                result = (
                    "switch"
                    if comparison.gap > 0
                    else "keep"
                    if comparison.gap < 0
                    else "tie"
                )
                counts[f"change.outcome.{root.kind[7:]}.{result}"] += 1
                if min(comparison.trial_gaps) < 0 < max(comparison.trial_gaps):
                    counts["change.reversal"] += 1
            else:
                mahjong_tactics.record_result(root, comparison, counts)
        if rollin is not None:
            counts["prism_rollin_rows"] = rollin.n
        counts["total_env_steps"] = counts["env_steps"] + counts["branch_steps"]
        for obs_id, name in exercise_rows.items():
            # The reserved pair is independent of the action sampled for PPO.
            gap = supervision["branch", obs_id].gap
            counts[f"scenario.{name}.second_minus_first"] += gap
            counts[f"scenario.{name}.second_better"] += int(gap > 0)
            counts[f"scenario.{name}.first_better"] += int(gap < 0)
            counts[f"scenario.{name}.ties"] += int(gap == 0)
    if kan_study is not None:
        counts.update(kan_study.report(candidates if selectors else ()))
    if use_linked:
        linked.finish_metrics(supervision)
    if track_forecast and policy.rank_changes:
        # Decision-level support, not independent wins or distinct games.
        for path in paths.values():
            for step in path:
                key = id(step.obs)
                row = supervision.get(key)
                if row is not None:
                    risks = row[:3, opponents.RISK_COLUMNS].reshape(-1, 2)
                    counts["settled.ron_opportunities"] += int((risks[:, 0] >= 0).sum())
                    counts["settled.ron_overtaken"] += int((risks[:, 0] == 1).sum())
                    counts["settled.ron_rank_drop"] += int((risks[:, 1] == 1).sum())
                future = supervision.get(("forecast", key))
                if future is not None:
                    for won, crossed, dropped in future.tsumo_risks:
                        if won:
                            counts["settled.tsumo_observations"] += 1
                            counts["settled.tsumo_overtaken"] += crossed
                            counts["settled.tsumo_rank_drop"] += dropped
    stats = dict(counts)
    if watch:
        stats["yaku_samples"] = samples
    if track_forecast:
        goals = (
            hand_forecast.SINGLE_GOALS
            if getattr(policy, "score_routes", False)
            else hand_forecast.GOALS
        )
        stats.update(
            hand_forecast.metrics(
                forecast_rows,
                supervision,
                goals=goals,
                calibrated=getattr(policy, "calculated_hand", False),
            )
        )
    stats.update(
        win_rate=counts["wins"] / counts["seat_rounds"],
        deal_in_rate=counts["dealt_in"] / counts["seat_rounds"],
        tenpai_rate=counts["tenpai"] / counts["draw_seats"]
        if counts["draw_seats"]
        else None,
        matches=counts["matches"],
        tie_rate=counts["ties"] / counts["matches"] if counts["matches"] else None,
    )
    if grp_games:
        stats["grp"] = sorted(grp_games, key=lambda row: row["seed"])
    if results:
        for field in ("points", "rank", "score"):
            stats["mean_" + field] = sum(r[field] for r in results) / len(results)
        stats["first_rate"] = sum(r["rank"] == 1 for r in results) / len(results)
        stats["last_rate"] = sum(r["rank"] == 4 for r in results) / len(results)
        stats["results"] = results
    return [
        segment
        for key, path in paths.items()
        for segment in split_path(path, cuts.get(key, ()))
    ], stats


def split_path(path, cuts):
    """Settle the whole match first. Bootstrap only from this same seat."""
    start = 0
    for end in cuts:
        if end < len(path):
            yield Rollout(tuple(path[start:end]), path[end].value, False, True)
            start = end
    if start < len(path):
        yield Rollout(tuple(path[start:]), 0.0, True, False)


def update(policy, optimizer, paths, epochs):
    # At gamma=lambda=1 the target is the remaining settlement. With early
    # payments, a later action no longer receives credit for previous rounds.
    cfg = ppo.PPO(gamma=1.0, gae_lambda=1.0)
    count = sum(len(r.steps) for r in paths)
    if not count:
        raise ValueError("no decisions")
    for _ in range(epochs):
        optimizer.zero_grad(set_to_none=True)
        metrics = Counter()
        for path in paths:
            terms = ppo.terms(policy, [path], cfg)
            mass = len(path.steps) / count
            (mass * terms.combine(1, cfg.value_coef, cfg.entropy_coef)).backward()
            for key in ("actor", "critic", "entropy"):
                metrics[key] += mass * getattr(terms, key).item()
        metrics["grad_norm"] = torch.nn.utils.clip_grad_norm_(
            policy.parameters(), 1.0, error_if_nonfinite=True
        ).item()
        optimizer.step()
    return {"ppo_steps": count, **metrics}


def batches(n, size, microbatch):
    for logical in torch.randperm(n).tensor_split((n + size - 1) // size):
        pieces = (len(logical) + microbatch - 1) // microbatch if microbatch else 1
        for i, ix in enumerate(logical.tensor_split(pieces)):
            yield ix, len(logical), i == 0, i + 1 == pieces


def _sync_last_microbatch(stream, parallel):
    """Keep forward and backward inside no_sync until the optimizer boundary."""
    for item in stream:
        if item[3]:  # last microbatch of this logical batch
            yield item
        else:
            with parallel.no_sync():
                yield item


def minibatch_update(
    policy,
    optimizer,
    paths,
    epochs,
    size,
    gae_lambda,
    *,
    supervision=None,
    aux_weight=0.0,
    call_weight=0.0,
    gate_balance=0.0,
    value_lambda=None,
    entropy_coef=0.01,
    critic_lr=None,
    predictor_lr=None,
    freeze_predictor=False,
    ron_pair_weight=0.0,
    defense_weight=1.0,
    clip=ppo.PPO.clip,
    branch_weight=0.0,
    q_weight=0.0,
    rare_yaku_weight=1.0,
    forward=None,
    microbatch=0,
    progress=None,
    ddp_config=None,
):
    """Compute GAE per seat before shuffling. Normalize actor advantages only."""
    cfg = ppo.PPO(
        gamma=1.0, gae_lambda=gae_lambda, entropy_coef=entropy_coef, clip=clip
    )
    steps = [s for path in paths for s in path.steps]
    n = len(steps)
    if not n:
        raise ValueError("no decisions")
    device = next(policy.parameters()).device
    frozen = wu_rollout.decisions(steps, device)
    old = (
        frozen[:, 1].float()
        if frozen is not None
        else torch.tensor([s.log_prob for s in steps]).to(device, non_blocking=True)
    )
    resident = isinstance(steps[0].obs, wu_rollout.Row) and (
        old.is_cuda or frozen is not None
    )
    chosen_ids = ignored = None
    if resident:
        chosen_ids = (
            frozen[:, 0].long()
            if frozen is not None
            else torch.tensor([s.action for s in steps], dtype=torch.long).to(
                device, non_blocking=True
            )
        )
    if call_weight and (supervision is None or policy.open_hand is None):
        raise ValueError("missing open hand heads or targets")
    if aux_weight:
        if supervision is None or policy.opponents is None:
            raise ValueError("missing opponent heads or targets")
        ignored = np.full(policy.opponents.target_shape, -1, dtype=np.int8)
    if q_weight and getattr(policy, "critic_features", None) is None:
        raise ValueError("Q supervision requires the aligned critic")
    n_pairs = 0
    pair_bank = None
    if branch_weight or (q_weight and supervision is not None):
        if supervision is None:
            raise ValueError("branch loss requires fresh comparisons")
        if resident:
            pair_bank, n_pairs = cf.comparison_bank(steps, supervision, device)
        else:
            n_pairs = sum(("branch", id(s.obs)) in supervision for s in steps)
    payments = wu_rollout.payments(steps, device)
    central = frozen is not None and frozen.size(1) == 8
    if getattr(policy, "central", None) is not None and (
        not q_weight or frozen is None
    ):
        raise ValueError("VRPO needs Q supervision and frozen WU decisions")
    if central:
        if not q_weight or getattr(policy, "central", None) is None:
            raise ValueError("VRPO records need the central Q critic")
        adv = frozen[:, 3].float()
        targets = frozen[:, 4].float()
        returns = targets - frozen[:, 2].float()
    elif old.is_cuda or payments is not None:
        adv, returns, targets = ppo.rollout_targets(
            paths,
            steps,
            cfg,
            value_lambda,
            device=device,
            rewards=payments,
            values=frozen[:, 2] if frozen is not None else None,
        )
    else:
        adv = old.new_tensor([a for path in paths for a in ppo.gae(path, cfg)])
        returns = adv
        if value_lambda is not None and value_lambda != gae_lambda:
            vcfg = replace(cfg, gae_lambda=value_lambda)
            returns = old.new_tensor([a for path in paths for a in ppo.gae(path, vcfg)])
        rollout_values = old.new_tensor([s.value for s in steps])
        targets = returns + rollout_values
    histogram = not central and getattr(policy, "value_head", "mse") == "hlgauss"
    adv = (adv - adv.mean()) / adv.std(unbiased=False).clamp_min(1e-8)
    forecast = bool(aux_weight and policy.has_forecast)
    rank_index = rank_trials = response_trials = None
    if forecast and n_pairs and getattr(policy, "placement_outcomes", False):
        rank_index, rank_trials, response_trials = cf.placement_bank(
            steps, supervision, device, responses=True
        )
    with_heads = bool(
        aux_weight
        or call_weight
        or gate_balance
        or histogram
        or branch_weight
        or q_weight
    )
    labels = bool(aux_weight or call_weight)
    plan = None
    has_rollin = resident and any(
        getattr(path.steps[0].obs.bank, "rollin", None) is not None
        for path in paths
        if path.steps
    )
    if (
        resident
        and (with_heads or has_rollin)
        and (not labels or steps[0].obs.bank.truth is not None)
        and (
            has_rollin
            or os.getenv("WU_DEVICE_MINIBATCH", "1" if old.is_cuda else "0") != "0"
        )
    ):
        from vlm_rl.envs.mahjong.wu_minibatch import DeviceBatches

        plan = DeviceBatches(
            steps,
            device,
            labels=labels,
            reviews=supervision if forecast else None,
            forward=forward,
        )

    if has_rollin and plan is None:
        raise ValueError(
            "WU roll-ins require resident inputs with matching target labels"
        )
    tensors = {
        "rollin_scale": wu_rollin.rms(plan, device),
        "old": old,
        "adv": adv,
        "targets": targets,
        "chosen_ids": chosen_ids,
        "pair_bank": pair_bank,
        "rank_index": rank_index,
        "rank_trials": rank_trials,
        "response_trials": response_trials,
        "vector_targets": frozen[:, 4:].float() if central else None,
    }
    extra = sum(len(b.rows) for b in wu_rollin.banks(plan))
    options = {
        "rollin_rows": extra,
        "cfg": cfg,
        "critic_lr": critic_lr,
        "predictor_lr": predictor_lr,
        "freeze_predictor": freeze_predictor,
        "ron_pair_weight": ron_pair_weight,
        "defense_weight": defense_weight,
        "n": n,
        "epochs": epochs,
        "size": size,
        "microbatch": microbatch,
        "n_pairs": n_pairs,
        "aux_weight": aux_weight,
        "call_weight": call_weight,
        "gate_balance": gate_balance,
        "branch_weight": branch_weight,
        "q_weight": q_weight,
        "rare_yaku_weight": rare_yaku_weight,
        "forecast": forecast,
        "histogram": histogram,
        "labels": labels,
        "with_heads": with_heads,
        "resident": resident,
    }
    result = None
    if ddp_config is not None:
        from experiments import mahjong_wu_ddp

        if plan is None:
            raise ValueError("WU_DDP requires resident on-device minibatches")
        result = mahjong_wu_ddp.update(
            policy, optimizer, ddp_config, plan, tensors, options, progress
        )
    if result is None:
        if plan and response_trials is not None:
            # The loss consumes the original shanten and safety fields on
            # the reduction device when local DDP is unavailable.
            plan.replica_devices = ()
        result = _optimize(
            policy,
            optimizer,
            plan,
            forward,
            progress,
            steps=steps,
            supervision=supervision,
            ignored=ignored,
            **tensors,
            **options,
        )
        if ddp_config is not None and "ppo_timing" in result:
            result["ppo_timing"]["ddp_skipped"] = "sparse_practice"
    # Variance and clipping are properties of the entire frozen rollout.
    var = targets.var(unbiased=False)
    diagnostics = {
        "value_explained_variance": 1
        - returns.var(unbiased=False) / var.clamp_min(1e-8)
    }
    if histogram:
        diagnostics["value_clip_fraction"] = (
            (targets.abs() > policy.critic.centers[-1]).float().mean()
        )
    result.update(
        zip(diagnostics, torch.stack(list(diagnostics.values())).tolist(), strict=True)
    )
    result["ppo_prism_pairs"] = n_pairs
    result["prism_root_row_share"] = n_pairs / n
    result["prism_rollin_rows"] = extra
    result["prism_rollin_share"] = extra / (n + extra)
    result["prism_training_rows"] = extra + n_pairs
    result["prism_training_share"] = (extra + n_pairs) / (n + extra)
    nonzero = result["rollin_nonzero_rows"] = int(result["rollin_nonzero_rows"])
    result["rollin_zero_rows"] = extra - nonzero
    result["rollin_nonzero_rate"] = nonzero / extra if extra else 0.0
    result["rollin_nonzero_share"] = nonzero / (n + extra)
    return result


def _loss_vector(totals, terms, fraction, prefix=""):
    """Keep per-head numerators on device as a single vector per schema."""
    keys = tuple(prefix + name for name in terms)
    values = torch.stack(tuple(terms.values()))
    if keys in totals:
        totals[keys].add_(values.detach(), alpha=fraction)
    else:
        totals[keys] = values.detach() * fraction
    return values


def _optimize(
    policy,
    optimizer,
    plan,
    forward,
    progress,
    *,
    cfg,
    n,
    epochs,
    size,
    microbatch,
    n_pairs,
    aux_weight,
    call_weight,
    gate_balance,
    branch_weight,
    q_weight,
    rare_yaku_weight,
    forecast,
    histogram,
    labels,
    with_heads,
    resident,
    old,
    adv,
    targets,
    chosen_ids,
    pair_bank,
    rank_index=None,
    rank_trials=None,
    response_trials=None,
    critic_lr=None,
    predictor_lr=None,
    freeze_predictor=False,
    ron_pair_weight=0.0,
    defense_weight=1.0,
    vector_targets=None,
    rollin_scale=None,
    rollin_rows=0,
    steps=None,
    supervision=None,
    ignored=None,
    world=1,
):
    """Use identical PPO math for local and rank-local frozen inputs."""
    from vlm_rl.envs.mahjong import wu_fast

    before = wu_fast.stats()

    def timings():
        return {
            **timing.report(processed),
            **wu_fast.measurements(
                before, plan, suffix[0] if suffix is not None else None
            ),
            "batch_range": batch_rows,
            "optimizer_minibatch": size,
            "predictor_training": bool(aux_weight or call_weight)
            and not freeze_predictor,
        }

    device = old.device
    practice = getattr(policy, "central", None) is not None and vector_targets is None
    # Keep rank supervision and diagnostics. Exclude frozen observer gradients
    # from clipping, Adam moments and step counters, including under DDP.
    fixed = (
        [p for name, p in policy.named_parameters() if vrpo._opponent_predictor(name)]
        if freeze_predictor
        else ()
    )
    step_optimizer = vrpo.scheduled_step(
        policy,
        optimizer,
        critic_lr=critic_lr,
        predictor_lr=predictor_lr,
        practice=practice,
    )
    metrics = Counter()
    vectors = {}
    processed = 0
    asynchronous = resident and hasattr(torch, "_assert_async")
    devices = getattr(forward, "device_ids", ()) or (device,)
    timing = (
        latency.LearnerTimer(old, microbatch, devices) if plan and progress else None
    )
    if timing:
        from vlm_rl.envs.mahjong.wu_minibatch import batch_range

        batch_rows = batch_range(n, size, microbatch)
    accumulate = (
        plan
        and hasattr(forward, "accumulation")
        and os.getenv("WU_ACCUMULATE_REPLICAS", "1") != "0"
    )
    local = None
    broadcasts = 0
    from experiments.mahjong_wu_diagnostics import Predictions

    probes = Predictions()
    if response_trials is not None:
        from vlm_rl.envs.mahjong import wu_trial_loss

        trial_weight = response_weight()
    suffix = wu_rollin.learner(plan, device, forward, rollin_scale)
    distributed = isinstance(forward, torch.nn.parallel.DistributedDataParallel)
    request_join = os.getenv("WU_JOIN_ROLLIN") == "1"
    join_rollin = (
        request_join
        and suffix is not None
        and distributed
        and vector_targets is not None
        and with_heads
        and q_weight
        and not histogram
        and not gate_balance
    )
    for epoch in range(epochs):
        metrics.clear()
        vectors.clear()
        if suffix is not None:
            rolled = wu_rollin.updates(suffix, n, size, microbatch)
        # All ranks report the same keys even on a shard without roll-ins.
        metrics["rollin_actor_loss"] = old.new_zeros(())
        metrics["rollin_nonzero_rows"] = (
            (suffix[-1] != 0).float().sum() if suffix else old.new_zeros(())
        )
        # Split into nearly equal batches so the tail isn't over-weighted.
        if plan and response_trials is not None and len(plan.shards) == 1:
            stream = plan.epoch(size, microbatch, sparse=rank_index)
        else:
            stream = (
                plan.epoch(size, microbatch) if plan else batches(n, size, microbatch)
            )
        if isinstance(forward, torch.nn.parallel.DistributedDataParallel):
            stream = _sync_last_microbatch(stream, forward)
        if timing:
            timing.mark()
        for micro_index, item in enumerate(stream):
            review = ()
            roots = None
            if plan:
                ix, logical, first, last, inputs, linked = item[:6]
                if len(item) > 6:
                    roots = item[6]
                selected = chosen_ids.index_select(0, ix)
                if plan.reviews is not None:
                    review = plan.reviews.index_select(0, ix)
            else:
                ix, logical, first, last = item
                batch = [steps[i] for i in ix.tolist()]
                obs, actions = [s.obs for s in batch], [s.action for s in batch]
                if resident:
                    ix = ix.to(device, non_blocking=True)
                    selected = chosen_ids.index_select(0, ix)
                else:
                    selected = torch.as_tensor(actions, device=device)
                linked = wu_rollout.targets(obs, device) if labels else None
                if forecast and linked is not None:
                    review = [supervision.get(("review", id(o)), ()) for o in obs]
                if with_heads:
                    inputs = policy._inputs(obs)
            joined = None
            if first:
                optimizer.zero_grad(set_to_none=True)
                if suffix is not None:
                    separate = rolled
                    reason = "unsupported" if request_join else "disabled"
                    if join_rollin and len(inputs) == 22:
                        # The first microbatch already runs under no_sync
                        # when accumulating. Charge the suffix exactly once,
                        # with the same global denominator as a separate pass.
                        joined, separate, reason = wu_rollin.take_joint(
                            rolled, len(ix) // 3
                        )
                    if separate:
                        # Accumulate locally before the synchronized backward.
                        with forward.no_sync() if distributed else nullcontext():
                            total = wu_rollin.accumulate(
                                separate,
                                suffix,
                                policy if distributed else forward or policy,
                                cfg.clip,
                                world / logical,
                                reason=reason,
                            )
                        metrics["rollin_actor_loss"] += total / n
                        if timing:
                            timing.mark("rollin")
            auxiliary = {}
            if with_heads:
                if timing:
                    timing.mark("inputs")
                if accumulate and first and not last:
                    local = forward.accumulation()
                    broadcasts += 1
                detail = timing.detail if timing else None
                options = dict(
                    predictions=bool(aux_weight),
                    public_predictions=bool(aux_weight and policy.public_players),
                    count_predictions=bool(aux_weight and policy.opponent_tiles),
                    wait_predictions=bool(
                        aux_weight and getattr(policy, "wait_profiles", False)
                    ),
                    call_predictions=bool(call_weight),
                    forecast_predictions=forecast,
                    return_gate=bool(gate_balance),
                    **({"value_logits": True} if histogram else {}),
                    **({"action_values": True} if q_weight else {}),
                    **({"vector_q": True} if vector_targets is not None else {}),
                    **({"practice": True} if practice else {}),
                )
                with timing.forward_detail() if detail else nullcontext():
                    if joined is None:
                        logits, v, *pred = (local or forward or policy)(
                            inputs, **options
                        )
                    else:
                        from experiments.mahjong_wu_joint import training_forward

                        result, suffix_logits = training_forward(
                            forward, inputs, joined[1], **options
                        )
                        logits, v, *pred = result
                        del result
                        wu_fast.joint_rollin(len(joined[0]))
                if timing:
                    timing.mark("forward")
                if histogram:
                    value_logits = pred.pop()
                if q_weight:
                    q = pred.pop()
                if gate_balance:
                    scores = pred.pop()
                if forecast:
                    estimates = pred.pop()
                dist = torch.distributions.Categorical(
                    logits=logits, validate_args=False if asynchronous else None
                )
                logp, entropy = (
                    dist.log_prob(selected),
                    dist.entropy(),
                )
                if asynchronous:
                    torch._assert_async(
                        logp.isfinite().all(), "invalid WU action probability"
                    )
                if detail and (aux_weight or call_weight):
                    detail.mark(old)
                if aux_weight:
                    shape_labels = None
                    if getattr(policy, "rival_shape", False) and linked is not None:
                        shape_labels = rival_shape.targets(inputs[0], inputs[21])
                    if (
                        epoch == 0
                        and micro_index % 8 == 0
                        and linked is not None
                        and linked.size(1) >= 1200
                        and getattr(policy, "decision_tokens", False)
                        and policy.public_players
                        and policy.opponent_tiles
                    ):
                        probes.add(
                            pred,
                            linked,
                            estimates if forecast else None,
                            inputs,
                            selected,
                            shape_labels=shape_labels,
                            river_reader=policy.opponents.tiles
                            if policy.opponents.river_risk is not None
                            else None,
                        )
                    auxiliary = opponents.losses(
                        pred[0],
                        [supervision.get(id(o), ignored) for o in obs]
                        if linked is None
                        else None,
                        linked=linked,
                        hidden_dora=[
                            getattr(
                                supervision.get(("forecast", id(o))), "hidden_dora", ()
                            )
                            or (-1,) * 4
                            for o in obs
                        ]
                        if linked is None and getattr(policy, "dora_profiles", False)
                        else None,
                        shape_labels=shape_labels,
                        # WU field 8 is the pre-discard safety of each hand slot
                        # against each rival, aligned with the legal ron labels.
                        ron_safety=inputs[8]
                        if ron_pair_weight or defense_weight != 1
                        else None,
                        declared=inputs[0][:, 5:8] > 0 if defense_weight != 1 else None,
                        defense_weight=defense_weight,
                        ron_pair_weight=ron_pair_weight,
                        public_logits=pred[1] if policy.public_players else None,
                        count_logits=pred[2] if policy.opponent_tiles else None,
                        profiles=pred[3]
                        if getattr(policy, "wait_profiles", False)
                        else None,
                    )
                    if response_trials is not None and linked is not None:
                        auxiliary.update(
                            wu_trial_loss.auxiliary(
                                pred[3],
                                inputs,
                                linked,
                                rank_index.index_select(0, ix),
                                response_trials,
                                trial_weight,
                                roots,
                            )
                        )
                    if forecast:
                        # Fresh outcomes only. Older replay has a different
                        # continuation policy, particularly across curriculum stages.
                        parts = hand_forecast.losses(
                            estimates,
                            selected if linked is not None else actions,
                            [supervision.get(("forecast", id(o))) for o in obs]
                            if linked is None
                            else review,
                            rare_yaku_weight=rare_yaku_weight,
                            linked=linked,
                        )
                        if estimates.rank_logits is not None and (
                            linked is not None
                            or any(("rank", id(o)) in supervision for o in obs)
                        ):
                            ranks = (
                                linked[:, 823].long()
                                if linked is not None
                                else torch.tensor(
                                    [
                                        supervision.get(("rank", id(o)), -100)
                                        for o in obs
                                    ],
                                    device=device,
                                )
                            )
                            if estimates.hand_rank_logits is not None:
                                from vlm_rl.envs.mahjong import wu_link

                                hand_ranks = (
                                    linked[:, wu_link.HAND_RANK].long()
                                    if linked is not None
                                    else torch.tensor(
                                        [
                                            supervision.get(("hand_rank", id(o)), -1)
                                            for o in obs
                                        ],
                                        device=device,
                                    )
                                )
                                trials = None
                                if rank_index is not None:
                                    trials = rank_trials.index_select(
                                        0, rank_index.index_select(0, ix)
                                    )
                                auxiliary["rank_nll"], rank_metrics = (
                                    placement.dual_loss(
                                        estimates,
                                        selected,
                                        ranks,
                                        hand_ranks,
                                        trials,
                                        linked,
                                        supervision,
                                        obs if linked is None else (),
                                    )
                                )
                                for key, nll in rank_metrics.items():
                                    metrics[key] += len(ix) / n * nll.detach()
                            else:
                                chosen = estimates.rank_logits[
                                    torch.arange(len(ix), device=device), selected
                                ]
                                auxiliary["rank_nll"] = (
                                    torch.nn.functional.cross_entropy(chosen, ranks)
                                )
                        auxiliary["forecast"] = _loss_vector(
                            vectors, parts, len(ix) / n
                        ).mean()
                if call_weight:
                    auxiliary.update(
                        open_yaku.losses(
                            pred[-1],
                            [supervision.get(("open", id(o))) for o in obs]
                            if linked is None
                            else None,
                            linked=linked,
                            actions=selected if linked is not None else None,
                        )
                    )
                if detail and (aux_weight or call_weight):
                    detail.mark(old, "prediction_loss")
            else:
                logp, v, entropy = policy.evaluate(obs, actions)
            terms = ppo.clipped_terms(
                logp, v, entropy, old[ix], adv[ix], targets[ix], cfg
            )
            if histogram:
                terms = replace(
                    terms, critic=policy.critic.loss(value_logits, targets[ix])
                )
            if vector_targets is not None:
                # Frozen four-seat returns. V is a policy expectation, so no
                # separate regression on V or backprop through policy logits.
                vector = q.gather(1, selected[:, None, None].expand(-1, 1, 4)).squeeze(
                    1
                )
                error = (vector - vector_targets[ix]).square()
                terms = replace(terms, critic=error.mean())
                metrics["vrpo_own_mse"] += len(ix) / n * error[:, 0].detach().mean()
                metrics["vrpo_other_mse"] += len(ix) / n * error[:, 1:].detach().mean()
                q = q[..., 0]
            if practice:
                # The focused seat has a real one-hand settlement. No labels
                # for the other three returns and no second regression on V.
                taken = q.gather(1, selected[:, None]).squeeze(1)
                error = torch.nn.functional.mse_loss(taken, targets[ix].detach())
                terms = replace(terms, critic=error)
                metrics["vrpo_practice_own_mse"] += len(ix) / n * error.detach()
            loss = terms.combine(1, cfg.value_coef, cfg.entropy_coef)
            if q_weight and vector_targets is None and not practice:
                # Regress only the actual action to the same frozen lambda
                # return as V. This never replaces GAE or the PPO ratio.
                taken = q.gather(1, selected[:, None]).squeeze(1)
                error = torch.nn.functional.mse_loss(taken, targets[ix].detach())
                loss = loss + q_weight * error
                metrics["q_loss"] += len(ix) / n * error.detach()
                # Same-update diagnostic, not a held-out or frozen-policy V.
                with torch.no_grad():
                    avg = (logits.softmax(-1) * q).sum(1)
                    metrics["q_policy_v_mse"] += len(ix) / n * (avg - v).square().mean()
            if n_pairs:
                pairs = (
                    pair_bank.index_select(0, ix)
                    if pair_bank is not None
                    else [supervision.get(("branch", id(o))) for o in obs]
                )
                if q_weight:
                    # A branch observes only a conditional hand-end gap. Its
                    # unknown pre-hand GRP baseline cancels in the difference.
                    gaps = cf.q_gap_sum(q, pairs, scale=1000 * POINT_SCALE) / n_pairs
                    loss = loss + q_weight * gaps * (n / len(ix))
                    metrics["q_gap_loss"] += gaps.detach()
            if branch_weight and n_pairs:
                # Each selected decision gets 1/B over a whole epoch, even
                # when the shuffled batches have different numbers of roots.
                part = cf.preference_sum(logits, pairs) / n_pairs
                loss = loss + branch_weight * part * (n / len(ix))
                metrics["branch_loss"] += part.detach()
            if gate_balance:
                # Estimate usage on each shuffled PPO minibatch. The teacher
                # slot is closed. No reward or rollout distribution is changed.
                penalty = policy.actor_decoder.gate.balance(scores)
                loss = loss + gate_balance * penalty
                metrics["gate_balance"] += len(ix) / n * penalty.detach()
            if auxiliary:
                values = _loss_vector(vectors, auxiliary, len(ix) / n, "aux_")
                actor_rank = getattr(policy, "actor_placement", False)
                if call_weight or actor_rank:
                    weights = wu_fast.constant(
                        values,
                        tuple(
                            call_weight
                            if key.startswith("open_")
                            else aux_weight * placement.ACTOR_LOSS_FACTOR
                            if actor_rank and key == "rank_nll"
                            else aux_weight
                            for key in auxiliary
                        ),
                    )
                    loss = loss + (values * weights).sum()
                else:
                    loss = loss + aux_weight * values.sum()
            # DDP averages gradients. Keep the same global denominator
            # for each roll-in, independent of the number of live rows.
            scaled = loss * (len(ix) * world / logical)
            if joined is not None:
                part = wu_rollin.clipped_sum(suffix_logits, suffix, joined[0], cfg.clip)
                metrics["rollin_actor_loss"] += part.detach() / n
                scaled = scaled + part * (world / logical)
            if timing:
                timing.mark("loss")
            scaled.backward()
            if timing:
                timing.mark("backward")
            if last:
                if local is not None:
                    local.reduce()
                    local = None
                    if timing:
                        timing.mark("reduce")
                for parameter in fixed:
                    parameter.grad = None
                norm = torch.nn.utils.clip_grad_norm_(
                    policy.parameters(), 1.0, error_if_nonfinite=not asynchronous
                )
                if asynchronous:
                    torch._assert_async(norm.isfinite(), "non-finite WU gradient norm")
                step_optimizer()
                processed += logical
                if timing:
                    timing.mark("step")
                if progress:
                    progress(
                        f"PPO {epoch + 1}/{epochs} epoch",
                        current=processed,
                        total=n * epochs,
                        prism_data={
                            "original": n,
                            "roots": n_pairs,
                            "rollin": rollin_rows,
                        },
                        **({"ppo": timings()} if timing else {}),
                    )
            with torch.no_grad():
                diff = logp - old[ix]
                metrics["approx_kl"] += len(ix) / n * (diff.expm1() - diff).mean()
                if last:
                    metrics["grad_norm"] += logical / n * norm
                for key in ("actor", "critic", "entropy"):
                    metrics[key] += len(ix) / n * getattr(terms, key)
            if timing:
                timing.mark()
    # Transfer logged scalars once per update. Calling item() on each loss
    # inside the minibatch loop forces repeated synchronization on CUDA.
    for keys, values in vectors.items():
        for key, term in zip(keys, values.unbind(), strict=True):
            metrics[key] = term if key not in metrics else metrics[key] + term
    scalars = torch.stack(list(metrics.values()))
    if world > 1:
        # Apart from the common clipped gradient norm, all numerators above
        # are local, divided by global counts.
        torch.distributed.all_reduce(scalars)
        scalars[list(metrics).index("grad_norm")] /= world
    values = scalars.tolist()
    result = {"ppo_steps": n, **dict(zip(metrics, values, strict=True))}
    if probes.counts:
        result["predictor_metrics"] = probes.report(world)
    if practice:
        result["vrpo_practice_critic_lr_factor"] = vrpo.PRACTICE_LR_FACTOR
    if timing:
        result["ppo_timing"] = timings()
        result["ppo_replica_groups"] = broadcasts
    if plan and old.is_cuda:
        result["ppo_device_rows"] = n * epochs
        result["ppo_local_forward_rows"] = plan.local_rows
        result["ppo_local_peer_input_mib_saved"] = plan.local_bytes / 2**20
    return result


def parse_args(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--seed", type=int, default=1218)
    ap.add_argument("--updates", type=int, default=8)
    ap.add_argument(
        "--schedule-updates", type=int, help="original curriculum and decay length"
    )
    ap.add_argument(
        "--practice-updates",
        type=int,
        default=0,
        help="extension length with one special start per four updates",
    )
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--minibatch", type=int, default=0, help="0 retains full-batch PPO")
    ap.add_argument("--gae-lambda", type=float, default=1.0)
    ap.add_argument("--value-lambda", type=float)
    ap.add_argument("--value-head", choices=("mse", "hlgauss"), default="mse")
    ap.add_argument("--final-lr", type=float)
    ap.add_argument("--entropy-coef", type=float, default=0.01)
    ap.add_argument("--final-entropy", type=float)
    ap.add_argument("--compact-replay", action="store_true")
    ap.add_argument("--rollout-workers", type=int, default=1)
    ap.add_argument("--batch-features", choices=("cuda", "cpu"))
    ap.add_argument("--check-features", action="store_true")
    ap.add_argument("--jax-tables", choices=("cpu", "gpu"))
    ap.add_argument("--league-size", type=int, default=0)
    ap.add_argument("--suit-swap", action="store_true")
    ap.add_argument("--save-every", type=int, default=1)
    ap.add_argument(
        "--resume", action="store_true", help="continue the last saved training update"
    )
    ap.add_argument("--width", "--input-width", type=int, default=32)
    ap.add_argument("--layers", type=int, default=2)
    ap.add_argument("--public-layers", type=int, default=1)
    ap.add_argument("--separate-public", action="store_true")
    ap.add_argument("--opponent-yaku", action="store_true")
    ap.add_argument("--rank-only", action="store_true")
    ap.add_argument("--rank-forecast", action="store_true")
    ap.add_argument("--endgame-drills", action="store_true")
    ap.add_argument("--critic-layers", type=int)
    ap.add_argument("--tile-safety", action="store_true")
    ap.add_argument(
        "--call-routes", action="store_true", help="yaku progress by follow-up discard"
    )
    ap.add_argument(
        "--opponent-tiles",
        action="store_true",
        help="opponent concealed tile count predictions",
    )
    ap.add_argument(
        "--discard-context",
        action="store_true",
        help="add remaining safe tiles and visible dora after discarding",
    )
    ap.add_argument(
        "--yaku-widths",
        action="store_true",
        help="add draws toward each yaku to discard tokens",
    )
    ap.add_argument(
        "--tile-context",
        action="store_true",
        help="add local unseen counts and per-discard width comparisons to the actor",
    )
    ap.add_argument("--branches-per-match", type=int, default=0)
    ap.add_argument("--branch-repeats", type=int, default=2)
    ap.add_argument("--branch-weight", type=float, default=0.1)
    ap.add_argument(
        "--rank-utility",
        type=int,
        nargs=4,
        help="rank-only training utilities for first through fourth, in raw points",
    )
    ap.add_argument("--decision-drills", action="store_true")
    ap.add_argument("--generated-calls", action="store_true")
    ap.add_argument("--expanded-drills", action="store_true")
    ap.add_argument("--prism-selection", action="store_true")
    ap.add_argument(
        "--paired-wall-from",
        type=int,
        default=0,
        help="First update with independent paired future walls (0 disables)",
    )
    ap.add_argument(
        "--tempo-from",
        type=int,
        default=0,
        help="First update with frozen Q-gap target mixing (0 disables)",
    )
    ap.add_argument(
        "--rare-prism-from",
        type=int,
        default=0,
        help="First update allowing one extra rare comparison per normal match",
    )
    ap.add_argument(
        "--tactics-prism-from",
        type=int,
        default=0,
        help="First update allowing a riichi/dama or ukeire comparison per normal match",
    )
    ap.add_argument(
        "--defense-prism-from",
        type=int,
        default=0,
        help="First update allowing an extra defense comparison per normal match (0 disables)",
    )
    ap.add_argument(
        "--drill-batch",
        type=int,
        default=0,
        help="Independent one-hand starts per practice update. Zero keeps legacy full matches.",
    )
    ap.add_argument(
        "--yaku-extra",
        type=int,
        default=0,
        help="Extra one-hand exercises per yaku batch",
    )
    ap.add_argument("--wait-profiles", action="store_true")
    ap.add_argument("--opponent-shanten", action="store_true")
    ap.add_argument("--turn-forecasts", action="store_true")
    ap.add_argument("--hand-observer-layers", type=int, default=2)
    ap.add_argument("--hand-observer-width", type=int)
    ap.add_argument("--seat-focus", action="store_true")
    ap.add_argument("--final-read", choices=("private", "joint", "split", "unified"))
    ap.add_argument("--local-supervision", action="store_true")
    ap.add_argument("--direct-yaku", action="store_true")
    ap.add_argument("--river-counts", action="store_true")
    ap.add_argument("--river-context", action="store_true")
    ap.add_argument("--whole-waits", action="store_true")
    ap.add_argument("--action-payments", action="store_true")
    ap.add_argument("--score-routes", action="store_true")
    ap.add_argument(
        "--face-memory", action=argparse.BooleanOptionalAction, default=False
    )
    ap.add_argument("--observer-face-self", action="store_true")
    ap.add_argument("--hand-late-context", action="store_true")
    ap.add_argument("--token-roles", action="store_true")
    ap.add_argument("--critic-mode", choices=("ppo", "vrpo"), default="ppo")
    ap.add_argument("--reader-layers", type=int)
    ap.add_argument("--reader-ffn", action=argparse.BooleanOptionalAction)
    ap.add_argument(
        "--legacy-reader", dest="reader_layers", action="store_const", const=None
    )
    ap.add_argument(
        "--oracle-forecast", action=argparse.BooleanOptionalAction, default=False
    )
    ap.add_argument(
        "--oracle-risk", action=argparse.BooleanOptionalAction, default=True
    )
    ap.add_argument("--prism-step-share", type=float, default=0.0)
    ap.add_argument("--prism-rollin", action="store_true")
    ap.add_argument("--no-normal-prism", action="store_true")
    ap.add_argument("--decision-tokens", action="store_true")
    ap.add_argument(
        "--ron-distribution", action=argparse.BooleanOptionalAction, default=False
    )
    ap.add_argument(
        "--draw-gate-layer",
        type=int,
        choices=(1, 2),
        help="WU joint layers completed before reading action-specific draws",
    )
    ap.add_argument(
        "--calculated-hand",
        action="store_true",
        help="use visible outcome facts and a discard logistic calibrator",
    )
    ap.add_argument("--hand-table-mode", choices=TABLE_MODES, default="single")
    ap.add_argument(
        "--hand-table", action=argparse.BooleanOptionalAction, default=False
    )
    ap.add_argument(
        "--compact-waits", action=argparse.BooleanOptionalAction, default=False
    )
    ap.add_argument(
        "--draw-recovery", action=argparse.BooleanOptionalAction, default=False
    )
    ap.add_argument(
        "--hand-melds", action=argparse.BooleanOptionalAction, default=False
    )
    ap.add_argument(
        "--table-details", action=argparse.BooleanOptionalAction, default=False
    )
    ap.add_argument(
        "--table-self",
        type=int,
        choices=(0, 1, 2),
        nargs="?",
        const=1,
        default=0,
        help="One full table mix, optionally followed by a 39-query summary update.",
    )
    ap.add_argument("--no-table-self", dest="table_self", action="store_const", const=0)
    ap.add_argument("--table-reads", type=int, choices=(1, 2), default=1)
    ap.add_argument(
        "--table-fusion",
        choices=("cross", *JOINT_MODES),
        default="cross",
        help="Joint decision encoding replaces separate table self and cross reads.",
    )
    ap.add_argument("--replay-attention", action="store_true")
    ap.add_argument("--review-contrasts", action="store_true")
    ap.add_argument("--review-predictor-errors", action="store_true")
    ap.add_argument("--rare-yaku-weight", type=float, default=1.0)
    ap.add_argument("--situational-drills", action="store_true")
    ap.add_argument("--rank-targets", action="store_true")
    ap.add_argument("--defense-targets", action="store_true")
    ap.add_argument("--extended-plans", action="store_true")
    ap.add_argument("--grouped-responses", action="store_true")
    ap.add_argument("--action-critic", action="store_true")
    ap.add_argument("--mirror-towers", action="store_true")
    ap.add_argument("--rank-changes", action="store_true")
    ap.add_argument("--table-context", action="store_true")
    ap.add_argument(
        "--tile-heads",
        action="store_true",
        help="Predict riichi and Q from the same tile positions as actor decisions",
    )
    ap.add_argument(
        "--pooled-value",
        action="store_true",
        help="Use the last masked tile mean directly for V",
    )
    ap.add_argument(
        "--independent-hand",
        action="store_true",
        help="Predict this hand before the first actor and critic layers",
    )
    ap.add_argument(
        "--normal-only-predictors",
        action="store_true",
        help="Train opponent and own hand predictors only on normal matches, including replay",
    )
    ap.add_argument(
        "--practice-from-matches",
        action="store_true",
        help="Use recent normal hand boundaries for single-seat shape drills",
    )
    ap.add_argument(
        "--no-prediction-bias",
        action="store_true",
        help="Drop the direct prediction corrections from actor, Q and V",
    )
    ap.add_argument("--q-weight", type=float, default=0.0)
    ap.add_argument("--call-head", choices=("hand", "incoming", "followup"))
    reward_source = ap.add_mutually_exclusive_group()
    reward_source.add_argument(
        "--self-grp",
        action="store_true",
        help="start with progress-weighted placement and learn GRP on own normal matches",
    )
    reward_source.add_argument(
        "--grp-checkpoint",
        help="frozen GRP for advancing the expected placement bonus at hand boundaries",
    )
    ap.add_argument(
        "--grp-branches",
        action="store_true",
        help="also score paired branches with GRP",
    )
    ap.add_argument("--architecture", choices=ARCHITECTURES, default="shared")
    ap.add_argument(
        "--opponent-points",
        action="store_true",
        help="predict payment conditional on each legal ron",
    )
    ap.add_argument(
        "--action-tokens",
        action="store_true",
        help="use one actor token per special choice",
    )
    ap.add_argument(
        "--yaku-features",
        action="store_true",
        help="add public yaku distances and hand point scenarios to action tokens",
    )
    ap.add_argument("--strategy-slots", type=int, default=0)
    ap.add_argument("--gate-balance", type=float, default=0.0)
    ap.add_argument(
        "--opponent-history",
        action="store_true",
        help="initialize relative opponent queries from completed public hands",
    )
    ap.add_argument("--lr", type=float, default=0.0007)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--eval-seeds", type=int, default=2)
    ap.add_argument("--eval-start", type=int, default=1000000000)
    ap.add_argument("--long", action="store_true")
    ap.add_argument(
        "--opponent-aux",
        type=float,
        default=0.0,
        metavar="WEIGHT",
        help="enable seat tenpai, conditional wait and legal ron losses",
    )
    ap.add_argument("--curriculum", action="store_true")
    ap.add_argument("--curriculum-version", choices=("v1", "v2", "v3"), default="v1")
    ap.add_argument(
        "--shuffle-opening",
        action="store_true",
        help="randomize the initial draw on synthetic starts only",
    )
    ap.add_argument(
        "--hand-shape",
        action="store_true",
        help="encode structural shanten and visible improving tile counts",
    )
    ap.add_argument(
        "--round-rewards",
        action="store_true",
        help="pay score deltas each round and the remaining settlement at match end",
    )
    ap.add_argument(
        "--call-aux",
        type=float,
        default=0.0,
        metavar="WEIGHT",
        help="enable prediction of tenpai and ordinary yaku after a call or open discard",
    )
    ap.add_argument(
        "--aux-replay",
        type=int,
        default=0,
        metavar="CAPACITY",
        help="store at most this many labeled decisions for auxiliary training",
    )
    ap.add_argument(
        "--replay-steps",
        type=int,
        default=32,
        help="predictor-only steps per PPO update",
    )
    ap.add_argument("--replay-batch", type=int, default=128)
    ap.add_argument(
        "--structured-aux",
        action="store_true",
        help="seat-specific public tile counts, structural call readiness and delayed yaku labels",
    )
    wu.schedule_options(ap)
    ap.add_argument("--replay-half-life", type=int, default=0)
    ap.add_argument("--wu-tables", type=int, default=0)
    ap.add_argument("--wu-drills", type=int, default=1)
    ap.add_argument("--wu-packing", default="")
    ap.add_argument("--wu-arch", type=json.loads)
    evidence_options(ap)
    args = ap.parse_args(argv)
    previous = None
    if args.decision_tokens and args.resume and (args.out / "config.json").exists():
        previous = json.loads((args.out / "config.json").read_text())
    for key, legacy in (LEGACY_EVIDENCE | dict.fromkeys(EVENT_RATES, 0.0)).items():
        prior = (previous or {}).get(key, legacy)
        if getattr(args, key) is None:
            clean = key in EVENT_RATES and args.placement_outcomes
            setattr(args, key, 0.0 if clean else prior)
        if (
            previous is not None
            and getattr(args, key) != prior
            and not (key in UPGRADES and getattr(args, key))
            and not (key in EVENT_RATES and getattr(args, key) == 0)
        ):
            ap.error(f"changing {key} requires a new run")
        if not args.decision_tokens and getattr(args, key) != legacy:
            ap.error(f"{key} requires WU decision tokens")
    try:
        check_event_rates(vars(args))
    except ValueError as exc:
        ap.error(str(exc))
    if args.reader_ffn is None:
        args.reader_ffn = (
            previous.get("reader_ffn", False)
            if previous is not None
            else args.reader_layers is not None
        )
    if args.reader_ffn and args.reader_layers is None:
        ap.error("--reader-ffn requires --reader-layers")
    if args.reader_discard_sources and not args.reader_passage:
        ap.error("--reader-discard-sources requires --reader-passage")
    if args.reader_passage and args.reader_layers is None:
        ap.error("--reader-passage requires --reader-layers")
    if args.early_faces and not args.reader_counts_only:
        ap.error("--early-faces requires --reader-counts-only")
    if args.reader_counts_only and (args.reader_layers is None or args.hand_ron):
        ap.error("--reader-counts-only requires a joint reader without --hand-ron")
    if args.hand_ron and (not args.reader_ffn or (args.reader_layers or 0) < 2):
        ap.error("--hand-ron requires at least two joint FFN layers")
    if args.reader_all_rivers and (
        not args.reader_ffn or (args.reader_layers or 0) < 2
    ):
        ap.error("--reader-all-rivers requires at least two joint FFN layers")
    if args.wu_tables:
        vars(args).update(wu.schedule_config(args, args.critic_mode))
        wu.configure(args)
    elif wu.schedule_flags(vars(args)):
        ap.error("WU schedules require --wu-tables")
    elif args.wu_packing:
        ap.error("--wu-packing requires --wu-tables")
    elif args.wu_drills != 1:
        ap.error("--wu-drills requires --wu-tables")
    if args.decision_tokens or args.wu_arch is not None:
        from experiments.mahjong_wu_args import ORIGINAL_ARCH, architecture

        if not args.decision_tokens or (
            args.wu_arch is not None and args.draw_gate_layer is not None
        ):
            ap.error("--wu-arch requires WU and specifies its own gate layer")
        if args.wu_arch is None:
            args.wu_arch = (
                previous.get("wu_arch", ORIGINAL_ARCH) if previous is not None else {}
            )
            if args.draw_gate_layer is not None:
                args.wu_arch = dict(
                    args.wu_arch,
                    draw_gate_layer=args.draw_gate_layer,
                    critic_draw_gate_layer=args.draw_gate_layer,
                )
        args.wu_arch = architecture(args.wu_arch)
        if args.wu_arch == ORIGINAL_ARCH:
            args.wu_arch = None
        args.draw_gate_layer = 1
    if args.draw_gate_layer is None:
        args.draw_gate_layer = 1
    if args.check_features and not args.batch_features:
        ap.error("--check-features requires --batch-features")
    if args.batch_features and (
        args.rollout_workers != 1
        or not args.draw_recovery
        or (
            args.device != args.batch_features
            and not (
                args.decision_tokens
                and args.device == "cuda"
                and args.batch_features == "cpu"
            )
        )
    ):
        ap.error(
            "--batch-features requires one collector with WT draw recovery on the training device"
        )
    if args.jax_tables and (not args.long or args.rollout_workers != 1):
        ap.error("--jax-tables requires --long and a single batched collector")
    if args.separate_public and args.architecture not in FORECAST_ARCHITECTURES:
        ap.error("--separate-public requires a forecast model")
    if args.call_routes and args.architecture not in FORECAST_ARCHITECTURES:
        ap.error("--call-routes requires a forecast model")
    if args.opponent_tiles and not args.separate_public:
        ap.error("--opponent-tiles requires --separate-public")
    if args.opponent_yaku and not args.separate_public:
        ap.error("--opponent-yaku requires --separate-public")
    if args.public_layers < 1 or (
        args.public_layers != 1 and args.architecture not in PUBLIC_ARCHITECTURES
    ):
        ap.error("public depth requires a public encoder")
    if args.critic_layers is not None and (
        args.critic_layers < 1 or args.architecture == "shared"
    ):
        ap.error("critic depth requires a separate critic")
    if args.tile_safety and not args.opponent_aux:
        ap.error("--tile-safety requires --opponent-aux")
    if args.grp_checkpoint and not args.round_rewards:
        ap.error("--grp-checkpoint requires --round-rewards")
    if args.rank_utility and (
        not args.rank_only
        or any(a <= b for a, b in zip(args.rank_utility, args.rank_utility[1:]))
    ):
        ap.error("--rank-utility requires --rank-only and four decreasing values")
    if args.self_grp and not args.rank_only:
        ap.error("--self-grp requires --rank-only")
    if args.rank_only and (
        not args.round_rewards or (args.branches_per_match and not args.grp_branches)
    ):
        ap.error("--rank-only requires round rewards and rank-aware branches")
    if args.rank_forecast and (
        args.architecture not in FORECAST_ARCHITECTURES
        or not args.opponent_aux
        or not args.minibatch
    ):
        ap.error("--rank-forecast requires a forecast model with minibatch supervision")
    if (
        args.yaku_extra < 0
        or args.yaku_extra
        and not (args.practice_from_matches and args.long and args.drill_batch)
    ):
        ap.error("--yaku-extra needs focused hanchan practice")
    if not 1 <= args.rare_yaku_weight <= 5:
        ap.error("--rare-yaku-weight must be in [1, 5]")
    if args.draw_recovery and not (args.score_routes and args.yaku_widths):
        ap.error("--draw-recovery requires --score-routes and --yaku-widths")
    if args.calculated_hand and (
        not args.compact_waits
        or args.hand_table
        or args.direct_yaku
        or not args.normal_only_predictors
    ):
        ap.error(
            "--calculated-hand requires compact waits and normal-only predictors without learned hand options"
        )
    if args.hand_melds and not args.score_routes:
        ap.error("--hand-melds requires --score-routes")
    if args.table_self and not args.face_memory:
        ap.error("--table-self requires --face-memory")
    if args.table_fusion != "cross" and not args.face_memory:
        ap.error("joint decision encoding requires --face-memory")
    if args.table_details and not args.face_memory:
        ap.error("--table-details requires --face-memory")
    if not 0 <= args.prism_step_share < 1:
        ap.error("--prism-step-share must be in [0,1)")
    if args.critic_mode == "vrpo":
        if not args.decision_tokens or not args.q_weight or not args.defense_prism_from:
            ap.error("VRPO needs WU with Q and defense reviews")
        args.league_size = 0
    if args.draw_gate_layer != 1 and not args.decision_tokens:
        ap.error("--draw-gate-layer 2 requires --decision-tokens")
    if args.table_reads == 2 and (not args.face_memory or args.layers < 4):
        ap.error("two table reads require --face-memory and at least four layers")
    if args.compact_waits and not args.score_routes:
        ap.error("--compact-waits requires --score-routes")
    if args.face_memory and not args.score_routes:
        ap.error("--face-memory requires --score-routes")
    if args.observer_face_self and not (args.opponent_tiles and args.final_read):
        ap.error("--observer-face-self requires --opponent-tiles and --final-read")
    if args.hand_late_context and not args.hand_table:
        ap.error("--hand-late-context requires --hand-table")
    if args.hand_table_mode != "single" and not args.hand_table:
        ap.error("--hand-table-mode requires --hand-table")
    if args.hand_table_mode in JOINT_MODES and args.hand_late_context:
        ap.error("joint encoding requires early hand context")
    if args.hand_table_mode == "split" and (
        not args.hand_late_context or args.hand_observer_layers < 2
    ):
        ap.error(
            "split reads require --hand-late-context and two or more forecast layers"
        )
    if args.hand_table and not args.score_routes:
        ap.error("--hand-table requires --score-routes")
    if args.score_routes and not (args.action_payments and args.defense_targets):
        ap.error("--score-routes requires --action-payments and --defense-targets")
    if args.action_payments and not args.whole_waits:
        ap.error("--action-payments requires --whole-waits")
    if args.local_supervision and not args.final_read:
        ap.error("--local-supervision needs --final-read")
    if (
        args.direct_yaku
        or args.river_counts
        or args.seat_focus
        or args.final_read
        or args.river_context
        or args.whole_waits
    ) and not args.turn_forecasts:
        ap.error("WK observer options require --turn-forecasts")
    if args.hand_observer_layers != 2 or args.hand_observer_width is not None:
        if not args.independent_hand or args.hand_observer_layers < 1:
            ap.error("hand observer needs --independent-hand and a positive depth")
        if args.hand_observer_width is not None and (
            args.hand_observer_width <= 0 or args.hand_observer_width % 4
        ):
            ap.error("--hand-observer-width must be a positive multiple of four")
    if args.rival_shape and not (
        args.turn_forecasts and args.oracle_forecast and not args.oracle_predictor
    ):
        ap.error("--rival-shape requires turn forecasts and the independent WU oracle")
    if args.turn_forecasts and (
        args.opponent_shanten or not args.normal_only_predictors
    ):
        ap.error("--turn-forecasts replaces shanten and requires natural supervision")
    if args.replay_attention and not (args.turn_forecasts and args.replay_steps):
        ap.error("--replay-attention needs turn forecasts and replay")
    if args.review_predictor_errors and not (
        args.review_contrasts
        and args.rare_prism_from
        and args.calculated_hand
        and args.normal_only_predictors
        and args.opponent_yaku
    ):
        ap.error(
            "--review-predictor-errors needs the calibrated hand and natural predictor PRISM settings"
        )
    if args.review_contrasts and not (
        args.defense_prism_from and args.tactics_prism_from
    ):
        ap.error("--review-contrasts needs defense and tactics PRISM")
    if (args.opponent_shanten or args.turn_forecasts) and not (
        args.wait_profiles
        and args.rank_changes
        and args.opponent_yaku
        and args.grouped_responses
    ):
        ap.error(
            "--opponent-shanten requires wait profiles, rank changes, opponent yaku and grouped responses"
        )
    if args.wait_profiles and not (
        args.independent_hand and args.normal_only_predictors
    ):
        ap.error("--wait-profiles requires independent hand and normal-only predictors")
    if args.normal_only_predictors and not args.independent_hand:
        ap.error("--normal-only-predictors requires --independent-hand")
    if args.practice_from_matches and not (args.expanded_drills and args.self_grp):
        ap.error("--practice-from-matches requires expanded drills and self GRP")
    if args.practice_from_matches and not args.normal_only_predictors:
        ap.error("synthetic histories require --normal-only-predictors")
    if args.practice_from_matches and args.practice_updates:
        ap.error("only normal deals are allowed after the WH curriculum")
    if args.independent_hand and not (
        args.pooled_value
        and args.no_prediction_bias
        and args.separate_public
        and args.call_aux
        and args.structured_aux
    ):
        ap.error(
            "--independent-hand requires the WF towers with separate public and call supervision"
        )
    if (args.pooled_value or args.no_prediction_bias) and not args.tile_heads:
        ap.error("--pooled-value and --no-prediction-bias require --tile-heads")
    if args.tile_heads and not args.table_context:
        ap.error("--tile-heads requires --table-context")
    if args.table_context and not args.rank_changes:
        ap.error("--table-context requires --rank-changes")
    if args.mirror_towers and not (
        args.action_critic and args.critic_layers in (None, args.layers - 1)
    ):
        ap.error("--mirror-towers requires an aligned critic with the same seat depth")
    if args.rank_changes and not (
        args.mirror_towers and args.tile_safety and args.defense_targets
    ):
        ap.error(
            "--rank-changes requires --mirror-towers, --tile-safety and --defense-targets"
        )
    if args.action_critic and args.call_head != "incoming":
        ap.error("--action-critic requires --call-head incoming")
    if (
        not np.isfinite(args.q_weight)
        or args.q_weight < 0
        or (args.q_weight and not (args.action_critic and args.minibatch))
    ):
        ap.error("positive --q-weight requires --action-critic and minibatches")
    if args.call_head and not args.grouped_responses:
        ap.error("--call-head requires --grouped-responses")
    if args.grouped_responses and not (args.extended_plans and args.opponent_tiles):
        ap.error("--grouped-responses requires --extended-plans and --opponent-tiles")
    if args.defense_targets and not args.rank_targets:
        ap.error("--defense-targets requires --rank-targets")
    if args.extended_plans and not (args.rank_targets and args.call_routes):
        ap.error("--extended-plans requires --rank-targets and --call-routes")
    if args.situational_drills and not args.decision_drills:
        ap.error("--situational-drills requires --decision-drills")
    if args.generated_calls and not args.decision_drills:
        ap.error("--generated-calls requires --decision-drills")
    if args.expanded_drills and not (
        args.situational_drills
        and args.generated_calls
        and args.drill_batch
        and (
            args.wu_tables
            or (args.schedule_updates or args.updates) == len(WC_SCHEDULE)
        )
    ):
        ap.error("expanded drills require the full WC schedule and one-hand exercises")
    if not (
        0 <= args.paired_wall_from <= args.updates
        and 0 <= args.tempo_from <= args.updates
        and 0 <= args.defense_prism_from <= args.updates
        and 0 <= args.tactics_prism_from <= args.updates
        and 0 <= args.rare_prism_from <= args.updates
    ):
        ap.error("branch experiment start must be zero or within the update schedule")
    if args.paired_wall_from and (not args.prism_selection or args.branch_repeats < 2):
        ap.error("paired wall evaluation needs PRISM and at least two repeats")
    if args.tempo_from and not (args.prism_selection and args.q_weight):
        ap.error("TEMPO needs PRISM and Q supervision")
    if args.rare_prism_from and not (
        0 < args.paired_wall_from <= args.rare_prism_from
        and args.extended_plans
        and args.discard_context
        and args.grp_branches
        and args.rank_only
        and args.hand_shape
        and args.yaku_features
    ):
        ap.error(
            "rare PRISM needs paired walls, extended plans, discards and GRP rank training"
        )
    if args.tactics_prism_from and not (
        0 < args.paired_wall_from <= args.tactics_prism_from
        and args.hand_shape
        and args.yaku_features
        and args.architecture in FORECAST_ARCHITECTURES
    ):
        ap.error("tactics PRISM needs paired walls, hand shape and yaku forecasts")
    if args.defense_prism_from and not (
        0 < args.paired_wall_from <= args.defense_prism_from
        and args.q_weight
        and args.tile_safety
        and args.defense_targets
        and args.architecture in FORECAST_ARCHITECTURES
    ):
        ap.error("defense PRISM needs paired walls, Q, tile risks and forecasts")
    if args.prism_selection and not args.branches_per_match:
        ap.error("--prism-selection requires --branches-per-match")
    if args.drill_batch and (
        not args.curriculum
        or not args.round_rewards
        or args.drill_batch < args.rollout_workers
    ):
        ap.error(
            "--drill-batch needs curriculum, round rewards and at least one hand per worker"
        )
    if args.decision_drills and not (
        args.endgame_drills and args.opponent_tiles and args.branches_per_match
    ):
        ap.error(
            "decision drills require endgame drills, tile predictions, and branches"
        )
    if args.endgame_drills and not (
        args.curriculum and args.curriculum_version == "v3"
    ):
        ap.error("--endgame-drills requires curriculum v3")
    if args.grp_branches and not (
        (args.grp_checkpoint or args.self_grp) and args.branches_per_match
    ):
        ap.error("--grp-branches requires a placement source and --branches-per-match")
    if (
        args.branches_per_match < 0
        or args.branch_repeats < 1
        or not np.isfinite(args.branch_weight)
        or args.branch_weight < 0
        or (args.branches_per_match and not args.minibatch)
    ):
        ap.error(
            "use a nonnegative branch budget and weight, positive repeats and minibatches"
        )
    if (
        args.tile_context or args.yaku_widths or args.discard_context
    ) and args.architecture not in PLAN_ARCHITECTURES:
        ap.error(
            "--tile-context, --yaku-widths and --discard-context require hand plans"
        )
    if args.yaku_features and not args.action_tokens:
        ap.error("--yaku-features requires --action-tokens")
    if (
        args.architecture in ("public_players_calls", *PLAN_ARCHITECTURES)
        and not args.opponent_points
    ):
        ap.error(f"{args.architecture} requires --opponent-points")
    if args.architecture in DIRECT_ARCHITECTURES and (
        args.strategy_slots or args.layers < 3
    ):
        ap.error("direct actors require no strategy slots and at least three layers")
    if args.architecture in PLAN_ARCHITECTURES and not (
        args.hand_shape and args.yaku_features
    ):
        ap.error(f"{args.architecture} requires --hand-shape and --yaku-features")
    if args.architecture in ATTENTION_ARCHITECTURES:
        if not args.opponent_aux or args.layers < 2:
            ap.error(
                f"{args.architecture} requires --opponent-aux and at least two layers"
            )
    elif (
        args.strategy_slots
        or args.opponent_history
        or args.action_tokens
        or args.opponent_points
    ):
        ap.error(
            "strategy slots, action tokens, opponent points and history require "
            + " or ".join(ATTENTION_ARCHITECTURES)
        )
    if (
        not np.isfinite(args.gate_balance)
        or args.gate_balance < 0
        or (args.gate_balance and args.strategy_slots < 2)
    ):
        ap.error("positive --gate-balance requires at least two strategy slots")
    if args.strategy_slots < 0:
        ap.error("strategy slots cannot be negative")
    if args.structured_aux and not (args.opponent_aux and args.call_aux):
        ap.error("structured auxiliaries require both auxiliary objectives")
    if args.replay_half_life and not (
        args.replay_half_life > 0 and args.wu_tables and args.aux_replay > LEGACY_REPLAY
    ):
        ap.error("--replay-half-life requires expanded WU replay")
    if args.aux_replay < 0 or min(args.replay_steps, args.replay_batch) < 1:
        ap.error("nonnegative capacity and positive replay steps and batch required")
    if args.aux_replay and not (args.opponent_aux or args.call_aux):
        ap.error("auxiliary replay requires --opponent-aux or --call-aux")
    if any(
        not np.isfinite(w) or w < 0 or (w and not args.minibatch)
        for w in (args.opponent_aux, args.call_aux)
    ):
        ap.error(
            "nonnegative auxiliary weights require minibatch training when enabled"
        )
    if args.shuffle_opening and not args.curriculum:
        ap.error("--shuffle-opening requires --curriculum")
    if args.curriculum_version != "v1" and not args.curriculum:
        ap.error("curriculum versions v2 and v3 require --curriculum")
    if not 1 <= args.rollout_workers <= args.batch or args.league_size < 0:
        ap.error("invalid rollout workers or league size")
    if args.value_lambda is not None and not 0 <= args.value_lambda <= 1:
        ap.error("invalid critic lambda")
    if not args.minibatch and (
        args.value_head != "mse"
        or args.value_lambda is not None
        or args.entropy_coef != 0.01
        or args.final_entropy is not None
    ):
        ap.error("custom targets and entropy require minibatch training")
    if args.lr <= 0 or any(
        not np.isfinite(x) or x < 0
        for x in (args.lr, args.final_lr, args.entropy_coef, args.final_entropy)
        if x is not None
    ):
        ap.error("invalid optimizer schedule")
    if (
        min(args.batch, args.epochs, args.updates, args.threads, args.save_every) < 1
        or args.minibatch < 0
        or not 0 <= args.gae_lambda <= 1
        or (not args.minibatch and args.gae_lambda != 1.0)
        or args.eval_seeds < 0
    ):
        ap.error("use positive training counts and a nonnegative evaluation count")
    if (
        args.schedule_updates is not None
        and not 1 <= args.schedule_updates < args.updates
    ):
        ap.error("schedule length must be positive and shorter than extended training")
    if args.practice_updates and not (
        args.curriculum
        and args.curriculum_version == "v3"
        and args.schedule_updates
        and 0 < args.practice_updates <= args.updates - args.schedule_updates
    ):
        ap.error("practice requires a v3 extension with enough extra updates")
    seed_slots = (
        wu.from_config(vars(args))[-1].clock if args.wu_packing else args.updates
    )
    train_end = args.seed + seed_slots * max(
        args.batch, args.drill_batch + args.yaku_extra
    )
    eval_end = args.eval_start + args.eval_seeds
    if max(args.seed, args.eval_start) < min(train_end, eval_end):
        ap.error("training and evaluation wall seeds must be disjoint")
    return ap, args


def training_config(args):
    config = vars(args) | {"out": str(args.out)}
    del config["resume"]
    if config.pop("self_grp"):
        config["self_grp"] = (
            mahjong_grp.WU_SELF_GRP if config.get("wu_tables") else mahjong_grp.SELF_GRP
        ).copy()
    for k, default in {
        **LEGACY_EVIDENCE,
        **dict.fromkeys(EVENT_RATES, 0.0),
        "value_head": "mse",
        "schedule_updates": None,
        "practice_updates": 0,
        "value_lambda": None,
        "entropy_coef": 0.01,
        "final_entropy": None,
        "final_lr": None,
        "compact_replay": False,
        "replay_half_life": 0,
        "rollout_workers": 1,
        "jax_tables": None,
        "batch_features": None,
        "check_features": False,
        "league_size": 0,
        "suit_swap": False,
        "tile_safety": False,
        "tile_context": False,
        "yaku_widths": False,
        "discard_context": False,
        "call_routes": False,
        "opponent_tiles": False,
        "public_layers": 1,
        "separate_public": False,
        "opponent_yaku": False,
        "critic_layers": None,
        "grp_checkpoint": None,
        "grp_branches": False,
        "rank_only": False,
        "rank_utility": None,
        "rank_forecast": False,
        "endgame_drills": False,
        "decision_drills": False,
        "generated_calls": False,
        "expanded_drills": False,
        "prism_selection": False,
        "paired_wall_from": 0,
        "tempo_from": 0,
        "defense_prism_from": 0,
        "tactics_prism_from": 0,
        "rare_prism_from": 0,
        "drill_batch": 0,
        "situational_drills": False,
        "rank_targets": False,
        "defense_targets": False,
        "extended_plans": False,
        "grouped_responses": False,
        "call_head": None,
        "action_critic": False,
        "mirror_towers": False,
        "rank_changes": False,
        "table_context": False,
        "tile_heads": False,
        "pooled_value": False,
        "no_prediction_bias": False,
        "independent_hand": False,
        "wait_profiles": False,
        "opponent_shanten": False,
        "turn_forecasts": False,
        "hand_observer_width": None,
        "hand_observer_layers": 2,
        "seat_focus": False,
        "final_read": None,
        "local_supervision": False,
        "direct_yaku": False,
        "river_counts": False,
        "river_context": False,
        "whole_waits": False,
        "action_payments": False,
        "score_routes": False,
        "face_memory": False,
        "token_roles": False,
        "decision_tokens": False,
        "ron_distribution": False,
        "critic_mode": "ppo",
        "reader_layers": None,
        "reader_ffn": False,
        "oracle_forecast": False,
        "oracle_risk": True,
        "prism_step_share": 0.0,
        "prism_rollin": False,
        "no_normal_prism": False,
        "draw_gate_layer": 1,
        "wu_arch": None,
        "wu_tables": 0,
        "wu_lr": None,
        "wu_lr_horizon": None,
        "wu_predictor_lr_factor": None,
        "wu_ron_pair_weight": None,
        "wu_defense_weight": None,
        "wu_matches": None,
        "wu_eval_through": None,
        "wu_arena_align_from": None,
        "wu_curriculum": None,
        "wu_riichi_drill": None,
        "wu_drills": 1,
        "wu_packing": "",
        "calculated_hand": False,
        "hand_table": False,
        "hand_table_mode": "single",
        "hand_late_context": False,
        "observer_face_self": False,
        "compact_waits": False,
        "hand_melds": False,
        "draw_recovery": False,
        "table_details": False,
        "table_reads": 1,
        "table_fusion": "cross",
        "table_self": False,
        "replay_attention": False,
        "review_contrasts": False,
        "review_predictor_errors": False,
        "rare_yaku_weight": 1.0,
        "yaku_extra": 0,
        "normal_only_predictors": False,
        "practice_from_matches": False,
        "q_weight": 0.0,
    }.items():
        if config[k] == default:
            del config[k]
    # Keep legacy checkpoint configs byte-for-byte equivalent at baseline.
    if args.wu_predictor_lr_factor == 1:
        config.pop("wu_predictor_lr_factor")
    if args.wu_defense_weight == 1:
        config.pop("wu_defense_weight")
    if args.wu_ron_pair_weight == 0:
        config.pop("wu_ron_pair_weight")
    if args.wu_lr == "updates":
        config.pop("wu_lr")
    if args.wu_matches == wu.MATCHES:
        config.pop("wu_matches")
    if args.wu_curriculum == "phased":
        config.pop("wu_curriculum")
    if args.wu_riichi_drill == "wide":
        config.pop("wu_riichi_drill")
    if not args.branches_per_match:
        for k in ("branches_per_match", "branch_weight", "branch_repeats"):
            del config[k]
    if args.curriculum_version == "v1":
        del config["curriculum_version"]
    if not args.gate_balance:
        del config["gate_balance"]
    if not args.opponent_points:
        del config["opponent_points"]
    if not args.action_tokens:
        del config["action_tokens"], config["yaku_features"]
    # Older runs have 88 board features. Resume them with exactly that layout.
    if not args.resume or json.loads((args.out / "config.json").read_text()).get(
        "match_format"
    ):
        config["match_format"] = True
    if args.architecture == "shared":
        del config["architecture"], config["strategy_slots"], config["opponent_history"]
    if not args.structured_aux:
        del config["structured_aux"]
    if not args.aux_replay:
        for key in ("aux_replay", "replay_steps", "replay_batch"):
            del config[key]
    return config


def upgrade_opponent_style(policy, saved):
    """Leave each Adam slot attached to its old parameter, including later towers."""
    prefixes = ()
    if policy.opponent_style and not saved["config"].get("opponent_style"):
        prefixes += (
            "opponents.responses.",
            "opponents.tiles.matchup.",
            "actor_style.",
            "actor_matchup.",
            "actor_fixed_draw.",
        )
    if policy.action_outcomes and not saved["config"].get("action_outcomes"):
        prefixes += (
            "opponents.responses.future.",
            "actor_outcomes.",
            "actor_outcome_seats.",
            "actions.draw_encoder.switch.",
        )
    if policy.matchup_forecast and not saved["config"].get("matchup_forecast"):
        prefixes += ("opponents.responses.forecast.",)
    if policy.pair_input_mlp and not saved["config"].get("pair_input_mlp"):
        prefixes += ("opponents.tiles.pair_input.",)
    if policy.rival_settlement:
        mahjong_wu_adam.upgrade(policy, saved)
    if policy.rival_shape and not saved["config"].get("rival_shape"):
        mahjong_wu_adam.upgrade_rival_shape(policy, saved)
    if policy.oracle_draws and not saved["config"].get("oracle_draws"):
        prefixes += (
            "critic_features.actions.draw_encoder.switch.",
            "critic_calculation.draw.",
            "central.forecast.draw.",
        )
    if policy.meld_visibility and not saved["config"].get("meld_visibility"):
        prefixes += ("actor_meld_visibility.",)
    if policy.outside_profiles and not saved["config"].get("outside_profiles"):
        prefixes += ("opponents.meld_yaku.outside.", "actor_outside.")
    if policy.detailed_routes and not saved["config"].get("detailed_routes"):
        prefixes += tuple(
            f"{tower}actions.{layer}.details."
            for tower in ("", "critic_features.")
            for layer in ("outcomes", "draw_encoder")
        )
    if policy.dora_profiles and not saved["config"].get("dora_profiles"):
        prefixes += ("opponents.dora.", "actor_dora.")
    if policy.concealed_profiles and not saved["config"].get("concealed_profiles"):
        prefixes += ("opponents.meld_yaku.concealed.", "actor_concealed.")
    if policy.all_seat_ranks and not saved["config"].get("all_seat_ranks"):
        mahjong_wu_adam.upgrade_ranks(policy, saved)
    if not prefixes:
        if policy.public_interaction:
            mahjong_wu_adam.upgrade_draw_prices(policy, saved)
        return
    names = [name for name, _ in policy.named_parameters()]
    new = {name for name in names if name.startswith(prefixes)}
    params = saved["policy"]
    if set(policy.state_dict()) - set(params) != new:
        raise ValueError(
            "unexpected missing WU parameters during opponent style upgrade"
        )
    (group,) = saved["optimizer"]["param_groups"]
    old = group["params"]
    if len(names) != len(old) + len(new):
        raise ValueError("incompatible optimizer for opponent style upgrade")
    ids = iter(old)
    fresh = iter(range(max(old) + 1, max(old) + 1 + len(new)))
    group["params"] = [next(fresh if name in new else ids) for name in names]
    initial = policy.state_dict()
    params.update({name: initial[name] for name in new})
    if policy.public_interaction:
        mahjong_wu_adam.upgrade_draw_prices(policy, saved)


def compatible_resume(previous, config, *, completed=None):
    """Allow known upgrades and extensions that preserve the completed schedule."""
    old = {"call_aux": 0.0, "opponent_aux": 0.0, "shuffle_opening": False, **previous}
    if (
        old.get("decision_tokens")
        and old.get("rank_only")
        and old.get("self_grp")
        and old.get("rank_utility") == S_UTILITY
        and config.get("rank_utility") == wu.WU_UTILITY
    ):
        old["rank_utility"] = config["rank_utility"]
    if old.get("decision_tokens") and old.get("wu_tables"):
        if (
            old.get("self_grp") in (mahjong_grp.SELF_GRP, mahjong_grp.WU_GAPS_GRP)
            and config.get("self_grp") == mahjong_grp.WU_SELF_GRP
        ):
            old["self_grp"] = config["self_grp"]
        if config.get("wu_riichi_drill") == "mixed":
            old.setdefault("wu_riichi_drill", "mixed")
        for key in EVENT_RATES:
            if key not in config:
                old.pop(key, None)
        for key in UPGRADES:
            if config.get(key):
                old[key] = True
    if wu.collection_changed(old, config):
        if old.get("wu_arena_align_from") and old["wu_arena_align_from"] != config.get(
            "wu_arena_align_from"
        ):
            return False
        if bool(wu.elastic_workers(old.get("wu_packing", ""))) != bool(
            wu.elastic_workers(config.get("wu_packing", ""))
        ):
            return False
        if completed is None or not old.get("wu_tables") or not config.get("wu_tables"):
            return False
        earlier, later = wu.from_config(old), wu.from_config(config)
        if (
            completed > min(len(earlier), len(later))
            or earlier[:completed] != later[:completed]
        ):
            return False
        # Only derived counts and activation indices may move.
        for cfg, jobs in ((old, earlier), (config, later)):
            if any(cfg.get(k, 0) != v for k, v in wu.plan_fields(jobs).items()):
                return False
        old.update(wu.plan_fields(later))
        if config.get("wu_arena_align_from"):
            old["wu_arena_align_from"] = config["wu_arena_align_from"]
        old.pop("wu_packing", None)
        if config.get("wu_packing"):
            old["wu_packing"] = config["wu_packing"]
    if (
        old.get("wu_tables")
        and old.get("compact_replay")
        and LEGACY_REPLAY <= old.get("aux_replay", 0) < config.get("aux_replay", 0)
    ):
        if old["aux_replay"] == LEGACY_REPLAY and config.get("replay_half_life"):
            old["replay_half_life"] = config["replay_half_life"]
        old["aux_replay"] = config["aux_replay"]
    if (
        old.get("wu_tables")
        and old.get("device") == "cuda"
        and config.get("batch_features") in ("cpu", "cuda")
    ):
        # Both paths calculate the same exact features, checked before training.
        old["batch_features"] = config["batch_features"]
    if completed == 0 and old.get("wu_tables") and config.get("wu_lr") == "matches":
        old.setdefault("wu_lr", "matches")
    if (
        completed is not None
        and config.get("situational_drills")
        and not old.get("situational_drills")
        and old.get("decision_drills")
    ):
        # Admit a recipe upgrade only while all completed starts match.
        span = old.get("schedule_updates", old["updates"])
        for i in range(1, min(completed, span) + 1):
            stage_args = (i, span, old["curriculum_version"])
            if training_stage(*stage_args, decision_drills=True) != training_stage(
                *stage_args, decision_drills=True, situational_drills=True
            ):
                return False
        old["situational_drills"] = True
    for flag in (
        "paired_wall_from",
        "tempo_from",
        "defense_prism_from",
        "tactics_prism_from",
        "rare_prism_from",
    ):
        if (
            completed is not None
            and flag not in old
            and config.get(flag, 0) > completed
        ):
            old[flag] = config[flag]
    if old["updates"] < config["updates"]:
        if "schedule_updates" not in old:
            old["schedule_updates"] = old["updates"]
            if "practice_updates" in config:
                old["practice_updates"] = config["practice_updates"]
        old["updates"] = config["updates"]
    return old == config


def schedule(start, end, i, updates):
    if end is None or updates == 1:
        return start
    return start + (end - start) * ((min(i, updates) - 1) / (updates - 1))


def tempo_gain(update, start):
    """Trial Q-only schedule. No learned variance correction in this version."""
    if not start or update < start:
        return None
    return 0.9 * (1 + (update - start) / 64) ** (-2 / 3)


def scheduled_start(args, i):
    """Derive the call index from the schedule, never a worker-local counter."""
    if getattr(args, "wu_tables", 0):
        job = wu.job_for(args, i)
        return job.task, job.offset if job.task == "call_drill" else None
    if not args.curriculum:
        return "normal", None
    stage = partial(
        training_stage,
        schedule_updates=args.schedule_updates or args.updates,
        version=args.curriculum_version,
        practice_updates=args.practice_updates,
        endgame=args.endgame_drills,
        decision_drills=args.decision_drills,
        situational_drills=args.situational_drills,
        expanded_drills=args.expanded_drills,
        practice_from_matches=args.practice_from_matches,
    )
    start = stage(i)
    if start == "call_drill" and args.generated_calls:
        return start, (args.drill_batch or args.batch) * sum(
            stage(j) == start for j in range(1, i)
        )
    return start, None


def history_checkpoint(args, i):
    if not args.league_size:
        return None
    history = list(range(args.save_every, i, args.save_every))
    if not history:
        return None
    # Reservoir across the full history, keeping the most recent opponent.
    rng = Random(args.seed + i)
    pool = [
        history[-1],
        *rng.sample(history[:-1], min(len(history) - 1, args.league_size - 1)),
    ]
    return args.out / f"step-{rng.choice(pool):04}.pt"


def collection_seed(args, job, index):
    """Use the same reserved wall range in prefetch and live collection."""
    clock = job.clock if job and job.clock else index
    start = args.seed + (clock - 1) * max(
        args.batch, args.drill_batch + args.yaku_extra
    )
    return start + (job.seed_offset if job else 0)


def next_practice(args, index, games):
    """Describe a deterministic CPU-only deal. No policy or device data required."""
    job = wu.job_for(args, index)
    if job.task == "normal" or not args.practice_from_matches:
        return None
    first = collection_seed(args, job, index)
    context = (
        practice_contexts(games, first, job.size) if job.task in SHAPE_DRILLS else None
    )
    return (
        list(range(first, first + job.size + job.extra)),
        {
            "game_type": 169 if args.long else 161,
            "start": job.task,
            "shape_pass": wu.shape_pass(args, job),
            "round_rewards": args.round_rewards,
            "shuffle_opening": args.shuffle_opening,
            "suit_swap": args.suit_swap,
            "drill_block": first if args.decision_drills else None,
            "call_offset": scheduled_start(args, index)[1],
            "riichi_offset": wu.riichi_offset(args, job),
            "coverage": (first + job.size, job.offset // 2, args.seed)
            if job.extra
            else None,
            "single_round": True,
            "focus_only": True,
            "contexts": context,
        },
        history_checkpoint(args, index) is not None,
    )


def main(argv=None, *, runtime=None):
    ap, args = parse_args() if argv is None else parse_args(argv)
    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    config = training_config(args)
    if getattr(runtime, "probe_shards", 0):
        args.probe_shards = runtime.probe_shards
        # Include late-stage PRISM data and audit fields in the first log write.
        args.tempo_from = args.paired_wall_from = args.tactics_prism_from = (
            args.rare_prism_from
        ) = args.defense_prism_from = 1
    grp_checkpoint = None
    if args.grp_checkpoint:
        path = Path(args.grp_checkpoint)
        if not path.is_file():
            ap.error(f"missing GRP checkpoint: {path}")
        config["grp_sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
        grp_checkpoint = (str(path), config["grp_sha256"])
        mahjong_grp.frozen(*grp_checkpoint)
    if not args.resume:
        args.out.mkdir(parents=True, exist_ok=runtime is not None)
    replay = (
        AuxiliaryReplay(args.aux_replay, args.seed, compact=args.compact_replay)
        if args.aux_replay
        else None
    )
    policy = MahjongPolicy(
        args.width,
        args.layers,
        hand_shape=args.hand_shape,
        opponent_aux=bool(args.opponent_aux),
        call_aux=bool(args.call_aux),
        structured_aux=args.structured_aux,
        architecture=args.architecture,
        strategy_slots=args.strategy_slots,
        opponent_history=args.opponent_history,
        opponent_points=args.opponent_points,
        action_tokens=args.action_tokens,
        yaku_features=args.yaku_features,
        value_head=args.value_head,
        tile_safety=args.tile_safety,
        tile_context=args.tile_context,
        yaku_widths=args.yaku_widths,
        discard_context=args.discard_context,
        call_routes=args.call_routes,
        opponent_tiles=args.opponent_tiles,
        public_layers=args.public_layers,
        separate_public=args.separate_public,
        opponent_yaku=args.opponent_yaku,
        rank_forecast=args.rank_forecast,
        rank_utility=args.rank_utility,
        rank_targets=args.rank_targets,
        defense_targets=args.defense_targets,
        extended_plans=args.extended_plans,
        grouped_responses=args.grouped_responses,
        call_head=args.call_head,
        action_critic=args.action_critic,
        mirror_towers=args.mirror_towers,
        rank_changes=args.rank_changes,
        table_context=args.table_context,
        tile_heads=args.tile_heads,
        pooled_value=args.pooled_value,
        no_prediction_bias=args.no_prediction_bias,
        independent_hand=args.independent_hand,
        wait_profiles=args.wait_profiles,
        opponent_shanten=args.opponent_shanten,
        turn_forecasts=args.turn_forecasts,
        hand_observer_width=args.hand_observer_width,
        hand_observer_layers=args.hand_observer_layers,
        seat_focus=args.seat_focus,
        final_read=args.final_read,
        local_supervision=args.local_supervision,
        direct_yaku=args.direct_yaku,
        river_counts=args.river_counts,
        river_context=args.river_context,
        whole_waits=args.whole_waits,
        action_payments=args.action_payments,
        score_routes=args.score_routes,
        face_memory=args.face_memory,
        token_roles=args.token_roles,
        decision_tokens=args.decision_tokens,
        ron_distribution=args.ron_distribution,
        critic_mode=args.critic_mode,
        reader_layers=args.reader_layers,
        reader_ffn=args.reader_ffn,
        reader_passage=args.reader_passage,
        reader_discard_sources=args.reader_discard_sources,
        reader_all_rivers=args.reader_all_rivers,
        hand_ron=args.hand_ron,
        reader_counts_only=args.reader_counts_only,
        canonical_suits=args.canonical_suits,
        public_interaction=args.public_interaction,
        actor_placement=args.actor_placement,
        all_seat_ranks=args.all_seat_ranks,
        joint_ranks=args.joint_ranks,
        public_latent=args.public_latent,
        public_hybrid=args.public_hybrid,
        opponent_style=args.opponent_style,
        action_outcomes=args.action_outcomes,
        oracle_draws=args.oracle_draws,
        matchup_forecast=args.matchup_forecast,
        rival_settlement=args.rival_settlement,
        rival_shape=args.rival_shape,
        pair_hands=args.pair_hands,
        pair_input_mlp=args.pair_input_mlp,
        pair_melds=args.pair_melds,
        placement_outcomes=args.placement_outcomes,
        early_faces=args.early_faces,
        meld_visibility=args.meld_visibility,
        actor_seat_latent=args.actor_seat_latent,
        actor_later_calls=args.actor_later_calls,
        oracle_predictor=args.oracle_predictor,
        river_risk=args.river_risk,
        meld_yaku=args.meld_yaku,
        flush_profiles=args.flush_profiles,
        outside_profiles=args.outside_profiles,
        concealed_profiles=args.concealed_profiles,
        dora_profiles=args.dora_profiles,
        detailed_routes=args.detailed_routes,
        oracle_forecast=args.oracle_forecast,
        oracle_risk=args.oracle_risk,
        draw_gate_layer=args.draw_gate_layer,
        wu_arch=args.wu_arch,
        calculated_hand=args.calculated_hand,
        hand_table=args.hand_table,
        hand_table_mode=args.hand_table_mode,
        hand_late_context=args.hand_late_context,
        observer_face_self=args.observer_face_self,
        compact_waits=args.compact_waits,
        hand_melds=args.hand_melds,
        draw_recovery=args.draw_recovery,
        table_details=args.table_details,
        table_reads=args.table_reads,
        table_fusion=args.table_fusion,
        table_self=args.table_self,
        critic_layers=args.critic_layers,
        match_format=config.get("match_format", False),
    ).to(args.device)
    reference = deepcopy(policy).eval().requires_grad_(False)
    adam = (
        mahjong_wu_adam.SettlementAdam
        if policy.rival_settlement or policy.rival_shape
        else torch.optim.Adam
    )
    opt = adam(policy.parameters(), lr=args.lr)
    begin, elapsed = 0, 0.0
    budget = cf.rollout_budget(args.prism_step_share)
    grp_state = None
    watch = YakuWatch() if args.review_predictor_errors else None
    if args.resume:
        if runtime is not None:
            saved = runtime.recover(args.out)
        else:
            latest = max(
                args.out.glob("step-*.pt"), key=lambda p: int(p.stem[5:]), default=None
            )
            if latest is None:
                ap.error("resume requires an existing checkpoint in --out")
            saved = torch.load(latest, map_location="cpu", weights_only=True)
        budget = saved.get("prism_budget", budget)
        if not compatible_resume(saved["config"], config, completed=saved["iteration"]):
            ap.error("resume requires the same configuration")
        upgrade_opponent_style(policy, saved)
        if saved["config"].get("rank_utility") != config.get("rank_utility"):
            # RankForecast persists its payoff table alongside learned tensors.
            # Keep the new table for Actor moments on this training resume only.
            for name, module in policy.named_modules():
                if isinstance(module, placement.RankForecast):
                    saved["policy"][f"{name}.utility"].copy_(module.utility)
            print(
                f"순위 보상 변경  {saved['config']['rank_utility']} → {config['rank_utility']}"
                f"  {saved['iteration'] + 1}회부터 적용",
                flush=True,
            )
        policy.load_state_dict(saved["policy"])
        opt.load_state_dict(saved["optimizer"])
        torch.set_rng_state(saved["shuffle_rng"])
        if "cuda_rng" in saved:
            for index, rng in enumerate(saved["cuda_rng"][: torch.cuda.device_count()]):
                torch.cuda.set_rng_state(rng, index)
        if replay is not None:
            replay = AuxiliaryReplay.restore(saved["aux_replay"], args.out).grow(
                args.aux_replay
            )
        if args.self_grp:
            grp_state = saved["self_grp"]
        if watch:
            watch = YakuWatch(saved["yaku_history"])
        begin = saved["iteration"] + 1
        del saved
        metrics = args.out / "metrics.jsonl"
        from experiments.mahjong_recovery import truncate_metrics

        elapsed = truncate_metrics(metrics, begin)
    if args.wu_tables and args.aux_replay > LEGACY_REPLAY:
        replay.admissions = LEGACY_REPLAY
    if (
        not args.resume
        or args.wu_tables
        or args.schedule_updates is not None
        or args.situational_drills
    ):
        from experiments.run_storage import write_json

        write_json(args.out / "config.json", config)
    if runtime is not None and not runtime.configure(policy, config, begin):
        return
    online = (
        mahjong_grp.SelfGRP(
            args.out,
            config["self_grp"],
            grp_state,
            utility=policy.rank_utility,
            device=next(policy.parameters()).device if args.wu_tables else "cpu",
        )
        if args.self_grp
        else None
    )
    learner_session = None
    if (
        runtime is not None
        and args.wu_tables
        and (stamp := os.getenv("WU_LEARNER_SESSION"))
    ):
        learner_session = json.loads(stamp)
        learner_session["grp_continual"] = bool(online and online.continual)
        if online and online.continual:
            learner_session["grp_inputs"] = online.config["inputs"]
        learner_session["rank_utility"] = list(policy.rank_utility)
        learner_session["all_seat_ranks"] = policy.all_seat_ranks
        learner_session["joint_ranks"] = policy.joint_ranks
        learner_session["outside_profiles"] = policy.outside_profiles
        learner_session["dora_profiles"] = policy.dora_profiles
        learner_session["detailed_routes"] = policy.detailed_routes
        learner_session["concealed_profiles"] = policy.concealed_profiles
    schedule_updates = args.schedule_updates or args.updates
    tempo_start = args.tempo_from
    if args.wu_packing and not getattr(args, "probe_shards", 0):
        schedule_updates = wu.from_config(vars(args))[-1].clock
        tempo_start = wu.job_for(args, args.tempo_from).clock
    # Extending the LR horizon must not delay PRISM risk reviews for millions of games.
    risk_after = schedule_updates // 2
    if args.wu_lr == "ftt":
        risk_after = (
            wu.plan(
                args.wu_tables,
                args.wu_drills,
                curriculum=args.wu_curriculum,
                riichi_drill=args.wu_riichi_drill,
            )[-1].clock
            // 2
        )
    start = perf_counter()
    game_type = 169 if args.long else 161

    def log(i, kind, stats):
        d = dict(
            iteration=i,
            kind=kind,
            seconds=round(elapsed + perf_counter() - start, 2),
            **stats,
        )
        log_metrics(args.out / "metrics.jsonl", d)

    native_context = nullcontext()
    if args.jax_tables and runtime is None:
        from experiments.mahjong_jax_wt import native_tables

        native_context = native_tables(args.jax_tables)
    with (
        feature_backend(args.batch_features, args.check_features),
        native_context as native,
        (
            ParallelTables(policy, args.rollout_workers)
            if args.rollout_workers > 1
            else nullcontext()
        ) as pool,
    ):
        collect = (
            runtime.collect if runtime is not None else pool.collect if pool else play
        )
        previous = None
        rival = None
        publish = getattr(runtime, "progress", None)
        for i in range(begin, args.updates + 1):
            update_start = perf_counter()
            update_unix = time()
            pending_metrics = None
            progress = partial(publish, update=i) if publish else None
            if i:
                if progress:
                    progress("정책·커리큘럼 준비")
                grp_start = perf_counter()
                job = wu.job_for(args, i) if args.wu_tables else None
                clock = job.clock if job and job.clock else i
                if online:
                    validation = online.refresh(clock)
                    grp_checkpoint = online.source()
                grp_refresh = perf_counter() - grp_start
                start_mode, call_offset = scheduled_start(args, i)
                diagnosis = {}
                focus = (
                    watch.priorities(diagnosis)
                    if watch and start_mode == "normal"
                    else None
                )
                single_round = bool(args.drill_batch and start_mode != "normal")
                size = (
                    job.size
                    if job
                    else args.drill_batch
                    if single_round
                    else args.batch
                )
                first = collection_seed(args, job, i)
                coverage = None
                if job and job.extra:
                    coverage = (first + size, job.offset // 2, args.seed)
                    size += job.extra
                elif args.yaku_extra and start_mode == "yaku":
                    previous_yaku = sum(
                        scheduled_start(args, j)[0] == "yaku" for j in range(1, i)
                    )
                    coverage = (
                        first + size,
                        args.yaku_extra * previous_yaku,
                        args.seed,
                    )
                    size += args.yaku_extra
                supervision = (
                    {}
                    if args.opponent_aux or args.call_aux or args.branches_per_match
                    else None
                )
                started = perf_counter()
                path = history_checkpoint(args, i)
                if path != previous:
                    from experiments.mahjong_mixed import load

                    with torch.random.fork_rng(devices=[]):
                        rival = load(path).to(args.device)
                    previous = path
                if args.wu_lr == "ftt":
                    rates = wu.ftt_update(args, i)
                    lr, entropy = rates.actor, rates.entropy
                    critic_lr, clip = rates.critic, rates.clip
                else:
                    lr = (
                        wu.learning_rate(args, i)
                        if args.wu_lr == "matches"
                        else schedule(args.lr, args.final_lr, clock, schedule_updates)
                    )
                    entropy = schedule(
                        args.entropy_coef, args.final_entropy, clock, schedule_updates
                    )
                    critic_lr, clip = lr, ppo.PPO.clip
                for group in opt.param_groups:
                    group["lr"] = lr
                if progress:
                    progress("수집 작업 배포")
                if args.event_mask or args.event_noise or args.event_shuffle:
                    from vlm_rl.envs.mahjong.event_forecast import configure

                    configure(
                        policy,
                        (args.event_mask, args.event_noise, args.event_shuffle, first)
                        if start_mode == "normal"
                        else None,
                    )
                collect_start = perf_counter()
                skip_branches = start_mode == "normal" and args.no_normal_prism
                paths, stats = collect(
                    policy,
                    range(first, first + size),
                    **(
                        {"native": native}
                        if native is not None and start_mode == "normal"
                        else {}
                    ),
                    game_type=game_type,
                    **(
                        {"window": wu.WINDOW, "prism_batch": wu.PRISM_BATCH}
                        if job
                        else {}
                    ),
                    start=start_mode,
                    trace_lambdas=(
                        args.gae_lambda,
                        args.value_lambda
                        if args.value_lambda is not None
                        else args.gae_lambda,
                    ),
                    round_rewards=args.round_rewards,
                    shuffle_opening=args.shuffle_opening,
                    supervision=supervision,
                    rival=rival,
                    compact=args.compact_replay,
                    suit_swap=args.suit_swap,
                    branches_per_match=min(1, args.branches_per_match)
                    if single_round
                    else (0 if skip_branches else args.branches_per_match),
                    prism_budget=budget,
                    prism_rollin=args.prism_rollin,
                    branch_repeats=args.branch_repeats,
                    grp_checkpoint=grp_checkpoint,
                    grp_branches=args.grp_branches and not skip_branches,
                    rank_only=args.rank_only,
                    record_grp=True,
                    drill_block=first if args.decision_drills else None,
                    call_offset=call_offset,
                    riichi_offset=wu.riichi_offset(args, job),
                    coverage=coverage,
                    shape_pass=wu.shape_pass(args, job),
                    single_round=single_round,
                    focus_only=single_round and args.practice_from_matches,
                    contexts=practice_contexts(
                        online.state["games"],
                        first,
                        job.size if job else args.drill_batch,
                    )
                    if args.practice_from_matches and start_mode in SHAPE_DRILLS
                    else None,
                    prism_selection=args.prism_selection,
                    review_contrasts=args.review_contrasts,
                    yaku_focus=focus,
                    paired_walls=0 < args.paired_wall_from <= i,
                    rare_prism=not skip_branches
                    and 0 < args.rare_prism_from <= i
                    and start_mode == "normal",
                    tactics_prism=not skip_branches
                    and 0 < args.tactics_prism_from <= i
                    and start_mode == "normal",
                    defense_prism=not skip_branches
                    and 0 < args.defense_prism_from <= i
                    and start_mode == "normal",
                    risk_branches=args.decision_drills
                    and clock > risk_after
                    and start_mode == "normal",
                )
                collected_at = perf_counter()
                if start_mode == "normal" and not skip_branches and budget is not None:
                    stats["prism_rollouts_budget"] = budget
                    budget = cf.rollout_budget(args.prism_step_share, stats, budget)
                if start_mode == "normal":
                    steps = stats.get("branch_steps", 0)
                    stats["prism_step_share"] = steps / max(
                        1, stats["env_steps"] + steps
                    )
                if job:
                    stats.update(
                        start_unix=update_unix,
                        grp_refresh_seconds=grp_refresh,
                        policy_setup_seconds=collect_start - update_start - grp_refresh,
                        collect_seconds=collected_at - collect_start,
                    )
                if progress:
                    progress("수집 완료 · PRISM 평가 및 GAE 준비")
                if focus is not None:
                    samples = stats.pop("yaku_samples")
                    if job and len(samples) > 2048:
                        samples = Random(first).sample(samples, 2048)
                    watch.history.append(samples)
                    stats.update(diagnosis)
                stats.update(
                    lr=lr,
                    entropy_coef=entropy,
                    league_opponent=path.name if path else None,
                )
                if job:
                    practice = single_round and args.critic_mode == "vrpo"
                    stats["critic_lr"] = critic_lr * (
                        vrpo.PRACTICE_LR_FACTOR if practice else 1
                    )
                    stats["ppo_clip"] = clip
                collected = perf_counter()
                stats["start"] = start_mode
                if (
                    getattr(policy, "placement_outcomes", False)
                    and start_mode == "normal"
                ):
                    stats["prism_response_weight"] = (
                        0.0 if policy.public_interaction else response_weight()
                    )
                    stats["event_rates"] = {k: getattr(args, k) for k in EVENT_RATES}
                if args.drill_batch:
                    stats["reward_source"] = "round_delta" if single_round else "match"
                if online:
                    online.observe(stats, paths=paths)
                    stats["placement_source"] = (
                        None
                        if single_round
                        else (online.state["active"] or mahjong_grp.PROGRESS)
                    )
                    stats["normal_matches_seen"] = online.state["seen"]
                    if validation:
                        stats["grp_validation"] = validation
                if job and online and runtime is not None and i < args.updates:
                    prefetch_start = perf_counter()
                    runtime.prefetch(args, i + 1, online.state["games"])
                    stats["prefetch_submit_seconds"] = perf_counter() - prefetch_start
                gain = tempo_gain(clock, tempo_start)
                if gain is not None:
                    stats["tempo_gain"] = gain
                before_review = perf_counter()
                review_batch = (
                    getattr(runtime, "review_batch", wu.MICRO_BATCH) if job else None
                )
                audit_batches = [] if job else None
                review = (
                    cf.review_before(
                        policy,
                        paths,
                        supervision,
                        tempo_gain=gain,
                        practice=single_round,
                        batch_size=review_batch,
                        audit_batches=audit_batches,
                        metrics=stats,
                        scale=1000 * POINT_SCALE,
                    )
                    if args.prism_selection
                    else None
                )
                if job and review is not None:
                    stats["prism_review_batch"] = review_batch
                    stats["prism_review_rows"] = len(review[0])
                    wu_rollout.release_review_scores(review[0])
                before_update = perf_counter()
                # Synthetic hidden hands are useful for decisions, not supervision.
                # Keep both predictions in the forward pass. Omit the loss graphs
                # so Adam sees no gradients (including zeros) for the predictors.
                supervise = not args.normal_only_predictors or start_mode == "normal"
                freeze_predictor = job is not None and args.wu_predictor_lr_factor == 0
                train_predictors = supervise and not freeze_predictor
                predictor_lr = None
                if job and supervise:
                    stats["predictor_lr"] = lr * args.wu_predictor_lr_factor
                    if args.wu_predictor_lr_factor != 1:
                        predictor_lr = stats["predictor_lr"]
                if args.normal_only_predictors or freeze_predictor:
                    stats["predictor_update"] = int(train_predictors)
                staged = (
                    job is not None
                    and train_predictors
                    and replay is not None
                    and os.environ.get("WU_ASYNC_REPLAY", "1") != "0"
                )
                with stage_replay(
                    replay if staged else None, paths, supervision
                ) as timing:
                    epochs, minibatch = wu.optimizer_batch(
                        getattr(runtime, "normal_ppo", "original")
                        if job
                        else "original",
                        start_mode,
                        args.epochs,
                        args.minibatch,
                        getattr(runtime, "practice_minibatch", None) if job else None,
                    )
                    if job:
                        stats.update(ppo_epochs=epochs, ppo_minibatch=minibatch)
                    forward = getattr(runtime, "forward", None)
                    distributed = job and wu.use_ddp(
                        len(getattr(forward, "device_ids", ())),
                        start_mode,
                        args.critic_mode,
                    )
                    losses = (
                        minibatch_update(
                            policy,
                            opt,
                            paths,
                            epochs,
                            minibatch,
                            args.gae_lambda,
                            supervision=supervision,
                            aux_weight=args.opponent_aux if supervise else 0.0,
                            call_weight=args.call_aux if supervise else 0.0,
                            gate_balance=args.gate_balance,
                            value_lambda=args.value_lambda,
                            entropy_coef=entropy,
                            critic_lr=critic_lr,
                            predictor_lr=predictor_lr,
                            freeze_predictor=freeze_predictor,
                            defense_weight=args.wu_defense_weight
                            if job and train_predictors
                            else 1.0,
                            ron_pair_weight=args.wu_ron_pair_weight
                            if job and train_predictors
                            else 0.0,
                            clip=clip,
                            q_weight=args.q_weight,
                            rare_yaku_weight=args.rare_yaku_weight,
                            microbatch=getattr(
                                runtime, "ppo_microbatch", wu.MICRO_BATCH
                            )
                            if job
                            else 0,
                            progress=progress,
                            ddp_config=config if distributed else None,
                            forward=forward,
                            branch_weight=args.branch_weight
                            if args.branches_per_match
                            else 0.0,
                        )
                        if args.minibatch
                        else update(policy, opt, paths, epochs)
                    )
                    optimized = perf_counter()
                if timing is not None:
                    stats.update(timing)
                if progress:
                    progress(
                        "예측기 리플레이 및 PRISM 사후 평가"
                        if replay is not None and train_predictors
                        else "PRISM 사후 평가"
                        if review is not None
                        else "학습 통계 정리"
                    )
                if replay is not None and not train_predictors:
                    losses.update(replay_size=len(replay.rows), replay_draws=0)
                elif replay is not None:
                    if not staged:
                        replay.collect(paths, supervision)
                    stats["replay_inserted"] = replay.inserted
                    losses.update(
                        replay.update(
                            policy,
                            opt,
                            steps=args.replay_steps,
                            attention=args.replay_attention,
                            half_life=args.replay_half_life,
                            batch=args.replay_batch,
                            aux_weight=args.opponent_aux,
                            call_weight=args.call_aux,
                        )
                    )
                after_replay = perf_counter()
                if review is not None:
                    stats.update(
                        cf.review_after(
                            policy,
                            review,
                            batch_size=review_batch,
                            audit_batches=audit_batches,
                        )
                    )
                    del review
                if job and "branch_reviews" in stats:
                    # Include the sampled evidence transfer in PRISM review time.
                    from experiments.mahjong_wu_diagnostics import review_sample

                    stats["branch_reviews"] = review_sample(
                        stats["branch_reviews"], first, audit_batches
                    )
                finished = perf_counter()
                stats.update(
                    rollout_seconds=collected - started,
                    ppo_seconds=optimized - collected,
                    replay_seconds=finished - optimized,
                    grp_prepare_seconds=before_review - collected,
                    prism_before_seconds=before_update - before_review,
                    ppo_update_seconds=optimized - before_update,
                    predictor_replay_seconds=after_replay - optimized,
                    prism_after_seconds=finished - after_replay,
                    env_steps_per_second=stats["env_steps"] / (finished - started),
                )
                if torch.device(args.device).type == "cuda":
                    stats["cuda_peak_mib"] = (
                        torch.cuda.max_memory_allocated(args.device) / 2**20
                    )
                if job:
                    stats["wu_phase"] = job.phase + 1
                    stats["wu_schedule_step"] = clock
                    stats.pop("grp", None)
                    stats.pop("results", None)
                del audit_batches
                if job and runtime is not None:
                    pending_metrics = stats | losses
                    if learner_session:
                        pending_metrics["learner_session"] = learner_session
                else:
                    log(i, "self_play", stats | losses)
                del paths, supervision
            league = i % args.save_every == 0 or i == args.updates
            if not league and runtime is None:
                continue
            state = {
                "config": config,
                "iteration": i,
                "policy": policy.state_dict(),
                "optimizer": opt.state_dict(),
                "shuffle_rng": torch.get_rng_state(),
                **({"self_grp": online.state} if online else {}),
                **({"yaku_history": list(watch.history)} if watch else {}),
                **({"prism_budget": budget} if budget is not None else {}),
                **(
                    {"aux_replay": replay.state_dict(args.out if runtime else None)}
                    if replay is not None
                    else {}
                ),
            }
            if runtime is not None:
                if progress:
                    progress("체크포인트 저장")
                if pending_metrics is not None:
                    # Append metrics after the model file is durable and before
                    # its manifest, preserving recovery's atomic visibility.
                    def record(
                        timing, row=pending_metrics, index=i, since=update_start
                    ):
                        log(
                            index,
                            "self_play",
                            dict(
                                row,
                                **timing,
                                end_unix=time(),
                                update_seconds=perf_counter() - since,
                            ),
                        )

                    stopped = runtime.commit(
                        args.out, state, league, before_publish=record
                    )
                else:
                    stopped = runtime.commit(args.out, state, league)
                if stopped:
                    return
            else:
                checkpoint = args.out / f"step-{i:04}.pt"
                temp = checkpoint.with_suffix(".tmp")
                torch.save(state, temp)
                temp.replace(checkpoint)
            del state
            if not league:
                continue
            if args.eval_seeds and i in (0, args.updates):
                _, stats = play(
                    policy,
                    range(args.eval_start, args.eval_start + args.eval_seeds),
                    reference=reference,
                    game_type=game_type,
                )
                log(i, "benchmark", stats)


if __name__ == "__main__":
    main()
