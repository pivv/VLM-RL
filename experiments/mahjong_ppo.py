"""Four-seat on-policy self-play, with an independent frozen-opponent benchmark."""

import argparse
import json
from collections import Counter, defaultdict
from contextlib import nullcontext
from copy import deepcopy
from dataclasses import replace
from functools import partial
from pathlib import Path
from random import Random
from time import perf_counter

import numpy as np
import torch

from experiments.mahjong_aux_replay import AuxiliaryReplay, narrow
from experiments.mahjong_curriculum import (
    deal_near_ready,
    defense_table,
    stage,
    transform_wall,
)
from experiments.mahjong_parallel import ParallelTables, infer
from experiments.mahjong_yaku_starts import YakuStart
from play.mahjong.table import Table
from vlm_rl import ppo
from vlm_rl.envs.mahjong import discard_calls, hand_forecast, open_yaku, opponents
from vlm_rl.envs.mahjong.policy import (
    ARCHITECTURES,
    ATTENTION_ARCHITECTURES,
    DIRECT_ARCHITECTURES,
    PLAN_ARCHITECTURES,
    MahjongPolicy,
)
from vlm_rl.rollout import PolicyStep, Rollout

POINT_SCALE = 50.0


def credit_round(steps, score_delta, final_points):
    """Pay table score changes early, preserving the exact final objective.

    Delta is in raw points, final_points in thousands including placement.
    The last payment also settles any outstanding riichi sticks. If there
    is no action yet, the unpaid amount stays in the final residual.
    """
    if not steps:
        return
    payment = (
        score_delta / (1000 * POINT_SCALE)
        if final_points is None
        else final_points / POINT_SCALE - sum(s.reward for s in steps)
    )
    steps[-1] = replace(steps[-1], reward=steps[-1].reward + payment)


@torch.no_grad()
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
):
    """Train all four seats or rotate one candidate through all four positions.

    Each table is independent. The table adapter handles the same simultaneous
    ron and deal transitions as the web game. Models receive only seat views.
    """
    training = reference is None
    if start not in ("defense", "tenpai", "one_away", "mixed", "yaku", "normal") or (
        not training and (start != "normal" or rival is not None or suit_swap)
    ):
        raise ValueError("benchmarks require normal starts")

    def transform(dealer):
        if start == "normal":
            return None
        return partial(
            deal_near_ready,
            one_away=start == "one_away",
            mixed=start == "mixed",
            shuffle_from=dealer if shuffle_opening else None,
        )

    # One or two historic seats, rotated across seeds. A rival is held
    # fixed throughout a match. Only live decisions can enter PPO.
    def live(seed, seat):
        return rival is None or (seat - seed) % 4 >= 1 + (seed // 4) % 2

    def mirror(seed):
        return suit_swap and Random(seed ^ 0x5A17).random() < 0.5

    tables = {}
    scenarios = {}
    paths = defaultdict(list)
    later = defaultdict(open_yaku.LaterYaku)
    track_calls = (
        training
        and supervision is not None
        and policy.opponents is not None
        and policy.opponents.calls is not None
    )
    pending_calls = {}
    track_forecast = training and supervision is not None and policy.has_forecast
    rounds = defaultdict(hand_forecast.RoundLabels)
    forecast_rows = {}
    counts = Counter()
    results = []
    for seed in seeds:
        for focus in [None] if training else range(4):
            if start == "defense":
                tables[seed, focus], name = defense_table(seed, game_type, mirror(seed))
                counts["scenario.defense_" + name] += 1
                continue
            if start == "yaku":
                scenarios[seed, focus] = YakuStart()
            tables[seed, focus] = Table(
                (),
                seed,
                game_type,
                wall_transform=transform_wall(
                    scenarios.get((seed, focus)) or transform(0), mirror(seed)
                ),
            )
    rngs = {key: Random(key[0] * 4 + (key[1] or 0)) for key in tables}
    while tables:
        groups = defaultdict(list)
        for key, t in tables.items():
            model = policy if training or t.turn == key[1] else reference
            if not live(key[0], t.turn):
                model = rival
            groups[model].append(key)
        for model, keys in groups.items():
            obs = [model.encode(tables[key].observation) for key in keys]
            if compact:
                obs = [narrow(o) for o in obs]
            batch = predict(
                model,
                obs,
                [rngs[k].random() for k in keys],
                track_forecast and model is policy,
            )
            for key, o, (a, logp, v, forecast) in zip(keys, obs, batch, strict=True):
                if forecast is not None:
                    forecast_rows[id(o)] = forecast
                seed, focus = key
                t = tables[key]
                seat = t.turn
                c = t.choices[a]
                if key in scenarios:
                    scenarios[key].log_choice(counts, t.observation, c)
                if track_forecast:
                    rounds[key].record(o, a, t, learn=model is policy)
                if track_calls:
                    pending_calls[key] = discard_calls.observe(
                        pending_calls.get(key), seat, c.kind
                    )
                counts["env_steps"] += 1
                if model is policy:
                    counts["actions." + c.kind] += 1
                    for kind in {choice.kind for choice in t.choices}:
                        counts["offers." + kind] += 1
                if training and model is policy and len(t.choices) > 1:
                    paths[seed, seat].append(PolicyStep(o, a, 0.0, logp, v))
                    if (
                        supervision is not None
                        and policy.opponents is not None
                        and t.choices[0].kind == "discard"
                    ):
                        # Separate, rollout-local labels. No hidden information in o.
                        supervision[id(o)] = opponents.discard_targets(
                            t.board,
                            t.observation,
                            points=policy.opponents.points is not None,
                            public_players=policy.public_players,
                            calls=track_calls,
                        )
                        if track_calls:
                            pending_calls[key] = discard_calls.begin(
                                supervision[id(o)],
                                seat,
                                t.observation.hand.index(c.tiles[0]),
                            )
                    if supervision is not None and policy.open_hand is not None:
                        labels = open_yaku.targets(t.board, t.observation, o)
                        if labels is not None:
                            if policy.structured_aux:
                                labels = np.pad(
                                    labels, ((0, 0), (0, 1)), constant_values=-1
                                )
                                later[key, seat].observe(c, a, labels)
                            supervision[("open", id(o))] = labels
                            if t.choices[0].kind == "pass":
                                known = labels[:, 1]
                                group = (
                                    "with_yaku"
                                    if (known == 1).any()
                                    else ("no_yaku" if (known == 0).any() else "other")
                                )
                                counts["call_offers." + group] += 1
                                counts["calls." + group] += int(a != 0)
                elif (
                    (key, seat) in later
                    and later[key, seat].pending
                    and c.kind == "discard"
                ):
                    # Forced discards can resolve a past call but are not PPO examples.
                    labels = open_yaku.targets(t.board, t.observation, o)
                    later[key, seat].observe(c, a, labels)
                t.play(a)
                if t.phase == "play":
                    continue
                counts["rounds"] += 1
                pending_calls.pop(key, None)
                result = t.result
                if key in scenarios:
                    scenarios[key].log_result(counts, result)
                if result["draw"]:
                    counts["draws." + result["draw"]] += 1
                if key in rounds:
                    rounds.pop(key).settle(
                        result["wins"], t.board.remain_tile_num, supervision
                    )
                if later:
                    for s in range(4):
                        pending = later.pop((key, s), None)
                        if pending and any(w["seat"] == s for w in result["wins"]):
                            pending.success()
                tracked = (
                    [s for s in range(4) if live(seed, s)] if training else [focus]
                )
                counts["seat_rounds"] += len(tracked)
                if result["draw"] in ("exhaustive", "nm"):
                    counts["draw_seats"] += len(tracked)
                    counts["tenpai"] += sum(s in tracked for s in result["tenpai"])
                counts["wins"] += sum(w["seat"] in tracked for w in result["wins"])
                counts["dealt_in"] += any(
                    w.get("from") in tracked for w in result["wins"]
                )
                if training and round_rewards:
                    for s in tracked:
                        credit_round(
                            paths[seed, s],
                            result["delta"][s],
                            None if result["points"] is None else result["points"][s],
                        )
                if t.phase == "round":
                    if start == "defense":
                        t._state.game.wall_transform = transform_wall(
                            None, mirror(seed)
                        )
                    elif shuffle_opening and key not in scenarios:
                        t._state.game.wall_transform = transform_wall(
                            transform(t.board.oya), mirror(seed)
                        )
                    t.deal()
                    continue
                points = result["points"]
                scores = t.scores()
                counts["ties"] += len(set(scores)) == 1
                counts["matches"] += 1
                # Settlement awards placement bonuses and initial-seat tiebreaks.
                order = sorted(range(4), key=lambda i: (-scores[i], i))
                for s in tracked:
                    if training:
                        steps = paths[seed, s]
                        if steps and not round_rewards:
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
                del tables[key]
    stats = dict(counts)
    if track_forecast:
        stats.update(hand_forecast.metrics(forecast_rows, supervision))
    stats.update(
        win_rate=counts["wins"] / counts["seat_rounds"],
        deal_in_rate=counts["dealt_in"] / counts["seat_rounds"],
        tenpai_rate=counts["tenpai"] / counts["draw_seats"]
        if counts["draw_seats"]
        else None,
        tie_rate=counts["ties"] / counts["matches"],
    )
    if results:
        for field in ("points", "rank", "score"):
            stats["mean_" + field] = sum(r[field] for r in results) / len(results)
        stats["first_rate"] = sum(r["rank"] == 1 for r in results) / len(results)
        stats["last_rate"] = sum(r["rank"] == 4 for r in results) / len(results)
        stats["results"] = results
    return [
        Rollout(tuple(path), 0.0, True, False) for path in paths.values() if path
    ], stats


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
):
    """Compute GAE per seat before shuffling. Normalize actor advantages only."""
    cfg = ppo.PPO(gamma=1.0, gae_lambda=gae_lambda, entropy_coef=entropy_coef)
    steps = [s for path in paths for s in path.steps]
    n = len(steps)
    if not n:
        raise ValueError("no decisions")
    device = next(policy.parameters()).device
    old = torch.tensor([s.log_prob for s in steps], device=device)
    if call_weight and (supervision is None or policy.open_hand is None):
        raise ValueError("missing open hand heads or targets")
    if aux_weight:
        if supervision is None or policy.opponents is None:
            raise ValueError("missing opponent heads or targets")
        ignored = np.full(policy.opponents.target_shape, -1, dtype=np.int8)
    adv = old.new_tensor([a for path in paths for a in ppo.gae(path, cfg)])
    returns = adv
    if value_lambda is not None and value_lambda != gae_lambda:
        vcfg = replace(cfg, gae_lambda=value_lambda)
        returns = old.new_tensor([a for path in paths for a in ppo.gae(path, vcfg)])
    rollout_values = old.new_tensor([s.value for s in steps])
    targets = returns + rollout_values
    histogram = getattr(policy, "value_head", "mse") == "hlgauss"
    adv = (adv - adv.mean()) / adv.std(unbiased=False).clamp_min(1e-8)
    metrics = Counter()
    forecast = bool(aux_weight and policy.has_forecast)
    for _ in range(epochs):
        metrics.clear()
        # Split into nearly equal batches so the tail isn't over-weighted.
        for ix in torch.randperm(n).tensor_split((n + size - 1) // size):
            batch = [steps[i] for i in ix.tolist()]
            obs, actions = [s.obs for s in batch], [s.action for s in batch]
            auxiliary = {}
            if aux_weight or call_weight or gate_balance or histogram:
                logits, v, *pred = policy(
                    policy._inputs(obs),
                    predictions=bool(aux_weight),
                    public_predictions=bool(aux_weight and policy.public_players),
                    call_predictions=bool(call_weight),
                    forecast_predictions=forecast,
                    return_gate=bool(gate_balance),
                    **({"value_logits": True} if histogram else {}),
                )
                if histogram:
                    value_logits = pred.pop()
                if gate_balance:
                    scores = pred.pop()
                if forecast:
                    estimates = pred.pop()
                dist = torch.distributions.Categorical(logits=logits)
                logp, entropy = (
                    dist.log_prob(torch.tensor(actions, device=device)),
                    dist.entropy(),
                )
                if aux_weight:
                    auxiliary = opponents.losses(
                        pred[0],
                        [supervision.get(id(o), ignored) for o in obs],
                        public_logits=pred[1] if policy.public_players else None,
                    )
                    if forecast:
                        # Fresh outcomes only. Older replay has a different
                        # continuation policy, particularly across curriculum stages.
                        parts = hand_forecast.losses(
                            estimates,
                            actions,
                            [supervision.get(("forecast", id(o))) for o in obs],
                        )
                        for key, term in parts.items():
                            metrics[key] += len(batch) / n * term.detach()
                        auxiliary["forecast"] = sum(parts.values()) / len(parts)
                if call_weight:
                    auxiliary.update(
                        open_yaku.losses(
                            pred[-1], [supervision.get(("open", id(o))) for o in obs]
                        )
                    )
            else:
                logp, v, entropy = policy.evaluate(obs, actions)
            terms = ppo.clipped_terms(
                logp, v, entropy, old[ix], adv[ix], targets[ix], cfg
            )
            if histogram:
                terms = replace(
                    terms, critic=policy.critic.loss(value_logits, targets[ix])
                )
            optimizer.zero_grad(set_to_none=True)
            loss = terms.combine(1, cfg.value_coef, cfg.entropy_coef)
            if gate_balance:
                # Estimate usage on each shuffled PPO minibatch. The teacher
                # slot is closed. No reward or rollout distribution is changed.
                penalty = policy.actor_decoder.gate.balance(scores)
                loss = loss + gate_balance * penalty
                metrics["gate_balance"] += len(batch) / n * penalty.detach()
            if auxiliary:
                for key, term in auxiliary.items():
                    loss = (
                        loss
                        + (call_weight if key.startswith("open_") else aux_weight)
                        * term
                    )
                    metrics["aux_" + key] += len(batch) / n * term.detach()
            loss.backward()
            norm = torch.nn.utils.clip_grad_norm_(
                policy.parameters(), 1.0, error_if_nonfinite=True
            )
            optimizer.step()
            with torch.no_grad():
                diff = logp - old[ix]
                metrics["approx_kl"] += len(batch) / n * (diff.expm1() - diff).mean()
                metrics["grad_norm"] += len(batch) / n * norm
                for key in ("actor", "critic", "entropy"):
                    metrics[key] += len(batch) / n * getattr(terms, key)
    var = targets.var(unbiased=False)
    metrics["value_explained_variance"] = 1 - returns.var(
        unbiased=False
    ) / var.clamp_min(1e-8)
    if histogram:
        metrics["value_clip_fraction"] = (
            (targets.abs() > policy.critic.centers[-1]).float().mean()
        )
    # Transfer logged scalars once per update. Calling item() on each loss
    # inside the minibatch loop forces repeated synchronization on CUDA.
    values = torch.stack(list(metrics.values())).tolist()
    return {"ppo_steps": n, **dict(zip(metrics, values, strict=True))}


def parse_args(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--seed", type=int, default=1218)
    ap.add_argument("--updates", type=int, default=8)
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
    ap.add_argument("--league-size", type=int, default=0)
    ap.add_argument("--suit-swap", action="store_true")
    ap.add_argument("--save-every", type=int, default=1)
    ap.add_argument(
        "--resume", action="store_true", help="continue the last saved training update"
    )
    ap.add_argument("--width", type=int, default=32)
    ap.add_argument("--layers", type=int, default=2)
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
    args = ap.parse_args(argv)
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
    train_end = args.seed + args.updates * args.batch
    eval_end = args.eval_start + args.eval_seeds
    if max(args.seed, args.eval_start) < min(train_end, eval_end):
        ap.error("training and evaluation wall seeds must be disjoint")
    return ap, args


def training_config(args):
    config = vars(args) | {"out": str(args.out)}
    del config["resume"]
    for k, default in {
        "value_head": "mse",
        "value_lambda": None,
        "entropy_coef": 0.01,
        "final_entropy": None,
        "final_lr": None,
        "compact_replay": False,
        "rollout_workers": 1,
        "league_size": 0,
        "suit_swap": False,
    }.items():
        if config[k] == default:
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


def schedule(start, end, i, updates):
    if end is None or updates == 1:
        return start
    return start + (end - start) * ((i - 1) / (updates - 1))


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


def main():
    ap, args = parse_args()
    if not args.resume:
        args.out.mkdir(parents=True)
    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    config = training_config(args)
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
        match_format=config.get("match_format", False),
    ).to(args.device)
    reference = deepcopy(policy).eval().requires_grad_(False)
    opt = torch.optim.Adam(policy.parameters(), lr=args.lr)
    begin, elapsed = 0, 0.0
    if args.resume:
        latest = max(
            args.out.glob("step-*.pt"), key=lambda p: int(p.stem[5:]), default=None
        )
        if latest is None:
            ap.error("resume requires an existing checkpoint in --out")
        saved = torch.load(latest, map_location="cpu", weights_only=True)
        if {
            "call_aux": 0.0,
            "opponent_aux": 0.0,
            "shuffle_opening": False,
            **saved["config"],
        } != config:
            ap.error("resume requires the same configuration")
        policy.load_state_dict(saved["policy"])
        opt.load_state_dict(saved["optimizer"])
        torch.set_rng_state(saved["shuffle_rng"])
        if replay is not None:
            replay = AuxiliaryReplay.restore(saved["aux_replay"])
        begin = saved["iteration"] + 1
        del saved
        metrics = args.out / "metrics.jsonl"
        if metrics.exists():
            # Only the last line can be incomplete after an interruption.
            complete = metrics.read_text().split("\n")[:-1]
            keep = [
                row for row in map(json.loads, complete) if row["iteration"] < begin
            ]
            elapsed = keep[-1]["seconds"] if keep else 0.0
            temp = metrics.with_suffix(".tmp")
            temp.write_text("".join(json.dumps(row) + "\n" for row in keep))
            temp.replace(metrics)
    else:
        (args.out / "config.json").write_text(json.dumps(config, indent=2))
    start = perf_counter()
    game_type = 169 if args.long else 161

    def log(i, kind, stats):
        d = dict(
            iteration=i,
            kind=kind,
            seconds=round(elapsed + perf_counter() - start, 2),
            **stats,
        )
        with (args.out / "metrics.jsonl").open("a") as f:
            print(json.dumps(d, allow_nan=False), file=f)
        print(
            json.dumps({k: v for k, v in d.items() if "." not in k and k != "results"}),
            flush=True,
        )

    with (
        ParallelTables(policy, args.rollout_workers)
        if args.rollout_workers > 1
        else nullcontext()
    ) as pool:
        collect = pool.collect if pool else play
        previous = None
        rival = None
        for i in range(begin, args.updates + 1):
            if i:
                first = args.seed + (i - 1) * args.batch
                start_mode = (
                    stage(i, args.updates, version=args.curriculum_version)
                    if args.curriculum
                    else "normal"
                )
                supervision = {} if args.opponent_aux or args.call_aux else None
                started = perf_counter()
                path = history_checkpoint(args, i)
                if path != previous:
                    from experiments.mahjong_mixed import load

                    with torch.random.fork_rng(devices=[]):
                        rival = load(path).to(args.device)
                    previous = path
                lr = schedule(args.lr, args.final_lr, i, args.updates)
                entropy = schedule(
                    args.entropy_coef, args.final_entropy, i, args.updates
                )
                for group in opt.param_groups:
                    group["lr"] = lr
                paths, stats = collect(
                    policy,
                    range(first, first + args.batch),
                    game_type=game_type,
                    start=start_mode,
                    round_rewards=args.round_rewards,
                    shuffle_opening=args.shuffle_opening,
                    supervision=supervision,
                    rival=rival,
                    compact=args.compact_replay,
                    suit_swap=args.suit_swap,
                )
                stats.update(
                    lr=lr,
                    entropy_coef=entropy,
                    league_opponent=path.name if path else None,
                )
                collected = perf_counter()
                stats["start"] = start_mode
                losses = (
                    minibatch_update(
                        policy,
                        opt,
                        paths,
                        args.epochs,
                        args.minibatch,
                        args.gae_lambda,
                        supervision=supervision,
                        aux_weight=args.opponent_aux,
                        call_weight=args.call_aux,
                        gate_balance=args.gate_balance,
                        value_lambda=args.value_lambda,
                        entropy_coef=entropy,
                    )
                    if args.minibatch
                    else update(policy, opt, paths, args.epochs)
                )
                optimized = perf_counter()
                if replay is not None:
                    replay.collect(paths, supervision)
                    losses.update(
                        replay.update(
                            policy,
                            opt,
                            steps=args.replay_steps,
                            batch=args.replay_batch,
                            aux_weight=args.opponent_aux,
                            call_weight=args.call_aux,
                        )
                    )
                finished = perf_counter()
                stats.update(
                    rollout_seconds=collected - started,
                    ppo_seconds=optimized - collected,
                    replay_seconds=finished - optimized,
                    env_steps_per_second=stats["env_steps"] / (finished - started),
                )
                if torch.device(args.device).type == "cuda":
                    stats["cuda_peak_mib"] = (
                        torch.cuda.max_memory_allocated(args.device) / 2**20
                    )
                log(i, "self_play", stats | losses)
                del paths, supervision
            if i % args.save_every and i != args.updates:
                continue
            checkpoint = args.out / f"step-{i:04}.pt"
            temp = checkpoint.with_suffix(".tmp")
            torch.save(
                {
                    "config": config,
                    "iteration": i,
                    "policy": policy.state_dict(),
                    "optimizer": opt.state_dict(),
                    "shuffle_rng": torch.get_rng_state(),
                    **(
                        {"aux_replay": replay.state_dict()}
                        if replay is not None
                        else {}
                    ),
                },
                temp,
            )
            temp.replace(checkpoint)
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
