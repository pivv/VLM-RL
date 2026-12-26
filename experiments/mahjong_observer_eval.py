"""Held-out wall groups, from real games only. Count both decisions and distinct wins."""

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

from experiments.mahjong_deal_in_probe import slots
from experiments.mahjong_observer_fit import model, samples
from experiments.mahjong_opponent_probe import auc
from vlm_rl.envs.mahjong import action_payments, discard_calls
from vlm_rl.envs.mahjong import hand_forecast as hf
from vlm_rl.envs.mahjong import opponents as op
from vlm_rl.envs.mahjong import score_forecast as sf
from vlm_rl.envs.mahjong import wait_profiles as wp
from vlm_rl.envs.mahjong import yaku_distance as yd
from vlm_rl.envs.mahjong.action_tokens import hit_within
from vlm_rl.envs.mahjong.constants import PAD_HAND
from vlm_rl.envs.mahjong.policy import KINDS
from vlm_rl.envs.mahjong.response_decoder import GROUP


class Metrics:
    def __init__(self):
        self.rows = defaultdict(list)
        self.groups = defaultdict(set)
        self.errors = defaultdict(list)
        self.values = defaultdict(list)
        self.quoted_gains = defaultdict(list)

    def add(self, name, y, p, keep, groups=None):
        full = y
        y, p = y[keep], p[keep]
        self.rows[name].append(np.stack((y.numpy(), p.numpy())))
        if groups is not None:
            self.groups[name].update(map(tuple, groups[keep & (full == 1)].tolist()))

    def mean(self, name, values, keep):
        self.errors[name].append(values[keep].float().numpy())

    def accuracy(self, name, correct, keep):
        self.mean(name, correct, keep)

    def error(self, name, y, p, keep):
        self.errors[name].append((y[keep] - p[keep]).abs().numpy())
        self.values[name].append(y[keep].float().numpy())

    def report(self):
        result = {}
        if self.quoted_gains:
            # Give each distinct winning hand one vote within a wall seed.
            walls = defaultdict(list)
            for key, diffs in self.quoted_gains.items():
                walls[key[0]].append(float(np.mean(diffs)))
            by_seed = {str(k): round(float(np.mean(v)), 2) for k, v in walls.items()}
            result["own.quote_error_reduction"] = {
                "wins": len(self.quoted_gains),
                "mean_per_win": float(np.mean([d for v in walls.values() for d in v])),
                "by_seed": by_seed,
            }
        for name, values in self.rows.items():
            y, p = np.concatenate(values, axis=1)
            r = result[name] = {"rows": len(y), "positive": int(y.sum())}
            if (
                len(y)
                and not name.startswith(("distance.", "rank."))
                and not name.endswith(".suji_count")
            ):
                r["brier"] = round(float(np.mean((y - p) ** 2)), 6)
                r["constant_brier"] = round(float(y.var()), 6)
            if 0 < y.sum() < len(y):
                r["auc"] = round(auc(y, p), 4)
            if name in self.groups:
                r["positive_wins"] = len(self.groups[name])
        for name, values in self.errors.items():
            v = np.concatenate(values)
            result[name] = {
                "rows": len(v),
                "mean": round(float(v.mean()), 4) if len(v) else None,
            }
            if name in self.values and len(v):
                # Strong constant reference only, never used at inference.
                target = np.concatenate(self.values[name])
                result[name]["median_mae"] = round(
                    float(np.abs(target - np.median(target)).mean()), 4
                )
        return result


def paired_seats(metrics, name, label, prediction, eligible):
    """Within ONE public view compare the same tile for two different seats."""
    for a, b in ((0, 1), (0, 2), (1, 2)):
        keep = eligible[:, a] & eligible[:, b] & (label[:, a] != label[:, b])
        # Compare similarly sized hands so known counts alone cannot win.
        direction = torch.where(label[:, a].bool(), 1.0, -1.0)
        margin = (prediction[:, a] - prediction[:, b]) * direction
        metrics.accuracy("pair." + name, 0.5 + 0.5 * margin.sign(), keep)


def best_wait(metrics, name, truth, score, eligible):
    """Top-one hit per decision, conditional on having an eligible wait.

    Score ties fractionally. Uniform guessing uses the same remaining faces.
    """
    positive = (truth > 0) & eligible
    use = positive.any(-1) & (eligible & ~positive).any(-1)
    best = score.masked_fill(~eligible, -torch.inf).amax(-1, keepdim=True)
    tied = eligible & (score == best)
    hit = (positive & tied).sum(-1) / tied.sum(-1).clamp_min(1)
    random = positive.sum(-1) / eligible.sum(-1).clamp_min(1)
    metrics.accuracy(name + ".hit", hit, use)
    metrics.accuracy(name + ".uniform", random, use)


def whole_wait(
    metrics,
    name,
    truth,
    joint,
    eligible,
    *,
    position=None,
    river=None,
    direct=None,
    remaining=None,
):
    """Score one tenpai hand without ever revealing its waiting faces.

    A shape may occur in more than one valid decomposition. Use the fraction
    of predicted waiting mass supporting it as a ranking score, not a
    calibrated probability of occurrence. For river relations prefer the
    existing whole-seat logits. Compact forecasts predict the union directly.
    """
    flags = truth.amax(-2).bool()
    # Every face is full, half, no suji or honor. Their sum recovers the
    # predicted wait mass including any common P(tenpai) multiplier.
    if joint is not None:
        mass = joint.sum(-2)
        weight = mass[..., wp.S + 1 : wp.S + 5].sum(-1, keepdim=True).clamp_min(1e-10)
        score = mass / weight
    else:
        score = direct.sigmoid()
    for i, shape in enumerate(wp.SHAPES):
        if direct is not None:
            metrics.add(
                "direct." + name + ".shape." + shape,
                flags[..., i],
                direct[..., i].sigmoid(),
                eligible,
            )
        metrics.add(
            "rank." + name + ".shape." + shape, flags[..., i], score[..., i], eligible
        )
    full, half, none, honor = flags[..., wp.S + 1 : wp.S + 5].unbind(-1)
    # Multiple waits are allowed as long as all belong to the same class.
    # A hand with e.g. both a half-suji and a no-suji wait is ambiguous.
    simple = eligible & (full ^ none) & ~half & ~honor
    relation = position if position is not None else score[..., wp.S :]
    metrics.add(
        "rank." + name + ".full_vs_none",
        full,
        relation[..., 1] - relation[..., 3],
        simple,
    )
    metrics.add("rank." + name + ".any_full", full, relation[..., 1], eligible)
    metrics.add("rank." + name + ".any_none", none, relation[..., 3], eligible)
    if river is not None:
        # Same evaluation subset, same known river. Neither scores a
        # future river using information from the end of the hand.
        if remaining is not None:
            for tag, value in (("copies", river), ("copies_wait", joint[..., wp.S :])):
                totals = (value * remaining[..., None]).sum(-2)
                share = totals[..., 1] / (totals[..., 1] + totals[..., 3]).clamp_min(
                    1e-10
                )
                metrics.add(
                    "rank." + name + ".full_vs_none_" + tag, full, share, simple
                )
        for source, totals in (
            ("river", river.sum(-2)),
            ("wait", mass[..., wp.S :]),
        ):
            share = totals[..., 1] / (totals[..., 1] + totals[..., 3]).clamp_min(1e-10)
            metrics.add("rank." + name + ".full_vs_none_" + source, full, share, simple)


def quoted_points(outcomes, actions, *, ron_weight=3):
    """Fixed waits, no oracle win method. Treat three rival discards and one
    draw as equally likely exposures per unseen copy. Only for discard rows.
    """
    offered = outcomes[..., yd.PARENT] == (actions + 1)[:, None]
    mode = outcomes[..., yd.MODE]
    weights = ron_weight * (mode == yd.RON).long() + (mode == yd.TSUMO).long()
    weights *= offered * (outcomes[..., yd.FOLLOWUP] == 0) * outcomes[..., yd.UNSEEN]
    mass = weights.sum(1)
    estimate = (weights * outcomes[..., yd.POINTS]).sum(1) * 100 / mass.clamp_min(1)
    return estimate, mass > 0


def observe(metrics, policy, batch):
    obs, actions, targets, defenses, ids, _ = zip(*batch, strict=True)
    b = len(batch)
    inp = policy._inputs(obs)
    z, public, c, seat, p = policy(inp, observer_only=True)
    pos = torch.arange(b), torch.tensor(actions)
    groups = torch.tensor(ids)
    other = groups[:, None].repeat(1, 3, 1)
    other[..., 3] = (other[..., 3] + torch.arange(1, 4)) % 4
    y = torch.as_tensor(np.stack(defenses))
    ready = y[:, :3, 0]
    hidden = inp[0][:, 5:8] == 0
    add = metrics.add
    add("other.ready_no_riichi", ready, z[..., 0].sigmoid(), hidden & (ready >= 0))
    add("public_self.ready", y[:, 3, 0], public[:, 0, 0].sigmoid(), y[:, 3, 0] >= 0)
    # This seat is inferred solely from public events before the hidden draw.
    mine = y[:, 3, 1:35]
    best_wait(
        metrics,
        "public_self.wait",
        mine,
        public[:, 0, 1:35],
        (mine >= 0) & (y[:, 3, op.SAFE] == 0),
    )
    add(
        "public_self.wait_unknown",
        mine,
        public[:, 0, 1:35].sigmoid(),
        (mine >= 0) & (y[:, 3, op.SAFE] == 0),
    )
    wait = y[:, :3, 1:35]
    best_wait(
        metrics,
        "other.wait",
        wait,
        z[..., 1:35],
        (wait >= 0) & (y[:, :3, op.SAFE] == 0),
    )
    add(
        "other.wait_unknown",
        wait,
        z[..., 1:35].sigmoid(),
        (wait >= 0) & (y[:, :3, op.SAFE] == 0),
    )
    # One legal discard per face and colour per seat. A non-ready rival
    # cannot ron. Unknown entries for a ready rival must stay excluded.
    ron = y[:, :3, 35 : op.SCORE_START]
    possible = torch.zeros_like(ron, dtype=torch.bool)
    for i, (o, a) in enumerate(zip(obs, actions, strict=True)):
        possible[i, :, slots(o, a)[0]] = True
    possible &= (ron >= 0) | (ready[..., None] == 0)
    # History is omitted from the input tuple entirely for WP.
    outcomes, safety = inp[
        7 + int(policy.opponent_history) : 9 + int(policy.opponent_history)
    ]
    safe = safety.transpose(1, 2) != 0
    risk = z[..., :1].sigmoid() * z[..., 35 : op.SCORE_START].sigmoid().masked_fill(
        safe, 0
    )
    add("other.immediate_ron", ron > 0, risk, possible)
    add(
        "other.immediate_ron_ready_unknown",
        ron > 0,
        risk,
        possible & ~safe & (ready[..., None] == 1),
    )
    amount = torch.nn.functional.softplus(z[..., op.SCORE_START : op.CALL_START]) * 8000
    exact_payment = y[:, :3, op.SCORE_START : op.CALL_START].float() * 100
    metrics.error("other.ron_points_mae", exact_payment, amount, ron > 0)
    # Rank candidate tiles within the same hand, holding the opponent fixed.
    candidates = possible & ~safe & (ready[..., None] == 1)
    pairs = (candidates & (ron > 0))[..., None] & (candidates & (ron == 0))[
        ..., None, :
    ]
    diff = risk[..., None] - risk[..., None, :]
    metrics.accuracy("other.ron_pair", (diff > 0).float() + 0.5 * (diff == 0), pairs)
    for j, key in enumerate(("ron_overtaken", "ron_rank_drop")):
        val = y[:, :3, op.RISK_COLUMNS][..., j::2]
        add("other." + key, val, z[..., op.RISK_COLUMNS][..., j::2].sigmoid(), val >= 0)
    call_y = y[:, :3, -discard_calls.SIZE :].reshape(b, 3, PAD_HAND, 3)
    call_z = z[..., -discard_calls.SIZE :]
    pred = discard_calls.probabilities(call_z).unflatten(-1, (3, 3)).transpose(1, 2)
    eligible = (call_y >= 0) & call_z.reshape_as(call_y).isfinite()
    for j, name in enumerate(("chi", "pon", "daiminkan")):
        add("called." + name, call_y[..., j], pred[..., j], eligible[..., j])
    action = discard_calls.joint_scores(call_z).softmax(-1)
    add("called.any", call_y.amax((1, 3)) > 0, 1 - action[..., 0], eligible.any((1, 3)))
    held = y[:, :3, op.COUNT_START : op.ROUTE_START]
    add("other.held", held > 0, 1 - c[:, 1:].softmax(-1)[..., 0], held >= 0)
    left = (4 - 4 * inp[0][:, 54:88]).round().long()
    if p.players.later_calls is not None:
        later, exposed = hf.later_targets(targets, z)
        pred_later = p.players.later_calls.sigmoid()
        add("called.later_offered", later, pred_later, exposed & hidden[..., None])
        for i in range(3):
            add(
                f"called.later_seat_{i + 1}",
                later[:, i],
                pred_later[:, i],
                exposed[:, i] & hidden[:, i, None],
            )
        # No guaranteed exposure. This counts physical opportunities only.
        quotes = torch.tensor(
            np.stack([o.situation[-PAD_HAND * 6 :] for o in obs])
        ).view(b, PAD_HAND, 3, 2)
        metrics.accuracy(
            "pao_exposure",
            quotes[..., 0].amax((1, 2)) > 0,
            torch.ones(b, dtype=torch.bool),
        )
    reader = policy.opponents.tiles
    melds = reader.meld_counts(inp[1][:, PAD_HAND:])[:, 1:]
    prior = reader.prior[left.sum(-1)[:, None, None], melds[:, :, None], left[:, None]]
    add("other.held_prior", held > 0, 1 - prior[..., 0].exp(), held >= 0)
    if seat.local_counts is not None:
        pre = seat.local_ready_wait
        prob = 1 - seat.local_counts.softmax(-1)[..., 0]
        add(
            "local.ready_no_riichi", ready, pre[..., 0].sigmoid(), hidden & (ready >= 0)
        )
        add("local.held", held > 0, prob, held >= 0)
        add(
            "local.wait_unknown",
            wait,
            pre[..., 1:].sigmoid(),
            (wait >= 0) & (y[:, :3, op.SAFE] == 0),
        )
    for sets in range(5):
        same = melds == sets
        if seat.local_counts is not None:
            paired_seats(
                metrics,
                "local_ready",
                ready,
                pre[..., 0].sigmoid(),
                same & hidden & (ready >= 0),
            )
            paired_seats(
                metrics, "local_held", held > 0, prob, same[..., None] & (held >= 0)
            )
            paired_seats(
                metrics,
                "local_wait",
                wait,
                pre[..., 1:].sigmoid(),
                same[..., None] & (wait >= 0) & (y[:, :3, op.SAFE] == 0),
            )
        paired_seats(
            metrics,
            "ready_no_riichi",
            ready,
            z[..., 0].sigmoid(),
            same & hidden & (ready >= 0),
        )
        paired_seats(
            metrics,
            "held",
            held > 0,
            1 - c[:, 1:].softmax(-1)[..., 0],
            same[..., None] & (held >= 0),
        )
        paired_seats(
            metrics,
            "wait",
            wait,
            z[..., 1:35].sigmoid(),
            same[..., None] & (wait >= 0) & (y[:, :3, op.SAFE] == 0),
        )
    truth, mask = wp.seat_targets(seat, defenses, op.COUNT_START)
    # A suji relation to a face is a fact. Whether any actual wait has
    # that relation is uncertain. Compare the logit to a simple river baseline.
    suji = wp.POSITIONS.index("full_suji")
    river = wp.unpack(seat.river_codes, torch.float32)[..., wp.S :]
    full = river[..., suji].bool()
    for name, ss in [("public_self", slice(0, 1)), ("other", slice(1, 4))]:
        whole_wait(
            metrics,
            name,
            truth[:, ss],
            seat.joint[:, ss],
            mask[:, ss].any(-1),
            position=seat.position_logits[:, ss],
            river=river[:, ss],
            direct=seat.whole_logits[:, ss] if seat.whole_logits is not None else None,
            remaining=left[:, None] if name == "other" else None,
        )
        actual = truth[:, ss, :, wp.S + suji].amax(-1)
        flags = full[:, ss]
        possible = flags.any(-1)
        active = mask[:, ss].any(-1)
        add(
            name + ".suji_eligible",
            actual,
            seat.position_logits[:, ss, suji].sigmoid(),
            active & possible,
        )
        add(
            name + ".suji_masked",
            actual,
            seat.position_logits[:, ss, suji].sigmoid() * possible,
            active,
        )
        add(name + ".suji_count", actual, flags.float().sum(-1), active)
        for i, kind in enumerate(wp.SHAPES):
            add(
                name + ".shape." + kind,
                truth[:, ss, :, i],
                seat.shape_logits[:, ss, :, i].sigmoid(),
                mask[:, ss],
            )
        for i, kind in enumerate(wp.POSITIONS):
            add(
                name + ".position." + kind,
                truth[:, ss, :, i + wp.S].amax(-1),
                seat.position_logits[:, ss, i].sigmoid(),
                mask[:, ss].any(-1),
            )
    when = torch.tensor([t.when for t in targets])
    future = (when > 0) & (when != hf.NEVER)
    codes = torch.tensor([t.wait_profile or [0] * 34 for t in targets])
    own = wp.unpack(codes, torch.float32)
    # Condition on reaching a later first tenpai. Immediate waits are
    # deterministic and excluded even when they also have a neural readout.
    wait_truth = torch.tensor([t.waits for t in targets])
    best_wait(
        metrics,
        "own.wait_future",
        wait_truth,
        p.logits[pos][:, hf.WAIT_LOGITS],
        future[:, None].expand_as(wait_truth),
    )
    add(
        "own.wait_future",
        wait_truth,
        p.logits[pos][:, hf.WAIT_LOGITS].sigmoid(),
        future[:, None].expand_as(wait_truth),
    )
    whole_wait(
        metrics,
        "own",
        own,
        None if policy.compact_waits else p.wait_profile[pos],
        future & (codes > 0).any(-1),
        direct=p.details.wait_logits[pos]
        if policy.compact_waits
        else p.details.whole_logits[pos]
        if p.details.whole_logits is not None
        else None,
    )
    wait_logits = p.details.wait_logits[pos]
    for i, kind in enumerate((*wp.SHAPES, *wp.POSITIONS)):
        if policy.compact_waits:
            if i >= wp.S:
                add(
                    "direct.own.position." + kind,
                    own[..., i].amax(-1),
                    wait_logits[:, i].sigmoid(),
                    future & (codes > 0).any(-1),
                )
            continue
        keep = future[:, None] & (codes > 0)
        if "suji" in kind:
            keep &= torch.arange(34) < 27
        add(
            "own." + ("shape." if i < wp.S else "position.") + kind,
            own[..., i],
            wait_logits[..., i].sigmoid(),
            keep,
        )
    result = torch.tensor([t.result for t in targets])
    won = result[:, 0] == 1
    add("own.win", won, p.logits[pos][:, 0].sigmoid(), p.active[pos])
    features = p.features[pos]
    # Compare on identical actual decisions, including changed waits and ura.
    fixed, quoted = quoted_points(outcomes, pos[1])
    equal, _ = quoted_points(outcomes, pos[1], ron_weight=1)
    points = features[:, hf.POINTS]
    blended = torch.where(quoted, fixed, points)
    target = result[:, hf.POINTS]
    gain = (points - target).abs() - (fixed - target).abs()
    for i in torch.where(quoted & won)[0].tolist():
        metrics.quoted_gains[ids[i]].append(gain[i].item())
    for tag, value, mask in (
        ("quoted_net", points, won & quoted),
        ("quoted_rules", fixed, won & quoted),
        ("quoted_equal", equal, won & quoted),
        ("unquoted_net", points, won & ~quoted),
        ("hybrid", blended, won),
    ):
        metrics.error(f"own.{tag}_mae", result[:, hf.POINTS], value, mask)
    add("own.win_when_quoted", won, features[:, hf.WIN], quoted, groups)
    actual_gross = result[:, hf.POINTS].clamp_min(0)
    for tag, value in (("net", points), ("hybrid", blended)):
        gross = features[:, hf.WIN] * value
        metrics.error(f"own.{tag}_gross_mae", actual_gross, gross, p.active[pos])
        metrics.mean(
            f"own.{tag}_gross_mse", (gross - actual_gross).square(), p.active[pos]
        )
    for i, tag in ((hf.POINTS, "points"), (hf.HAN, "han"), (hf.DRAWS, "draws")):
        metrics.error("own." + tag + "_mae", result[:, i], features[:, i], won)
    metrics.error(
        "own.delay_mae",
        torch.tensor([t.delay for t in targets]),
        features[:, hf.DELAY],
        future,
    )
    add("own.eventual_ready", future, 1 - features[:, hf.TIME.stop - 1], when > 0)
    add(
        "other.win",
        torch.tensor([t.opponent_results for t in targets])[..., 0],
        p.players.conditional()[..., 0],
        ready >= 0,
    )
    tsumo_risk = torch.tensor([t.tsumo_risks for t in targets])
    for j, key in enumerate(("tsumo", "tsumo_overtaken", "tsumo_rank_drop")):
        label = tsumo_risk[..., j]
        add("other." + key, label, p.players.tsumo_logits[..., j].sigmoid(), label >= 0)
    releases = torch.tensor([t.released for t in targets])
    released = (releases[..., None] >> torch.arange(34)) & 1
    add(
        "other.released",
        released,
        p.details.released[pos].sigmoid(),
        p.details.possible[:, None].expand_as(released),
    )
    offered = torch.tensor([t.offered or (-1,) * 3 for t in targets])
    add("own.wait_offered", offered, p.details.offered[pos].sigmoid(), offered >= 0)
    discards = torch.tensor([t.discards for t in targets])
    metrics.accuracy(
        "other.next_discard_hit",
        p.players.discards[..., :34].argmax(-1) == discards,
        discards < 34,
    )
    add(
        "other.next_discard",
        discards[..., None] == torch.arange(34),
        p.players.discards[..., :34],
        (discards[..., None] < 34) & (left[:, None] > 0),
    )
    own_prob = p.logits[pos][:, hf.YAKU].sigmoid()
    rivals = torch.tensor([t.opponent_results for t in targets])
    goals = hf.SINGLE_GOALS if policy.score_routes else hf.GOALS
    for j, name in enumerate(goals):
        keep = won & p.possible[pos][:, j]
        for label, ok in [("own.", keep), ("before_ready.", keep & (when > 0))]:
            metrics.add(
                label + name, result[:, hf.YAKU.start + j], own_prob[:, j], ok, groups
            )
        keep = (rivals[..., 0] == 1) & p.players.yaku_mask[..., 1 + j]
        metrics.add(
            "other." + name,
            rivals[..., 1 + j],
            p.players.yaku_logits[..., 1 + j].sigmoid(),
            keep,
            other,
        )
    finish = torch.tensor([t.finish or [-1] * len(hf.FINISH) for t in targets])
    # Separate the chance of winning at all from the conditional method.
    # A public signal must be available *before* the decision, never defined
    # using the yaku the player eventually obtained.
    method = hf.FINISH.index("tsumo")
    tsumo = p.details.finish[pos][:, method].sigmoid()
    valid_method = p.active[pos] & (~won | (finish[:, method] >= 0))
    events = inp[1][:, PAD_HAND:]
    kinds = events.new_tensor(
        [KINDS.index(k) for k in ("chi", "pon", "daiminkan", "chakan", "ankan")]
    )
    mine = (events[..., 5] == 0) & torch.isin(events[..., 0], kinds)
    tags = torch.where(mine, events[..., GROUP], 0)
    sets = torch.nn.functional.one_hot(tags.long(), 5).any(1)[:, 1:].sum(1)
    suits = ((events[..., 1] - 1) % 34) // 9
    shown = torch.stack([(mine & (suits == s)).any(1) for s in range(3)], -1)
    exposed = (sets >= 2) & (shown.sum(1) == 1)
    for name, flag, prob in (("ron", 0, 1 - tsumo), ("tsumo", 1, tsumo)):
        outcome = won & (finish[:, method] == flag)
        for suffix, subset in (
            ("", valid_method),
            (".visible_one_suit", valid_method & exposed),
        ):
            add(
                "own.win_by_" + name + suffix,
                outcome,
                features[:, hf.WIN] * prob,
                subset,
                groups,
            )
            add(
                "own.win_only_for_" + name + suffix,
                outcome,
                features[:, hf.WIN],
                subset,
                groups,
            )
    add(
        "own.tsumo.visible_one_suit",
        finish[:, method],
        tsumo,
        won & exposed & valid_method,
        groups,
    )
    for j, name in enumerate(hf.FINISH):
        metrics.add(
            "own." + name,
            finish[:, j],
            p.details.finish[pos][:, j].sigmoid(),
            won & (finish[:, j] >= 0),
            groups,
        )
    scores = p.players.scores
    actual = torch.tensor([t.opponent_scores for t in targets])
    han, fu, amount = actual[..., :3].unbind(-1)
    ok = han > 0
    metrics.error(
        "other.han_mae", han, scores.han.softmax(-1) @ torch.arange(1.0, 14), ok
    )
    metrics.error("other.weighted_han_mae", han, scores.weighted_han(), ok)
    metrics.error(
        "other.points_mae",
        amount,
        scores.points.softmax(-1) @ torch.tensor(sf.POINTS).float(),
        ok,
    )
    metrics.accuracy("other.fu_accuracy", fu == scores.fu.argmax(-1), fu >= 0)
    metrics.accuracy("other.fu_always_30", fu == sf.FU.index(30), fu >= 0)

    # Score is conditional on winning. Count distinct round/winner combinations
    # as many decisions may refer to the same settlement.
    def score_tail(name, logits, points, valid, ids):
        high = torch.tensor(sf.POINTS) >= 8000
        mass = logits.softmax(-1)[..., high].sum(-1)
        add(name + ".8000_when_won", points >= 8000, mass, valid, ids)

    score_tail("other", scores.points, amount, ok, other)
    if p.details.scores is not None:
        mine = p.details.scores
        own = torch.tensor([t.own_score or sf.MISSING for t in targets])
        valid = won & (own[:, 0] > 0)
        score_tail("own", mine.points[pos], own[:, 2], valid, groups)
        metrics.error(
            "own.weighted_han_mae", own[:, 0], mine.weighted_han()[pos], valid
        )
        known = valid & (own[:, 1] >= 0)
        metrics.accuracy("own.fu_accuracy", own[:, 1] == mine.fu[pos].argmax(-1), known)
        metrics.accuracy("own.fu_always_30", own[:, 1] == sf.FU.index(30), known)
    if p.details.payments is not None:
        amounts = torch.tensor([t.payments or (-1,) * 3 for t in targets])
        bills = p.details.payments
        add("own.pays_rival", amounts > 0, bills.pay[pos].sigmoid(), amounts >= 0)
        costs = (
            bills.amount[pos].softmax(-1)
            @ torch.tensor(action_payments.AMOUNTS).float()
        )
        metrics.error("own.bill_if_paid_mae", amounts, costs, amounts > 0)
    turns = torch.tensor([t.turns for t in targets])
    own_prob = p.details.turn_logits[pos].sigmoid()
    rival_prob = op.turn_distribution(z)[..., 1]
    # Repeated scoring rows for a discard have the same shanten and improving set.
    idx = (
        torch.arange(b),
        (outcomes[..., yd.PARENT] == (pos[1] + 1)[:, None]).long().argmax(-1),
    )
    row = outcomes[idx]
    assert (row[:, yd.PARENT] == pos[1] + 1).all()
    # Compare rankings only. Distance is known at decision time, with no
    # observation of the actual winning tiles. It is not a calibrated probability.
    routes = row[:, yd.WIDTH : yd.IMPROVING].reshape(b, 3, len(yd.ROUTES), 2)
    suits = routes[..., 0].masked_fill(routes[..., 1] == 0, 99).amin(1)
    dist = torch.cat((row[:, yd.DIST : yd.POSSIBLE], suits), 1)
    for j, name in enumerate(goals):
        keep = won & (when > 0) & p.possible[pos][:, j]
        metrics.add(
            "distance." + name,
            result[:, hf.YAKU.start + j],
            -dist[:, j].float(),
            keep,
            groups,
        )
    one = row[:, yd.SHANTEN] == 1
    packed = row[:, None, yd.EXTENDED_END :]
    draw = policy.draw_belief(
        inp[0],
        inp[1][:, PAD_HAND:],
        c,
        policy.opponents.tiles,
        packed,
        p.players.discards,
    )[:, 0]
    belief = draw[:, :3]
    f = torch.arange(34)
    pon, chi = [
        ((packed[:, 0, offset + f // 12] >> (f % 12)) & 1).bool() for offset in (3, 6)
    ]
    # Was at least one improving call offered on those next discards?
    # May count a structural opportunity even if another player won first.
    offers = pon.gather(1, discards.clamp_max(33)) | (
        chi.gather(1, discards.clamp_max(33)) & (torch.arange(3) == 2)
    )
    hit = (offers & (discards < 34)).any(-1)
    for j, tag in enumerate(("uniform", "belief")):
        add(
            "one_shanten." + tag + ".call_offer",
            hit,
            draw[:, 3 + j],
            one & (pon | chi).any(-1),
        )
    improving = (packed[:, 0, f // 12] >> (f % 12)) & 1
    exact = hit_within((improving * left).sum(-1), left.sum(-1))
    for j in range(3):
        suffix = f".ready_{j + 1}"
        seen = (turns[:, j] == 0) | (turns[:, j] == 1)
        label = turns[:, j] == 1
        add("own" + suffix, label, own_prob[:, j], seen)
        for tag, pr in [("net", own_prob), ("uniform", exact), ("belief", belief)]:
            add("one_shanten." + tag + suffix, label, pr[:, j], seen & one)
        r = y[:, :3, op.TURNS][..., j]
        add(
            "other" + suffix, r == 1, rival_prob[..., j], ((r == 0) | (r == 1)) & hidden
        )


@torch.inference_mode()
def evaluate(path, rows):
    ck = torch.load(path, map_location="cpu", weights_only=True)
    policy = model(ck["variant"], ck["seed"]).eval()
    weights = ck.pop("observers")
    missing, extra = policy.load_state_dict(weights, strict=False)
    assert not extra and not any(
        n in missing for n, p in policy.named_parameters() if p.requires_grad
    )
    validation = sorted({row[4][0] for row in rows})
    if set(validation).intersection(ck["train_groups"]):
        raise ValueError("a validation wall was used for training")
    metrics = Metrics()
    for j in range(0, len(rows), 64):
        observe(metrics, policy, rows[j : j + 64])
    return {
        **ck,
        "valid_rows": len(rows),
        "valid_groups": validation,
        "metrics": metrics.report(),
    }


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("folder", type=Path)
    ap.add_argument("model", type=Path, nargs="+")
    ap.add_argument("--own-melds-only", action="store_true")
    a = ap.parse_args()
    rows = samples(a.folder, True)
    if a.own_melds_only:

        def has_own_set(row):
            events = row[0].tokens[PAD_HAND:]
            own = events[:, 5] == 0
            kind = events[:, 0]
            return (
                own & (kind >= KINDS.index("chi")) & (kind <= KINDS.index("chakan"))
            ).any()

        rows = [r for r in rows if has_own_set(r)]
        if not rows:
            ap.error("no held-out decisions after an own meld")
    print(
        json.dumps(
            [evaluate(path, rows) for path in a.model], indent=2, allow_nan=False
        )
    )
