"""Paired inference-only sensitivity of a Mahjong forecast policy on arena replays."""

import argparse
import json
from collections import defaultdict
from contextlib import ExitStack, contextmanager
from pathlib import Path
from random import Random

import torch

from experiments.mahjong_mixed import load
from experiments.mahjong_pairs import play_match
from experiments.mahjong_vs_sl import choose_greedy
from play.mahjong.table import Table
from vlm_rl.envs.mahjong import hand_forecast as hf
from vlm_rl.envs.mahjong.constants import PAD_HAND

MODES = (
    "opponent",
    "own",
    "both",
    "both_and_seats",
    "critic_events",
    "past_hands",
    "discard_bias",
    "open_bias",
    "actor_biases",
    "direct_biases",
    "value_read",
    "tile_advice",
    "seat_estimates",
)


def without_estimates(features, own, opponent):
    """Keep the rule-computed immediate readiness and its exact waits."""
    result = features.clone()
    if own:
        now = features[..., hf.TIME.start]
        result.zero_()
        result[..., hf.TIME.start] = now
        result[..., hf.WAIT] = now[..., None] * features[..., hf.WAIT]
        result[..., hf.MATCH] = features[..., hf.MATCH]
    if opponent:
        # Overlap with another player's predicted next discard.
        result[..., hf.MATCH] = 0
    return result


@contextmanager
def ablate(p, mode, inputs):
    """Temporary readout interventions on a frozen policy. Never use in PPO."""
    if p.training or torch.is_grad_enabled() or mode not in MODES:
        raise ValueError("use a supported ablation in inference mode")
    own = mode in ("own", "both", "both_and_seats")
    opponent = mode in ("opponent", "both", "both_and_seats")

    def zero(layer, args, output):
        return torch.zeros_like(output)

    def hide_visibility(layer, args):
        # The final three entries are applicability, public tenpai and wait.
        x = args[0].clone()
        x[..., -2:] = 0
        return (x,)

    def prospects(layer, args):
        return (without_estimates(args[0], own, opponent),)

    def before_compaction(layer, args):
        # Use the canonical layout before composite and face columns are
        # removed. Mask only future shapes, not a known post-discard wait.
        forecast, *rest = args
        values = without_estimates(forecast.features, own, opponent)
        profile = forecast.wait_profile
        if layer.compact_waits and own:
            profile = profile * values[..., hf.TIME.start, None]
        return (forecast._replace(features=values, wait_profile=profile), *rest)

    def open_hand(layer, args):
        # For chi, pon and open kan the first input is a computed fact.
        c = inputs[2]
        x = torch.zeros_like(args[0])
        if p.open_hand.structured:
            call = (c[..., 0] >= 3) & (c[..., 0] <= 5)
            x[..., 0] = call * c[..., 6]
        return (x,)

    def without_seats(layer, args, output):
        return torch.zeros_like(output[0]), output[1]

    def mask_keys(layer, args, kwargs):
        mask = kwargs["src_key_padding_mask"].clone()
        if mode == "critic_events":
            # Retain CLS, hand, dora indicators, calculated features and forecasts.
            mask[:, 1 : 1 + inputs[1].size(1)] |= inputs[1][..., 6] > 0
        else:
            mask[:, -4:] = True
        return args, dict(kwargs, src_key_padding_mask=mask)

    def hide_events(layer, args, output):
        # WC context prefix = round, four seats. Keep dora indicators.
        bias = output.bias.clone()
        events = inputs[1][:, PAD_HAND:, 6] > 0
        bias[:, 5 : 5 + events.size(1)].masked_fill_(events, -torch.inf)
        return output._replace(bias=bias)

    joined = getattr(p, "table_context", False)
    mirrored = getattr(p, "critic_decoder", None) is not None
    with ExitStack() as stack:

        def block(module):
            if module is not None:
                stack.callback(module.register_forward_hook(zero).remove)

        if mode in ("discard_bias", "actor_biases", "direct_biases"):
            # Only the direct 9 -> 2 addition to discard/riichi logits.
            block(p.opponents.actor)
        if mode in ("open_bias", "actor_biases", "direct_biases"):
            block(p.open_hand.bias)
        if mode == "direct_biases":
            block(p.opponents.value)
            if p.tile_heads:
                for key in ("risk", "open_bias"):
                    if key in p.critic_features.q:
                        block(p.critic_features.q[key])
        if mode == "value_read" and p.critic_forecast.read is not None:
            stack.callback(
                p.critic_forecast.read.register_forward_hook(without_seats).remove
            )
        if mode == "tile_advice":
            block(p.opponents.advice)
        if own or opponent:
            critic = p.critic_forecast
            if p.independent_hand:
                critic = critic.early
                if own:
                    for m in (p.actor_decoder.forecast, critic):
                        block(m.details)
                        block(m.opened)
                        if p.wait_profiles:
                            block(m.wait_project)
                else:
                    for m in (p.actor_decoder.forecast, critic):
                        block(m.details)
            if p.score_routes:
                for m in (p.actor_decoder.forecast, critic):
                    stack.callback(
                        m.register_forward_pre_hook(before_compaction).remove
                    )
            else:
                for m in (
                    p.actor_decoder.forecast.project,
                    critic.project if p.independent_hand else critic.prospects,
                ):
                    stack.callback(m.register_forward_pre_hook(prospects).remove)
        if own and p.open_hand.bias is not None:
            stack.callback(p.open_hand.bias.register_forward_pre_hook(open_hand).remove)
        if opponent:
            if p.wait_profiles:
                for m in (
                    p.actor_wait,
                    p.critic_wait,
                    p.actor_wait_position,
                    p.critic_wait_position,
                    p.hand_observer.wait_seats,
                    p.hand_observer.wait_tiles,
                ):
                    block(m)
            o = p.opponents
            for m in (
                o.projection,
                o.actor,
                o.value,
                o.advice,
                o.calls.project,
                p.player_forecast.project,
                p.critic_forecast.players,
                p.critic_forecast.risk,
                p.critic_forecast.call_risk,
            ):
                block(m)
            for m in (p.player_forecast.yaku_project, p.critic_forecast.yaku_project):
                if m is not None:
                    block(m)
            stack.callback(
                p.actions.outcomes.routes.register_forward_pre_hook(
                    hide_visibility
                ).remove
            )
        if mode in ("both_and_seats", "seat_estimates"):
            if joined:
                # Keep exact seat features and the rest of the table intact.
                block(p.actor_table.prediction)
                block(p.critic_table.prediction)
            else:
                decoders = [p.actor_decoder.decoder]
                if mirrored:
                    decoders.append(p.critic_decoder)
                for decoder in decoders:
                    for layer in decoder.layers:
                        stack.callback(
                            layer.multihead_attn.register_forward_hook(
                                without_seats
                            ).remove
                        )
        if joined and mode == "critic_events":
            stack.callback(p.critic_table.register_forward_hook(hide_events).remove)
        elif mode == "critic_events" or (
            not mirrored and mode in ("both_and_seats", "seat_estimates")
        ):
            stack.callback(
                p.critic_encoder.register_forward_pre_hook(
                    mask_keys, with_kwargs=True
                ).remove
            )
        if mode == "past_hands":
            # Empty history invokes the normal cold-start prior.
            def cold(layer, args):
                return torch.zeros_like(args[0]), args[1]

            stack.callback(
                p.opponents.player.past.register_forward_pre_hook(cold).remove
            )
        yield


def sample(files, limit, seed):
    """Reservoir sample by offer type before evaluating the target policies."""
    rng = Random(seed)
    seen = defaultdict(int)
    pools = defaultdict(list)

    def observe(table, move):
        if move["forced"]:
            return
        ob = table.observation
        if ob.choices[0].kind == "discard":
            if any(c.kind == "riichi" for c in ob.choices):
                group = "riichi_option"
            elif any(s.reached for i, s in enumerate(ob.seats) if i != ob.seat):
                group = "facing_riichi"
            else:
                group = "discard"
        else:
            group = ob.choices[1].kind
        seen[group] += 1
        pool = pools[group]
        if len(pool) < limit:
            pool.append(ob)
        else:
            j = rng.randrange(seen[group])
            if j < limit:
                pool[j] = ob

    for path in files:
        r = json.loads(path.read_text())
        wall = r["match"]["seed"]
        play_match(
            Table((), wall, 169), wall, 0, r["moves"], None, None, inspect_move=observe
        )
    return [(group, ob) for group, views in pools.items() for ob in views], dict(seen)


@torch.inference_mode()
def measure(policy, cases, modes=MODES):
    if (
        policy.architecture != "public_players_forecast_critic"
        or policy.open_hand is None
    ):
        raise ValueError(
            "expected a public_players_forecast_critic checkpoint with open-hand prediction"
        )
    totals = defaultdict(lambda: defaultdict(lambda: [0, 0, 0.0, 0.0]))
    for lo in range(0, len(cases), 32):
        batch = cases[lo : lo + 32]
        x = policy._inputs([ob for _, ob in batch])
        logits, v = policy(x)
        p = logits.softmax(-1)
        picks = [
            choose_greedy(ob.choices, row, policy)
            for (_, ob), row in zip(batch, logits, strict=True)
        ]
        for mode in modes:
            with ablate(policy, mode, x):
                other, w = policy(x)
            if not torch.equal(logits.isfinite(), other.isfinite()):
                raise AssertionError("legal actions changed")
            tv = (p - other.softmax(-1)).abs().sum(-1) * 0.5
            absolute = (v - w).abs() * 50000
            for i, (group, ob) in enumerate(batch):
                changed = choose_greedy(ob.choices, other[i], policy) != picks[i]
                for key in ("all", group):
                    row = totals[mode][key]
                    row[0] += 1
                    row[1] += int(changed)
                    row[2] += tv[i].item()
                    row[3] += absolute[i].item()
    return {
        mode: {
            group: {
                "n": n,
                "changed": changes,
                "mean_tv": tv / n,
                "mean_abs_value_points": value / n,
            }
            for group, (n, changes, tv, value) in rows.items()
        }
        for mode, rows in totals.items()
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoints", type=Path, nargs="+")
    parser.add_argument("--replays", type=Path, nargs="+", required=True)
    parser.add_argument("--limit", type=int, default=256)
    parser.add_argument("--modes", nargs="+", choices=MODES, default=MODES)
    parser.add_argument("--seed", type=int, default=1223)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.limit < 1:
        parser.error("sample limit must be positive")
    torch.set_num_threads(1)
    cases, seen = sample(args.replays, args.limit, args.seed)
    report = {
        "replays": list(map(str, args.replays)),
        "seed": args.seed,
        "limit": args.limit,
        "available": seen,
        "samples": len(cases),
        "results": {},
    }
    print("decisions", len(cases), seen, flush=True)
    for path in args.checkpoints:
        result = measure(load(path), cases, args.modes)
        report["results"][str(path)] = result
        print(path, {k: v["all"] for k, v in result.items()}, flush=True)
    args.out.parent.mkdir(exist_ok=True, parents=True)
    args.out.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
