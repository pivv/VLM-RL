"""Audit which state projections receive gradients and react to changes in score.

Frozen L/S policies, fresh normal self-play. No optimizer, branches, or replay.
The score swap is a sensitivity check on the encoding, not a simulated game.
"""

import argparse
import json
from collections import defaultdict
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch

from experiments.mahjong_grp import SelfGRP
from experiments.mahjong_learning import endgame_cases
from experiments.mahjong_mixed import load
from experiments.mahjong_ppo import play
from vlm_rl import ppo
from vlm_rl.envs.mahjong import hand_forecast, open_yaku, opponents
from vlm_rl.envs.mahjong.policy import RESPONSES

SETTLEMENT = 3 + RESPONSES.index("ron")


def swap_scores(o, gap=10000):
    """Swap our score with the most distant seat while preserving riichi eligibility."""
    if np.any(o.choices[:, 0] >= SETTLEMENT) or (o.choices[:, 0] > 0).sum() < 2:
        return None  # keep win settlement quotes out of this synthetic diagnostic
    s = o.state.copy()
    points = np.rint(s[:4] * 25000 + 25000)
    j = int(np.abs(points - points[0]).argmax())
    if abs(points[j] - points[0]) < gap or min(points[0], points[j]) < 1000:
        return None
    s[0], s[j] = s[j], s[0]
    return replace(o, state=s)


@torch.no_grad()
def sensitivity(policy, obs):
    pairs = [(o, z) for o in obs if (z := swap_scores(o)) is not None]
    if not pairs:
        return {"n": 0}
    rows = []
    for i in range(0, len(pairs), 32):
        batch = pairs[i : i + 32]
        logits, v = policy(policy._inputs([o for pair in batch for o in pair]))
        p, q = logits.softmax(-1).reshape(len(batch), 2, -1).unbind(1)
        rows.append(
            torch.stack(
                (
                    (p - q).abs().sum(-1) / 2,
                    (p.argmax(-1) != q.argmax(-1)).float(),
                    (v[::2] - v[1::2]).abs(),
                ),
                dim=1,
            )
        )
    tv, changed, value = torch.cat(rows).unbind(1)
    return {
        "n": len(pairs),
        "mean_tv": tv.mean().item(),
        "p95_tv": tv.quantile(0.95).item(),
        "changed": int(changed.sum()),
        "mean_abs_value_change": value.mean().item(),
    }


def gradients(policy, paths, labels, cfg, seed):
    """Mean minibatch Frobenius norms before weighting/clipping. None means disconnected."""
    data = [s for path in paths for s in path.steps]
    p = ppo.PPO(gamma=1.0, gae_lambda=cfg["gae_lambda"])
    v = replace(p, gae_lambda=cfg["value_lambda"])
    adv = torch.tensor([a for path in paths for a in ppo.gae(path, p)])
    adv = (adv - adv.mean()) / adv.std(unbiased=False).clamp_min(1e-8)
    target = torch.tensor(
        [a for path in paths for a in ppo.gae(path, v)]
    ) + torch.tensor([s.value for s in data])
    modules = {
        "actor": policy.state,
        "critic": policy.critic_inputs.state,
        "public": policy.public_state,
        "shape": policy.shape_projection,
        "safety": policy.actor_safety,
        "routes": policy.actions.route_widths,
        "reserves": policy.actions.reserves,
    }
    params = {k: m.weight for k, m in modules.items() if m is not None}
    ignored = np.full(policy.opponents.target_shape, -1, dtype=np.int8)
    stats = defaultdict(list)
    order = torch.randperm(len(data), generator=torch.Generator().manual_seed(seed))
    size = cfg["minibatch"]
    for ix in order.tensor_split((len(data) + size - 1) // size):
        steps = [data[i] for i in ix.tolist()]
        obs = [s.obs for s in steps]
        acts = [s.action for s in steps]
        logits, value, opp, pub, *counts, opened, fc, hist = policy(
            policy._inputs(obs),
            predictions=True,
            public_predictions=True,
            count_predictions=policy.opponent_tiles,
            call_predictions=True,
            forecast_predictions=True,
            value_logits=True,
        )
        dist = torch.distributions.Categorical(logits=logits)
        actor = ppo.clipped_terms(
            dist.log_prob(torch.tensor(acts)),
            value,
            dist.entropy(),
            torch.tensor([s.log_prob for s in steps]),
            adv[ix],
            target[ix],
            p,
        ).actor
        private, forecasts, calls, ranks = zip(
            *(labels[i] for i in ix.tolist()), strict=True
        )
        parts = hand_forecast.losses(fc, acts, forecasts)
        terms = {
            "ppo": actor,
            "value": policy.critic.loss(hist, target[ix]),
            "observer": sum(
                opponents.losses(
                    opp,
                    [x if x is not None else ignored for x in private],
                    public_logits=pub,
                    count_logits=counts[0] if counts else None,
                ).values()
            ),
            "forecast": sum(parts.values()) / len(parts),
            "call": sum(open_yaku.losses(opened, calls).values()),
        }
        if fc.rank_logits is not None:
            chosen = fc.rank_logits[torch.arange(len(acts)), torch.tensor(acts)]
            terms["rank"] = torch.nn.functional.cross_entropy(
                chosen, torch.tensor(ranks)
            )
        scores = {}
        for kind, loss in terms.items():
            gs = torch.autograd.grad(
                loss,
                tuple(params.values()),
                allow_unused=True,
                retain_graph=kind != next(reversed(terms)),
            )
            row = {}
            for name, g in zip(params, gs, strict=True):
                row[name] = None if g is None else g.norm().item()
                if name == "actor" and g is not None:
                    scores[kind] = g[:, :4].flatten()
                if g is not None and name in ("actor", "critic", "public"):
                    for title, sl in (
                        ("scores", slice(0, 4)),
                        ("riichi", slice(4, 8)),
                        ("dealer", slice(8, 12)),
                        ("round", slice(16, 17)),
                        ("honba", slice(17, 18)),
                        ("sticks", slice(18, 19)),
                        ("wall", slice(19, 20)),
                        ("format", slice(-1, None)),
                    ):
                        row[name + "." + title] = g[:, sl].norm().item()
            stats[kind].append(row)
        # The call auxiliary classifier also trains the actor's state token.
        # Compare its direction and weighted size before Adam or clipping.
        if scores["ppo"].norm() > 0 and scores["call"].norm() > 0:
            cosine = torch.nn.functional.cosine_similarity(
                scores["ppo"], scores["call"], dim=0
            )
            stats["score_conflict"].append(
                {
                    "cosine": cosine.item(),
                    "negative": float(cosine < 0),
                    "weighted_call_over_ppo": float(
                        cfg["call_aux"] * scores["call"].norm() / scores["ppo"].norm()
                    ),
                }
            )
    return {
        k: {
            col: None if val is None else float(np.mean([t[col] for t in rows]))
            for col, val in rows[0].items()
        }
        for k, rows in stats.items()
    }


def audit(policy, cfg, paths, labels, seed):
    obs = [s.obs for path in paths for s in path.steps]
    score = sensitivity(policy, obs)
    with torch.no_grad():
        cases = list(endgame_cases(range(seed + 10000, seed + 10032)))
        probs = policy.action_logits([o for _, o, _ in cases]).softmax(-1)[:, 1]
    ron = {}
    for k in sorted({k for k, _, _ in cases}):
        ps = probs[[i for i, c in enumerate(cases) if c[0] == k]]
        ron[k] = {
            "n": len(ps),
            "mean_p": ps.mean().item(),
            "chosen": int((ps > 0.5).sum()),
        }
    return {
        "decisions": len(obs),
        "score_swap": score,
        "ron": ron,
        "gradients": gradients(policy, paths, labels, cfg, seed),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--start", type=int, default=1000690000)
    parser.add_argument("--matches", type=int, default=8)
    args = parser.parse_args()
    torch.set_num_threads(1)
    saved = torch.load(
        args.checkpoint, map_location="cpu", weights_only=True, mmap=True
    )
    cfg = saved["config"]
    if args.matches < 1 or not (
        cfg.get("separate_public")
        and cfg.get("tile_safety")
        and cfg.get("value_head") == "hlgauss"
        and cfg.get("long")
    ):
        parser.error("use a positive match count and a full L or S checkpoint")
    model = load(args.checkpoint).requires_grad_(True)
    aux = {}
    grp = (
        (cfg["grp_checkpoint"], cfg["grp_sha256"])
        if cfg.get("grp_checkpoint")
        else None
    )
    if cfg.get("self_grp"):
        grp = SelfGRP(
            args.checkpoint.parent,
            cfg["self_grp"],
            saved["self_grp"],
            utility=model.rank_utility,
        ).source()
    paths, stats = play(
        model,
        range(args.start, args.start + args.matches),
        game_type=169,
        round_rewards=True,
        supervision=aux,
        grp_checkpoint=grp,
        rank_only=cfg.get("rank_only", False),
    )
    labels = [
        (
            aux.get(k),
            aux.get(("forecast", k)),
            aux.get(("open", k)),
            aux.get(("rank", k)),
        )
        for k in (id(s.obs) for path in paths for s in path.steps)
    ]
    result = audit(model, cfg, paths, labels, args.start)
    print(
        json.dumps(
            dict(
                checkpoint=str(args.checkpoint),
                start=args.start,
                matches=args.matches,
                rounds=stats["rounds"],
                **result,
            ),
            indent=2,
            allow_nan=False,
        )
    )


if __name__ == "__main__":
    main()
