"""Small WS Q ablation on paired last discards. No match strength claims."""

import argparse
import json
from collections import Counter
from copy import deepcopy
from functools import partial
from random import Random

import torch

from experiments import mahjong_counterfactual as cf
from experiments import mahjong_ppo
from experiments.mahjong_curriculum import deal_near_ready
from experiments.mahjong_mixed import policy_from_config
from experiments.mahjong_observer_data import wk_config
from experiments.mahjong_parallel import infer
from play.mahjong.table import Table
from vlm_rl.rollout import PolicyStep, Rollout

SCALE = 1000 * mahjong_ppo.POINT_SCALE


def position(seed):
    # Reach the actual last draw through legal engine actions. On half the
    # walls change one tile at the previous turn, so tsumogiri need not keep
    # the original wait. No reference policy or external game records.
    t = Table((), seed, 169, wall_transform=partial(deal_near_ready, one_away=False))
    while t.phase == "play":
        if t.choices[0].kind == "pass":
            t.play(0)
            continue
        left = t.observation.remaining
        if left == 0:
            return t
        tile = t.board.players[t.turn].hand[-1]
        if left == 4 and seed % 2:
            tile = Random(seed).choice(t.observation.hand[:-1])
        t.play(
            next(
                i
                for i, c in enumerate(t.choices)
                if c.kind == "discard" and c.tiles == (tile,)
            )
        )
    raise RuntimeError(f"unexpected early settlement on {seed}")


@torch.no_grad()
def collect(policy, first, size):
    paths, sup = [], {}
    rng = Random(first)
    for lo in range(first, first + size, 32):
        tables = [
            (seed, position(seed)) for seed in range(lo, min(lo + 32, first + size))
        ]
        obs = [policy.encode(t.observation) for _, t in tables]
        samples = infer(policy, obs, [rng.random() for _ in tables], False)
        roots = []
        for (seed, t), o, (played, *_) in zip(tables, obs, samples, strict=True):
            kind, _, other = cf.contrast(t.observation, o, played, rng)
            roots.append(
                cf.Root(seed, id(o), kind, (played, other), t, rng.getrandbits(64))
            )
        cf.evaluate(roots, 2, lambda *_: policy, infer, sup, Counter())
        for (_, t), o, (played, lp, v, _) in zip(tables, obs, samples, strict=True):
            seat = t.turn
            t.play(played)
            while t.phase == "play":
                ix = 0
                if len(t.choices) > 1:
                    ix = infer(
                        policy,
                        [policy.encode(t.observation)],
                        [rng.random()],
                        False,
                        actor_only=True,
                    )[0][0]
                t.play(ix)
            step = PolicyStep(o, played, t.result["delta"][seat] / SCALE, lp, v)
            paths.append(Rollout((step,), 0.0, True, False))
    return paths, sup


@torch.no_grad()
def evaluate(p, data):
    paths, sup = data
    results = []
    for start in range(0, len(paths), 32):
        rows = [path.steps[0] for path in paths[start : start + 32]]
        logits, v, q = p(p._inputs([r.obs for r in rows]), action_values=True)
        for i, r in enumerate(rows):
            pair = sup["branch", id(r.obs)]
            a, b = pair.played, pair.alternative
            hand_only = not any(
                r.obs.tokens[r.obs.choices[j, 2] - 1, 7] for j in (a, b)
            )
            results.append(
                [
                    pair.gap / SCALE,
                    float(q[i, b] - q[i, a]),
                    float(logits[i, b] - logits[i, a]),
                    float(v[i]) - r.reward,
                    hand_only,
                ]
            )
    gap, delta, pref, verr, both = torch.tensor(results).T
    score = {
        "v_mse": verr.square().mean().item(),
        "gap_mse": (delta - gap).square().mean().item(),
    }
    for label, mask in (("all", gap != 0), ("both_held", (gap != 0) & both.bool())):
        score[label] = {
            "pairs": int(mask.sum()),
            "q_correct": int(((delta * gap > 0) & mask).sum()),
            "actor_correct": int(((pref * gap > 0) & mask).sum()),
        }
    return score


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--train", type=int, default=256)
    ap.add_argument("--test", type=int, default=128)
    ap.add_argument("--seed", type=int, default=1222)
    ap.add_argument("--first", type=int, default=20006000)
    args = ap.parse_args()
    if min(args.train, args.test) < 1:
        ap.error("both splits must contain games")
    cfg = wk_config("WS")
    torch.manual_seed(args.seed)
    policy = policy_from_config(cfg)
    start = args.first
    train, labels = collect(policy, start, args.train)
    test = collect(policy, start + args.train, args.test)
    result = {"config": vars(args), "initial": evaluate(policy, test)}
    print(json.dumps(result), flush=True)
    for label, w in (("without_q", 0.0), ("with_q", cfg["q_weight"])):
        p = deepcopy(policy)
        opt = torch.optim.Adam(p.parameters(), lr=cfg["lr"])
        torch.manual_seed(args.seed)
        metrics = mahjong_ppo.minibatch_update(
            p,
            opt,
            train,
            cfg["epochs"],
            32,
            cfg["gae_lambda"],
            supervision=labels,
            value_lambda=cfg["value_lambda"],
            entropy_coef=cfg["entropy_coef"],
            q_weight=w,
            branch_weight=cfg["branch_weight"],
        )
        result[label] = evaluate(p, test) | {
            k: metrics[k] for k in ("q_loss", "q_gap_loss") if k in metrics
        }
        print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
