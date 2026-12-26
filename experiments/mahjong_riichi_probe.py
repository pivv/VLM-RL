"""Test short-horizon declaration and player style probes on frozen WK observers.

Policy identity is diagnostic only. Previous hands end at the current table
and every prediction is made before the current action is revealed.
"""

import argparse
import gzip
import json
from pathlib import Path
from random import Random

import numpy as np
import torch
from torch.nn import functional as F

from experiments.mahjong_observer_data import read
from experiments.mahjong_observer_fit import model
from experiments.mahjong_own_forecast import score
from vlm_rl.envs.mahjong import opponents as op


def declarations(moves, seed, side, stride):
    """By the rival's next 1/2/3 discards or settlement, whichever comes first."""
    rng = Random(177 * seed + side)
    current = None
    for j, move in enumerate(moves):
        if current != move["deal"]:
            current = move["deal"]
            blocked = set()
        who = move["seat"]
        action = move["action"][0]
        if (
            action in ("discard", "riichi")
            and not move["forced"]
            and rng.randrange(stride) == 0
        ):
            others = [(who + k) % 4 for k in (1, 2, 3)]
            seen = [0] * 4
            first = [4] * 4
            for k in range(j + 1, len(moves)):
                later = moves[k]
                if later["deal"] != current:
                    break
                seat = later["seat"]
                what = later["action"][0]
                if what in ("discard", "riichi"):
                    seen[seat] += 1
                    if what == "riichi":
                        first[seat] = min(seen[seat], 4)
            yield (
                (seed, side, current, who),
                [s not in blocked for s in others],
                [[first[s] <= h for h in (1, 2, 3)] for s in others],
            )
        if action in ("chi", "pon", "daiminkan", "chakan", "riichi"):
            blocked.add(who)


def labeled(data, games):
    for path in sorted(data.glob("*-[01].json.gz")):
        with gzip.open(path, "rt") as f:
            stride = json.load(f)["stride"]
        game = json.loads((games / path.name[:-3]).read_bytes())
        match = game["match"]
        seed, side = match["seed"], (match.get("ppo") or match["candidate"])[0]
        metadata = declarations(game["moves"], seed, side, stride)
        for row, (key, eligible, label) in zip(read(path), metadata, strict=True):
            obs, _, _, _, uid, learner = row
            if key != uid:
                raise ValueError("decision order changed")
            yield obs, eligible, label, learner, seed


@torch.no_grad()
def features(policy, rows):
    obs, available, y, learner, seed = zip(*rows, strict=True)
    x = policy._inputs(obs)
    capture = []
    hook = policy.player_forecast.register_forward_pre_hook(
        lambda m, args: capture.append(args[0][:, 1:].detach())
    )
    try:
        z, *_ = policy(x, observer_only=True)
    finally:
        hook.remove()
    state = x[0]
    valid = (
        torch.tensor(available)
        & (state[:, 5:8] == 0)
        & ((state[:, 1:4] * 250 + 250).round() >= 10)
        & ((state[:, 19:20] * 70).round() >= 4)
    )
    prev = torch.tensor(np.stack([o.previous[1:] for o in obs])).float()
    count = prev[..., 0].gt(0).sum(-1)
    # No intra-hand actions or future outcomes enter the style summary.
    style = prev.sum(-2) / count[..., None].clamp_min(1)
    public = torch.stack(
        [
            state[:, 19:20].expand(-1, 3),
            state[:, 1:4],
            state[:, 9:12],
            z[..., 0].sigmoid(),
            *op.turn_distribution(z)[..., 1].unbind(-1),
        ],
        -1,
    )
    same = torch.tensor([False, True, False]).expand_as(valid)
    wh = torch.tensor(learner)[:, None] == same
    train = (torch.tensor(seed)[:, None] % 5 != 4).expand_as(valid)
    return [
        a[valid]
        for a in (public, capture[0], style, torch.tensor(y), train, wh, same, count)
    ]


def probe(x, y, train):
    # Linear probes with the same ridge penalty; standardization only on train.
    v = x.double()
    v = (v - v[train].mean(0)) / v[train].std(0).clamp_min(1e-4)
    w = torch.zeros(v.size(1) + 1, y.size(1), dtype=v.dtype, requires_grad=True)
    opt = torch.optim.LBFGS([w], max_iter=80, line_search_fn="strong_wolfe")
    a = v[train]
    labels = y[train].double()

    def closure():
        opt.zero_grad()
        loss = (
            F.binary_cross_entropy_with_logits(a @ w[1:] + w[0], labels)
            + 0.001 * w[1:].square().sum()
        )
        loss.backward()
        return loss

    opt.step(closure)
    return (v @ w[1:].detach() + w[0].detach()).sigmoid()


def run(args):
    ck = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    p = model(ck["variant"], ck["seed"]).eval()
    p.load_state_dict(ck["observers"], strict=False)
    if any(s % 5 == 4 for s in ck["train_groups"]):
        raise ValueError("overlapping validation")
    rows = list(labeled(args.folder, args.games))
    batches = [features(p, rows[j : j + 64]) for j in range(0, len(rows), 64)]
    public, latent, style, y, train, wh, same, count = [
        torch.cat(f) for f in zip(*batches, strict=True)
    ]
    report = {}
    for name, x in [
        ("explicit", public),
        ("plus_latent", torch.cat((public, latent), -1)),
        ("plus_style", torch.cat((public, style), -1)),
        ("both", torch.cat((public, latent, style), -1)),
    ]:
        pred = probe(x, y, train)
        report[name] = {}
        for tag, m in [
            ("all", ~train),
            ("same", ~train & same),
            ("different", ~train & ~same),
            ("candidate", ~train & wh),
            ("reference", ~train & ~wh),
        ]:
            report[name][tag] = [
                score(y[m, i].numpy(), pred[m, i].numpy()) for i in range(3)
            ]
    # Can past public statistics alone distinguish these two policies?
    tags = probe(style, wh[:, None], train)[:, 0]
    for h in (0, 3, 6):
        m = ~train & (count >= h)
        report[f"identity_after_{h}"] = score(wh[m].numpy(), tags[m].numpy())
    return report


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for name in ("folder", "games", "checkpoint"):
        ap.add_argument(name, type=Path)
    print(json.dumps(run(ap.parse_args()), indent=2, allow_nan=False))
