"""Offline prediction of the next learner decision under a frozen Dalmuti league."""

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from random import Random

import torch
from torch import nn
from torch.nn import functional as F

from experiments.dalmuti import load_policy
from experiments.dalmuti_attention import encode_rows
from experiments.dalmuti_compare import LeagueDecisionEnv, collect
from experiments.dalmuti_league import League
from vlm_rl.envs.dalmuti import Observation


@dataclass(frozen=True)
class Transition:
    deal: int
    obs: Observation
    action: int
    following: Observation | None


@torch.no_grad()
def sample(checkpoint, games, seed=2**38):
    """Pair a PPO action and a uniform different action with the same hidden deal.

    Both see identical opponent states and RNG at the branch. Keep public data
    only. The target is the next learner decision after skipping forced passes.
    """
    policy = load_policy(checkpoint)
    data = torch.load(checkpoint, map_location="cpu", weights_only=True)
    if not data.get("league") or not data["skip_passes"]:
        raise ValueError("expected a single-deal league with skipped forced passes")
    league = League(data["league"]["capacity"])
    league.load_models(data["league"]["models"], policy)
    torch.manual_seed(seed + 731)
    rng = Random(seed + 39)
    examples = []
    for offset in range(0, games, 10):
        paths = collect(
            policy, seed + offset, min(10, games - offset), offset, True, league, True
        )
        for i, path in enumerate(paths, offset):
            steps = path.rollout.steps
            env = LeagueDecisionEnv(league, players=len(steps[0].obs.order))
            for t, step in enumerate(steps):
                obs = step.obs
                if len(obs.choices) < 2 or obs.choices[0].kind not in ("play", "pass"):
                    continue
                following = steps[t + 1].obs if t + 1 < len(steps) else None
                alt = rng.randrange(len(obs.choices) - 1)
                alt += int(alt >= step.action)
                if env.restore(path.snapshots[t]) != obs:
                    raise RuntimeError("could not reproduce branch")
                outcome = env.step(alt)
                examples.extend(
                    [
                        Transition(i, obs, step.action, following),
                        Transition(
                            i, obs, alt, None if outcome.done else outcome.observation
                        ),
                    ]
                )
        print(offset + len(paths), len(examples), flush=True)
    return examples


@dataclass(frozen=True)
class Afterstate:
    """Certain changes only, before the next player's move or a new deal."""

    hand: tuple[int, ...]
    table: tuple[int, ...]
    passes: int
    last: int | None


def afterstate(obs, index):
    if type(index) is not int or not 0 <= index < len(obs.choices):
        raise ValueError("illegal action index")
    a = obs.choices[index]
    if a.kind == "play":
        hand = list(obs.hand)
        for r in a.cards:
            hand.remove(r)
        return Afterstate(tuple(hand), a.cards, 0, obs.seat)
    if a.kind == "pass":
        active = len(obs.order) - len(obs.finished)
        required = active - int(obs.sizes[obs.last_player] > 0)
        if obs.passes + 1 == required:
            return Afterstate(obs.hand, (), 0, None)
        return Afterstate(obs.hand, obs.table, obs.passes + 1, obs.last_player)
    raise ValueError("only play and pass have a supported afterstate")


def histogram(cards):
    return [cards.count(r) for r in range(1, 14)]


def context(obs):
    # Summarize the same per-card legality and public rank data as the PPO inputs.
    _, ranks, hand, _, _ = encode_rows(obs, play_features=True)
    playable = [row for row in hand if row[6]]
    stats = [
        len(obs.hand),
        len(obs.table),
        len(playable),
        len(obs.choices),
        obs.passes,
        len(obs.order),
        len(obs.finished),
        min(obs.sizes[s] for s in obs.order if s != obs.seat and obs.sizes[s]),
    ]
    for row in ranks:
        # own count, publicly played, unobserved, playable, recency
        stats.extend([row[6], row[7], row[8], row[-2], row[-1]])
    for i in (8, 9, 10, 11):
        stats.extend(
            [
                min((r[i] for r in playable), default=0),
                max((r[i] for r in playable), default=0),
            ]
        )
    return stats


def action_features(obs, index):
    a = obs.choices[index]
    return [a.kind == "pass", len(a.cards), *histogram(a.cards)]


def effect(obs, index):
    after = afterstate(obs, index)
    counts = histogram(after.hand)
    return [
        len(after.hand),
        not after.hand,
        counts.count(1),
        sum(v > 0 for v in counts),
        after.last == obs.seat,
        after.passes,
        len(after.table),
        not after.table,
        *counts,
        *histogram(after.table),
    ]


@torch.no_grad()
def latent(policy, observations):
    return torch.cat(
        [
            policy.encode(policy._inputs(observations[i : i + 32])).cpu()
            for i in range(0, len(observations), 32)
        ]
    )


def inputs(policy, choices):
    # No targets, environment snapshots, or opponent cards cross this boundary.
    obs = [o for o, _ in choices]
    return [
        latent(policy, obs),
        torch.tensor([action_features(o, i) for o, i in choices], dtype=torch.float32),
        torch.tensor([context(o) for o in obs], dtype=torch.float32),
        torch.tensor([effect(o, i) for o, i in choices], dtype=torch.float32),
    ]


def targets(policy, examples):
    # 0 terminal, 1 next lead, 2 next response. A terminal has no latent target.
    outcome = torch.tensor(
        [
            0 if e.following is None else 1 + int(bool(e.following.table))
            for e in examples
        ]
    )
    future = torch.zeros(len(examples), policy.config["width"])
    if outcome.any():
        future[outcome != 0] = latent(
            policy, [e.following for e in examples if e.following is not None]
        )
    return outcome, future


class SuccessorHead(nn.Module):
    """A diagnostic head on a frozen Transformer. Outputs event logits and E[delta z | continuing]."""

    def __init__(self, dim, width):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(dim, 64),
            nn.GELU(),
            nn.Linear(64, 64),
            nn.GELU(),
            nn.Linear(64, 3 + width),
        )
        self.register_buffer("mean", torch.zeros(dim))
        self.register_buffer("scale", torch.ones(dim))
        self.register_buffer("delta_scale", torch.ones(()))

    def forward(self, x):
        y = self.net((x - self.mean) / self.scale)
        return y[:, :3], y[:, 3:] * self.delta_scale

    def fit(self, x, outcome, delta, epochs=15):
        self.mean.copy_(x.mean(0))
        self.scale.copy_(x.std(0, unbiased=False).clamp_min(0.01))
        self.delta_scale.copy_(
            delta[outcome != 0].square().mean().sqrt().clamp_min(1e-6)
        )
        optimizer = torch.optim.AdamW(self.parameters(), lr=0.003)
        for _ in range(epochs):
            for ids in torch.randperm(len(x)).split(128):
                logits, d = self(x[ids])
                active = outcome[ids] != 0
                loss = F.cross_entropy(logits, outcome[ids])
                if active.any():
                    loss = (
                        loss
                        + F.mse_loss(d[active], delta[ids][active])
                        / self.delta_scale.square()
                    )
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()


def signature(prob, delta, scale):
    # Events are unconditional. Discount the latent change when continuation
    # is unlikely, since no successor target exists at a terminal.
    return torch.cat(
        [prob, (1 - prob[:, :1]) * delta / scale / (delta.size(1) ** 0.5)], dim=1
    )


@torch.no_grad()
def predict(checkpoint, choices, *, policy=None):
    """Estimate (terminal, lead, response), conditional next z and search keys."""
    data = torch.load(checkpoint, map_location="cpu", weights_only=True)
    if policy is None:
        policy = load_policy(checkpoint)
    elif data["attention"] != policy.config or any(
        not torch.equal(data["model"][k], v.cpu())
        for k, v in policy.state_dict().items()
    ):
        raise ValueError("successor head requires the original frozen policy")
    blocks = inputs(policy, choices)
    x = torch.cat(blocks, dim=1)
    head = SuccessorHead(x.size(1), blocks[0].size(1))
    head.load_state_dict(data["head"])
    logits, delta = head.eval()(x)
    prob = logits.softmax(-1)
    return prob, blocks[0] + delta, signature(prob, delta, head.delta_scale)


@torch.no_grad()
def state_neighbors(policy, examples, cutoff):
    # One visit per decision, regardless of the number of alternative branches.
    visits = examples[::2]
    train = torch.tensor([e.deal < cutoff for e in visits])
    obs = [e.obs for e in visits]
    z = F.normalize(latent(policy, obs))
    width = min(16, int(train.sum()))
    idx = (z[~train] @ z[train].T).topk(width).indices
    size = torch.tensor([len(o.table) for o in obs])
    ranks = [{c for a in o.choices for c in a.cards} for o in obs]
    playable = torch.tensor([[r in cards for r in range(1, 14)] for cards in ranks])
    a, b = playable[~train, None], playable[train][idx]
    return {
        "same_table_size": float(
            (size[~train, None] == size[train][idx]).float().mean()
        ),
        "playable_rank_jaccard": float(((a & b).sum(-1) / (a | b).sum(-1)).mean()),
    }


@torch.no_grad()
def evaluate(head, x, z, outcome, future, train, is_pass):
    logits, d = head(x)
    prob = logits.softmax(-1)
    held = ~train
    active = held & (outcome != 0)
    # Paired arms share a starting state. Can the model pick the arm which
    # actually returned the lead, in cases where exactly one arm did?
    lead = (outcome[held] == 1).view(-1, 2)
    pairs = lead[:, 0] != lead[:, 1]
    p = prob[held, 1].view(-1, 2)
    advantage = p[lead & pairs[:, None]] - p[~lead & pairs[:, None]]
    # Search only actions the policy itself took, excluding exploratory alternates.
    keys = signature(prob, d, head.delta_scale)
    both_play = ~is_pass[held].view(-1, 2)[pairs].any(1)
    correct = (advantage > 0).float() + 0.5 * (advantage == 0)
    ref = train & (torch.arange(len(x)) % 2 == 0)
    nearest = (
        torch.cdist(keys[held], keys[ref])
        .topk(min(16, int(ref.sum())), largest=False)
        .indices
    )
    agreement = (outcome[ref][nearest] == outcome[held, None]).float().mean()
    return {
        "event_nll": F.cross_entropy(logits[held], outcome[held]).item(),
        "event_accuracy": (logits[held].argmax(1) == outcome[held])
        .float()
        .mean()
        .item(),
        "lead_pairs": int(pairs.sum()),
        "both_play_pairs": int(both_play.sum()),
        "both_play_accuracy": float(correct[both_play].mean())
        if both_play.any()
        else None,
        "lead_pair_accuracy": float(correct.mean()) if pairs.any() else None,
        "relative_latent_mse": float(
            F.mse_loss((z + d)[active], future[active])
            / F.mse_loss(z[active], future[active])
        ),
        "neighbor_event_match": float(agreement),
    }


def experiment(checkpoint, examples, cutoff, out):
    policy = load_policy(checkpoint)
    train = torch.tensor([e.deal < cutoff for e in examples])
    blocks = inputs(policy, [(e.obs, e.action) for e in examples])
    z = blocks[0]
    outcome, future = targets(policy, examples)
    if not (
        train.any()
        and (~train).any()
        and (outcome[train] != 0).any()
        and (outcome[~train] != 0).any()
    ):
        raise ValueError("need train and held-out deals with continuations")
    out.mkdir(exist_ok=True, parents=True)
    report = {"train": int(train.sum()), "held": int((~train).sum()), "cutoff": cutoff}
    for n, mode in enumerate(("state", "action", "context", "afterstate"), 1):
        torch.manual_seed(721)
        x = torch.cat(blocks[:n], dim=1)
        head = SuccessorHead(x.size(1), z.size(1))
        head.fit(x[train], outcome[train], (future - z)[train])
        report[mode] = evaluate(
            head, x, z, outcome, future, train, blocks[1][:, 0].bool()
        )
        if mode == "afterstate":
            torch.save(
                {
                    "model": policy.state_dict(),
                    "attention": policy.config,
                    "head": head.state_dict(),
                },
                out / "successor.pt",
            )
    (out / "results.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("checkpoint", type=Path)
    p.add_argument("--games", type=int, default=300)
    p.add_argument("--train", type=int, default=240)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--compare-states", type=Path, nargs="+")
    args = p.parse_args()
    if not 0 < args.train < args.games:
        p.error("require 0 < train < games")
    torch.set_num_threads(1)
    examples = sample(args.checkpoint, args.games)
    experiment(args.checkpoint, examples, args.train, args.out)
    if args.compare_states:
        scores = {
            str(path): state_neighbors(load_policy(path), examples, args.train)
            for path in args.compare_states
        }
        (args.out / "state.json").write_text(json.dumps(scores, indent=2))
