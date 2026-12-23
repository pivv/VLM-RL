"""A from-scratch Transformer PPO baseline against random or frozen league opponents."""

import argparse
import json
from itertools import combinations_with_replacement
from pathlib import Path
from statistics import fmean

import torch
from torch import nn

from experiments.dalmuti_league import League, LeagueEnv
from vlm_rl.envs.dalmuti import (
    DECK,
    DECLARE,
    DECLINE,
    PASS,
    Action,
    DalmutiEnv,
    Observation,
    plays,
)
from vlm_rl.ppo import PPO
from vlm_rl.rollout import collect_many
from vlm_rl.training import train_step
from vlm_rl.transformer import TransformerActorCritic

# A shared vocabulary across player counts. The actor returns logits in the
# observation's own choice order, so no global action IDs reach the engine.
ACTIONS = (PASS, DECLARE, DECLINE, *plays(DECK, ())) + tuple(
    Action("tax", cards)
    for n in (1, 2)
    for cards in combinations_with_replacement(range(1, 14), n)
    if cards != (1, 1)
)
ACTION_ID = {a: i for i, a in enumerate(ACTIONS)}


def features(obs: Observation):
    # Four 13-bin card histograms and up to eight public player rows,
    # ordered from highest to lowest social rank.
    rows = [[0.0] * 18 for _ in range(12)]
    for row, cards in enumerate((obs.hand, obs.table, obs.given, obs.received)):
        for rank in cards:
            rows[row][rank - 1] += 1
    indices = {seat: 4 + i for i, seat in enumerate(obs.order)}
    for seat, i in indices.items():
        rows[i][13:] = [
            1,
            seat == obs.seat,
            seat == obs.last_player,
            obs.sizes[seat] / 20,
            obs.scores[seat] / (obs.total_hands * (len(obs.order) - 1)),
        ]
    for event in obs.history:
        for card in event.action.cards:
            rows[indices[event.player]][card - 1] += 1
    rows[0][13:] = [
        obs.hand_number / obs.total_hands,
        obs.passes / len(obs.order),
        obs.choices[0].kind == "tax",
        obs.choices[0] == DECLINE,
        obs.choices[0] == PASS,
    ]
    return rows


class DalmutiTransformer(TransformerActorCritic):
    def __init__(self, width=32):
        super().__init__(len(ACTIONS), width)

    def init_tokens(self, width):
        self.tokens = nn.Linear(18, width)
        self.position = nn.Parameter(torch.randn(12, width) * 0.02)

    def _inputs(self, observations):
        width = max(len(obs.choices) for obs in observations)
        legal = [
            [ACTION_ID[c] for c in obs.choices] + [-1] * (width - len(obs.choices))
            for obs in observations
        ]
        device = self.readout.device
        return (
            torch.tensor([features(obs) for obs in observations], device=device),
            torch.tensor(legal, device=device),
        )

    def tokenize(self, inputs):
        return self.tokens(inputs[0]) + self.position

    def forward(self, inputs):
        logits, value = super().forward(inputs)
        indices = inputs[1]
        selected = logits.gather(1, indices.clamp_min(0))
        return selected.masked_fill(indices < 0, -torch.inf), value


def attention_policy(config):
    if config.get("architecture") == "dual":
        from experiments.dalmuti_dual import DualHandPolicy, SampledHandPolicy

        options = {k: v for k, v in config.items() if k != "architecture"}
        if options.get("context") == "sample":
            options.pop("context")
            return SampledHandPolicy(**options)
        return DualHandPolicy(**options)
    from experiments.dalmuti_attention import TableAttention

    return TableAttention(**config)


def load_policy(path, device="cpu"):
    """Both the initial web policy and new legal-query policies."""
    data = torch.load(path, map_location="cpu", weights_only=True)
    if "attention" in data:
        model = attention_policy(data["attention"])
    else:
        model = DalmutiTransformer(width=data["model"]["readout"].shape[-1])
    model.load_state_dict(data["model"])
    return model.eval().to(device)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--players", type=int, choices=range(4, 9), default=6)
    p.add_argument("--hands", type=int, default=1)
    p.add_argument("--stripped", action="store_true")
    p.add_argument("--first-revolution", action="store_true")
    p.add_argument("--updates", type=int, default=2)
    p.add_argument("--episodes", type=int, default=16)
    p.add_argument("--opponents", choices=("random", "league"), default="random")
    p.add_argument("--pool-size", type=int, default=8)
    p.add_argument("--snapshot-every", type=int, default=4)
    p.add_argument("--seed", type=int, default=12)
    p.add_argument("--device", choices=("cpu", "cuda", "auto"), default="auto")
    p.add_argument("--save", type=Path)
    p.add_argument(
        "--replay",
        type=Path,
        help="Write a standalone HTML replay for a separate demo deal",
    )
    args = p.parse_args()
    if args.updates < 0 or args.episodes < 1:
        p.error("expected nonnegative updates and positive episodes")
    if args.pool_size < 2 or args.snapshot_every < 1:
        p.error("expected a pool of at least two and a positive snapshot interval")
    device = args.device
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda" and not torch.cuda.is_available():
        p.error("CUDA is unavailable to PyTorch in this shell")
    torch.set_num_threads(2)
    torch.manual_seed(args.seed)
    policy = DalmutiTransformer().to(device)
    optimizer = torch.optim.Adam(policy.parameters(), lr=3e-4)
    config = {
        "players": args.players,
        "hands": args.hands,
        "stripped": args.stripped,
        "first_revolution": args.first_revolution,
    }

    def factory():
        return DalmutiEnv(**config)

    league = League(args.pool_size) if args.opponents == "league" else None
    if league:
        league.publish(0, policy)

    def training_env():
        return LeagueEnv(league, **config) if league else factory()

    # At most 80 nonpasses per deal, each followed by at most N-1 passes.
    horizon = (80 * args.players + 3) * args.hands
    if args.seed < 0 or args.updates * args.episodes >= 2**32:
        p.error("use a nonnegative seed and fewer than 2**32 training episodes")
    # Python's Random(-n) and Random(n) deal the same cards.
    eval_start = args.seed + 2**32
    eval_seeds = range(eval_start, eval_start + args.episodes)

    @torch.no_grad()
    def evaluate(update):
        policy.eval()
        # Reuse the evaluation random stream without advancing training RNG.
        with torch.random.fork_rng(
            devices=[torch.cuda.current_device()] if device == "cuda" else []
        ):
            torch.random.default_generator.manual_seed(eval_start)
            if device == "cuda":
                torch.cuda.manual_seed(eval_start)
            paths = collect_many(factory, policy, eval_seeds, horizon, False)
        scores = [sum(s.reward for s in o.rollout.steps) for o in paths]
        if not all(o.rollout.terminated for o in paths):
            raise RuntimeError("unexpected truncation")
        print(
            json.dumps(
                {
                    "update": update,
                    "training_opponents": args.opponents,
                    "pool": list(league.models) if league else [],
                    "evaluation_opponents": "random",
                    "last_hand_first_place_rate": fmean(
                        o.rollout.steps[-1].reward == args.players - 1 for o in paths
                    ),
                    "device": str(policy.readout.device),
                    "players": args.players,
                    "hands": args.hands,
                    "episodes": args.episodes,
                    "mean_points_per_hand": fmean(scores) / args.hands,
                    "mean_place": args.players - fmean(scores) / args.hands,
                }
            ),
            flush=True,
        )

    evaluate(0)
    for update in range(args.updates):
        start = args.seed + update * args.episodes
        train_step(
            training_env(),
            policy,
            optimizer,
            factory=training_env,
            seeds=range(start, start + args.episodes),
            horizon=horizon,
            update=update,
            cfg=PPO(gamma=1),
            epochs=2,
        )
        if league and (update + 1) % args.snapshot_every == 0:
            league.publish(update + 1, policy)
    if args.updates:
        evaluate(args.updates)
    if args.save:
        args.save.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"model": policy.state_dict(), "config": config}, args.save)
    if args.replay:
        from play.dalmuti import write_replay

        write_replay(args.replay, policy, seed=eval_start + args.episodes, **config)


if __name__ == "__main__":
    main()
