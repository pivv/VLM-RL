"""Feedback options discovered from short public PPO sequences, for offline evaluation."""

from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F

from experiments.dalmuti_compare import LeagueDecisionEnv, collect
from experiments.dalmuti_world import encode
from vlm_rl.planning import OptionPlanner, choose_option


def decisions(path):
    return [
        i
        for i, s in enumerate(path.rollout.steps)
        if s.obs.choices[0].kind in ("play", "pass") and len(s.obs.choices) > 1
    ]


@torch.no_grad()
def archive(old, league, games=400, *, offset=0):
    torch.manual_seed(41213 + offset // 400)
    return [
        p
        for i in range(0, games, 10)
        for p in collect(
            old, 2**44 + offset + i, min(10, games - i), offset + i, True, league, True
        )
    ]


@torch.no_grad()
def relative_actions(encoder, obs):
    """Center on the current legal set so a style can act with different hands."""
    inputs = encoder._inputs(obs)
    _, _, queries, pad = encoder._memory(inputs)
    mean = queries.masked_fill(pad[:, :, None], 0).sum(1) / (~pad).sum(1, keepdim=True)
    return F.normalize(queries - mean[:, None], dim=-1), pad


def discover(encoder, paths, span=4, modes=3):
    windows = []
    for p in paths:
        steps = [p.rollout.steps[i] for i in decisions(p)]
        if len(steps) < span:
            continue
        x, _ = relative_actions(encoder, [s.obs for s in steps])
        selected = x[torch.arange(len(x)), [s.action for s in steps]]
        windows.append(selected.unfold(0, span, 1).mean(-1))
    if not windows or sum(len(w) for w in windows) < modes:
        raise ValueError("not enough distinct trajectories")
    samples = F.normalize(torch.cat(windows))
    centers = samples[
        torch.randperm(len(samples), generator=torch.Generator().manual_seed(12))[
            :modes
        ]
    ]
    for _ in range(20):
        labels = (samples @ centers.T).argmax(1)
        centers = F.normalize(
            torch.stack([samples[labels == i].mean(0) for i in range(modes)])
        )
    if not torch.isfinite(centers).all():
        raise ValueError("not enough distinct trajectories")
    return centers


@torch.no_grad()
def choices(policy, encoder, obs, centers):
    """Bias PPO toward each cluster of real decisions. Recompute at each new observation."""
    logits, _ = policy(policy._inputs(obs))
    x, pad = relative_actions(encoder, obs)
    score = logits[:, :, None] + 3 * (x @ centers.T)
    return score.masked_fill(pad[:, :, None], -torch.inf).argmax(1)


@dataclass
class Branch:
    episode: int
    index: int
    mode: int  # 0 is unassisted PPO
    duration: int
    repeat: int


@torch.no_grad()
def play(policy, encoder, centers, league, paths, b):
    p = paths[b.episode]
    start = p.rollout.steps[b.index].obs
    n = len(start.order)
    env = LeagueDecisionEnv(league, players=n)
    seed = 2**46 + b.episode * 100000 + b.index * 100 + b.repeat
    torch.manual_seed(seed)
    obs = env.restore(p.snapshots[b.index], seed=seed)
    if obs != start:
        raise RuntimeError("snapshot mismatch")
    total = 0
    endpoints = {}
    for t in range(p.horizon):
        action = policy.act(obs)[0]
        if b.mode and t < b.duration:
            action = int(choices(policy, encoder, [obs], centers)[0, b.mode - 1])
        if t == 0:
            first = action
        result = env.step(action)
        total += result.reward
        if result.done:
            break
        obs = result.observation
        if t + 1 in (1, 4):
            endpoints[t + 1] = obs
    if not result.terminated:
        raise RuntimeError("expected a complete deal")
    return {
        "episode": b.episode,
        "index": b.index,
        "mode": b.mode,
        "duration": b.duration,
        "repeat": b.repeat,
        "first": first,
        "score": total / (n - 1),
        "steps": t + 1,
        "ends": endpoints,
    }


def rare_mask(z, bank, calibration, quantile=0.90):
    """Distances from observed transitions alone. No fitted dynamics needed."""
    std = bank.std(0).clamp_min(0.01)
    mean = bank.mean(0)
    normalized = (bank - mean) / std

    def radius(points):
        return torch.cat(
            [
                torch.cdist((x - mean) / std, normalized)
                .topk(8, largest=False)
                .values.mean(1)
                for x in points.split(256)
            ]
        )

    return radius(z) > radius(calibration).quantile(quantile)


@torch.no_grad()
def select_entries(paths, policy, encoder, centers, idx, z, reference, budget):
    """Pick historical entrances still rare now. Rank by decline of the entry move."""
    deals = torch.tensor([i for i, _ in idx])
    old = rare_mask(z, z[deals < 160], z[(deals >= 160) & (deals < 200)])
    current = rare_mask(
        z,
        reference["z"][::2][reference["deal"][::2] < 160],
        reference["z"][::2][
            (reference["deal"][::2] >= 160) & (reference["deal"][::2] < 200)
        ],
    )
    seen = set()
    candidates = []
    for j, (i, t) in enumerate(idx):
        if (
            i < 200
            or i in seen
            or idx[j - 1] != (i, t - 1)
            or old[j - 1]
            or not old[j]
            or not current[j]
        ):
            continue
        seen.add(i)
        candidates.append((i, t))
    if not candidates:
        raise ValueError("no recurring rare cases")
    starts = [paths[i].rollout.steps[t] for i, t in candidates]
    prev = [paths[i].rollout.steps[t - 1] for i, t in candidates]
    logp = policy(policy._inputs([s.obs for s in prev]))[0].log_softmax(-1)
    first = choices(policy, encoder, [s.obs for s in starts], centers)
    ranked = []
    for (i, t), p, s, actions in zip(
        candidates, logp, prev, first.tolist(), strict=True
    ):
        drop = s.log_prob - float(p[s.action])
        if drop > 0 and len(set(actions)) > 1:
            ranked.append((drop, i, t))
    ranked.sort(reverse=True)
    return ranked[:budget], {
        "first_entries": len(candidates),
        "declined_distinct": len(ranked),
    }


def training_branches(paths):
    from random import Random

    rng = Random(101)
    for i, path in enumerate(paths[:200]):
        indices = decisions(path)
        for t in rng.sample(indices, min(2, len(indices))):
            yield Branch(i, t, 0, 4, 0)
            for h in (1, 4):
                for mode in range(1, 4):
                    yield Branch(i, t, mode, h, 0)


def validation_branches(cases, repeats):
    for _, i, t in cases:
        for j in range(repeats):
            yield Branch(i, t, 0, 4, j)
            for h in (1, 4):
                for mode in range(1, 4):
                    yield Branch(i, t, mode, h, j)


def options(policy, encoder, obs, centers, h):
    # Column zero denotes stochastic PPO, so do not feed the realized action
    # into its forecast. For one decision identical actions have identical inputs.
    selected = choices(policy, encoder, obs, centers)
    rows = [
        (o, i) for o, moves in zip(obs, selected.tolist(), strict=True) for i in moves
    ]
    z, a = encode(encoder, rows)
    a = a.view(len(obs), 3, -1)
    a = torch.cat([torch.zeros_like(a[:, :1]), a], 1)
    if h == 4:
        a = torch.cat([a, torch.eye(4).expand(len(obs), -1, -1)], -1)
    return z[::3], a, selected


def direct_return(train, scores, episodes, test):
    """Model-free control with the same inputs as the dynamics network.

    Regress final scores directly, without access to next states or done flags.
    """
    mean, scale = train.mean(0), train.std(0, unbiased=False).clamp_min(0.01)
    x, y = (train - mean) / scale, (test - mean) / scale
    groups, inverse = torch.unique(episodes, return_inverse=True)
    estimates = []
    for _ in range(5):
        head = nn.Sequential(
            nn.Linear(x.size(1), 128),
            nn.GELU(),
            nn.Linear(128, 128),
            nn.GELU(),
            nn.Linear(128, 1),
            nn.Sigmoid(),
        )
        sampled = torch.randint(len(groups), (len(groups),))
        indices = torch.arange(len(x)).repeat_interleave(
            sampled.bincount(minlength=len(groups))[inverse]
        )
        optimizer = torch.optim.AdamW(head.parameters(), lr=0.003)
        for _ in range(20):
            for idx in indices[torch.randperm(len(indices))].split(128):
                loss = F.mse_loss(head(x[idx]).squeeze(1), scores[idx])
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
        with torch.no_grad():
            estimates.append(head(y).squeeze(1))
    return torch.stack(estimates).mean(0)


@torch.no_grad()
def describe_forecast(model, future, observations, z, a):
    """Read public consequences from the latent. Never use these to rank modes."""
    real = model.world.normalize(future)
    labels = torch.tensor([[float(not o.table), len(o.hand)] for o in observations])
    x = torch.cat([real, torch.ones(len(real), 1)], 1)
    w = torch.linalg.solve(x.T @ x + torch.eye(x.size(1)), x.T @ labels)
    forecast = model.world(z, a)
    y = model.world.normalize(forecast.following) @ w[:-1] + w[-1]
    return torch.stack(
        [forecast.terminal, y[:, 0].clamp(0, 1), y[:, 1].clamp_min(0)], 1
    )


def train_and_predict(policy, encoder, centers, paths, training, cases, h):
    rows = sorted(
        [r for r in training if r["duration"] == h or r["mode"] == 0],
        key=lambda r: (r["episode"], r["index"], r["mode"]),
    )
    keys = [(r["episode"], r["index"]) for r in rows[::4]]
    if len(rows) != 4 * len(keys) or not all(
        (r["episode"], r["index"]) == keys[j // 4] and r["mode"] == j % 4
        for j, r in enumerate(rows)
    ):
        raise ValueError("each training point needs PPO and three modes")
    if {i for i, _ in keys} & {i for _, i, _ in cases}:
        raise ValueError("held-out deal used in training")
    starts = [paths[i].rollout.steps[t].obs for i, t in keys]
    tests = [paths[i].rollout.steps[t].obs for _, i, t in cases]
    z, a, selected = options(policy, encoder, starts + tests, centers, h)
    n = len(starts)
    done = torch.tensor([h not in r["ends"] for r in rows])
    y = torch.zeros(len(rows), z.size(1))
    observed = [r["ends"][h] for r in rows if h in r["ends"]]
    y[~done] = encode(encoder, [(o, 0) for o in observed])[0]
    rewards = torch.tensor([r["score"] for r in rows])
    episodes = torch.tensor([r["episode"] for r in rows])
    torch.manual_seed(791 + h)
    model = OptionPlanner(z.size(1), a.size(2))
    model.fit(
        z[:n].repeat_interleave(4, 0), a[:n].flatten(0, 1), y, done, episodes, rewards
    )
    test_z, test_a = z[n:].repeat_interleave(4, 0), a[n:].flatten(0, 1)
    ensemble = model(test_z, test_a).view(-1, len(tests), 4)
    public = describe_forecast(model, y[~done], observed, test_z, test_a)
    # Model-free retrieval: same realized branches and state encoder, no dynamics.
    scaled = (z - z[:n].mean(0)) / z[:n].std(0).clamp_min(0.01)
    nearest = torch.cdist(scaled[n:], scaled[:n]).topk(32, largest=False).indices
    replay = rewards.view(n, 4)[nearest].mean(1)
    x = torch.cat([z.repeat_interleave(4, 0), a.flatten(0, 1)], 1)
    torch.manual_seed(791 + h)
    direct = direct_return(x[: 4 * n], rewards, episodes, x[4 * n :]).view(-1, 4)
    return model, {
        "world": ensemble.mean(0),
        "ensemble": ensemble,
        "replay": replay,
        "direct": direct,
        "selected": selected[n:],
        "public": public.view(len(tests), 4, 3),
    }


def choose_methods(estimates):
    methods = {"ppo": torch.zeros(len(estimates[1]["world"]), dtype=torch.long)}
    for kind in ("replay", "direct", "world"):
        for h in (1, 4):
            best = estimates[h][kind].argmax(1)
            offset = 0 if h == 1 else estimates[h][kind].size(1) - 1
            methods[f"{kind}_{h}"] = torch.where(best > 0, best + offset, 0)
        methods[kind + "_both"] = choose_option(estimates[1][kind], estimates[4][kind])
    # Stop the same selected strategy after its first move to isolate persistence.
    ids = methods["world_both"]
    methods["world_same_first"] = torch.where(ids > 3, ids - 3, ids)
    return methods


def compare(cases, methods, verified):
    import numpy as np

    by_key = {
        (r["episode"], r["index"], r["duration"], r["mode"], r["repeat"]): r
        for r in verified
    }
    repeats = max(r["repeat"] for r in verified) + 1
    score = np.zeros((len(cases), 7, repeats))
    steps = np.zeros_like(score)
    for c, (_, i, t) in enumerate(cases):
        for option in range(7):
            h, m = (1, option) if 1 <= option <= 3 else (4, max(0, option - 3))
            for j in range(repeats):
                r = by_key[i, t, h, m, j]
                score[c, option, j] = r["score"]
                steps[c, option, j] = r["steps"]
    rng = np.random.default_rng(41)
    ix = rng.integers(len(cases), size=(5000, len(cases)))

    def ci(diff):
        return np.quantile(diff[ix].mean(1), [0.025, 0.975]).tolist()

    report = {}
    means = {}
    for k, ids in methods.items():
        raw = score[np.arange(len(cases)), ids.numpy()]
        avg = raw.mean(1)
        means[k] = avg
        diff = avg - means["ppo"]
        report[k] = {
            "score": float(avg.mean()),
            "first": float((raw == 1).mean()),
            "delta": float(diff.mean()),
            "ci": ci(diff),
            "switch": int((ids > 0).sum()),
            "learner_steps": int(steps[np.arange(len(cases)), ids.numpy()].sum()),
        }
    for comparator in ("replay_both", "direct_both", "world_same_first"):
        diff = means["world_both"] - means[comparator]
        report["world_vs_" + comparator] = {"gain": float(diff.mean()), "ci": ci(diff)}
    return report
