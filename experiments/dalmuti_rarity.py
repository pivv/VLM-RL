"""Offline Dalmuti audit of action, short window and deal-level rarity."""

import argparse
import json
import sys
from pathlib import Path

import torch

from experiments.dalmuti import ACTION_ID, ACTIONS, load_policy
from experiments.dalmuti_compare import collect
from experiments.dalmuti_league import League
from experiments.dalmuti_plans import rare_mask
from experiments.dalmuti_world import encode
from vlm_rl.envs.dalmuti import Action


def record(encoder, rollouts):
    decisions = [
        (i, s)
        for i, r in enumerate(rollouts)
        for s in r.steps
        if s.obs.choices[0].kind in ("play", "pass")
    ]
    z, a = encode(encoder, [(s.obs, s.action) for _, s in decisions])
    legal = torch.zeros(len(z), len(ACTIONS), dtype=torch.bool)
    for j, (_, s) in enumerate(decisions):
        legal[j, [ACTION_ID[c] for c in s.obs.choices]] = True
    return {
        "deal": torch.tensor([i for i, _ in decisions]),
        "n": torch.tensor([len(s.obs.order) for _, s in decisions]),
        "action": torch.tensor(
            [ACTION_ID[s.obs.choices[s.action]] for _, s in decisions]
        ),
        "legal": legal,
        "z": z,
        "a": a,
    }


@torch.no_grad()
def gather(checkpoint, encoder, offset):
    p = load_policy(checkpoint)
    cfg = torch.load(checkpoint, weights_only=True, map_location="cpu")["league"]
    lg = League(cfg["capacity"])
    lg.load_models(cfg["models"], p)
    seed = 2**38 + offset
    torch.manual_seed(seed + 731)
    paths = []
    for j in range(0, 300, 10):
        paths.extend(collect(p, seed + j, 10, offset + j, True, lg))
        if j % 100 == 90:
            print("deals", offset + j + 10, file=sys.stderr)
    data = record(encoder, paths)
    data["deal"] += offset
    return data


SIZES = torch.tensor([len(a.cards) if a.kind == "play" else 0 for a in ACTIONS])


def opportunities(legal, actions, group):
    """Count a decision once even if several legal actions match the group."""
    offered = legal[:, group].any(1)
    taken = group[actions]
    if (taken & ~offered).any():
        raise ValueError("action group was unavailable")
    return {"available": int(offered.sum()), "chosen": int(taken.sum())}


def windows(deal, width):
    """Return ordered observation indices. No padding across deal boundaries."""
    if width > len(deal):
        return torch.empty((0, width), dtype=torch.long)
    all_rows = torch.arange(len(deal)).unfold(0, width, 1)
    return all_rows[deal[all_rows[:, 0]] == deal[all_rows[:, -1]]]


def summarize(selected, positive):
    return {
        "flagged": int(selected.sum()),
        "events": int(positive.sum()),
        "hits": int((selected & positive).sum()),
    }


def distance(query, bank):
    scale = bank.std(0).clamp_min(0.01)
    bank = bank / scale
    return torch.cat(
        [
            torch.cdist(chunk / scale, bank).topk(8, largest=False).values.mean(1)
            for chunk in query.split(256)
        ]
    )


def shortlist(scores, budget):
    """Split budget across independent signals, filling overlap from later ranks."""
    if not scores or not 0 <= budget <= len(scores[0]):
        raise ValueError("invalid candidate budget")
    ranking = torch.stack([s.argsort(descending=True, stable=True) for s in scores], 1)
    mask = torch.zeros_like(scores[0], dtype=torch.bool)
    chosen = dict.fromkeys(ranking.flatten().tolist())
    mask[list(chosen)[:budget]] = True
    return mask


def audit(data):
    deal, z, act, legal = (data[k] for k in ("deal", "z", "action", "legal"))
    if not (deal.diff() >= 0).all() or not legal.gather(1, act[:, None]).all():
        raise ValueError("need ordered deals and legal decisions")
    # Three disjoint groups, no simulated alternatives in the reference.
    ref, cal, test = deal < 600, (deal >= 600) & (deal < 900), deal >= 900
    free = legal.sum(1) > 1
    eligible = free & test
    size = SIZES[act]
    # Match the state distance gate in the planner, before its other filters.
    state = rare_mask(z, z[ref & free], z[cal & free])
    after = torch.zeros_like(test)
    pair = windows(deal, 2)
    after[pair[:, 0]] = state[pair[:, 1]]
    terminal = torch.ones_like(test)
    terminal[pair[:, 0]] = False

    counts = {}
    for k in (2, 3, 4, 5, 6, 12):
        group = SIZES >= k
        match = eligible & group[act]
        counts[k] = {
            **opportunities(legal[eligible], act[eligible], group),
            "terminal": int((match & terminal).sum()),
            "rare_next": int((match & after).sum()),
            "rare_entry": int((match & after & ~state).sum()),
        }

    # Compare equally long contexts for the same nonterminal actions.
    # t-2, t-1, t, t+1 are four observations around the action at t.
    w = windows(deal, 4)
    w = w[free[w[:, -2]]]
    t = w[:, -2]
    valid = test[t]
    large = size[t[valid]] >= 4
    # Compare detectors at a fixed top-10% review budget. No size threshold
    # enters the ranking, including for the action-only detector.
    budget = len(large) // 10
    totals = torch.bincount(act[ref & free], minlength=len(ACTIONS))
    event = -totals[act].float()
    event[~free] = -torch.inf
    # An independent action stream needs no history or successor. Preserve
    # early leads and final plays even when no four-observation window exists.
    action_flags = shortlist([event[eligible]], int(eligible.sum()) // 10)
    scores = {"action": event[t[valid]]}
    for key, x in (
        ("next", z[w[:, -1]]),
        ("before_after", z[w[:, -2:]].flatten(1)),
        ("four_states", z[w].flatten(1)),
        (
            "four_states_and_actions",
            torch.cat([z[w].flatten(1), data["a"][w[:, :-1]].flatten(1)], 1),
        ),
    ):
        scores[key] = distance(x[valid], x[ref[t]])
    metrics = {k: summarize(shortlist([s], budget), large) for k, s in scores.items()}
    metrics["split_budget"] = summarize(
        shortlist([scores["four_states"], scores["action"]], budget), large
    )

    # Mean pooling loses the index. Compare with retaining the rarest exact
    # action of the deal, including a possible finishing move. Equal deal budget.
    ids, n = deal.unique_consecutive(return_counts=True)
    pooled = torch.stack([chunk.mean(0) for chunk in z.split(n.tolist())])
    peak = torch.stack([v.max() for v in event.split(n.tolist())])
    has_bundle = torch.stack([v.any() for v in ((size >= 4) & free).split(n.tolist())])
    # Rank within player count to avoid spending the budget on large hands.
    seats = data["n"][n.cumsum(0) - 1]
    mean_selected = torch.zeros_like(ids, dtype=torch.bool)
    peak_selected = mean_selected.clone()
    for players in seats.unique():
        bank = pooled[(ids < 600) & (seats == players)]
        query = torch.where((ids >= 900) & (seats == players))[0]
        score = distance(pooled[query], bank)
        budget = len(query) // 10
        for v, mask in [(score, mean_selected), (peak[query], peak_selected)]:
            mask[query] = shortlist([v], budget)

    dozen = torch.arange(len(ACTIONS)) == ACTION_ID[Action("play", (12,) * 12)]
    return {
        "decisions": int(eligible.sum()),
        "counts": counts,
        "all_decisions_action_only": summarize(action_flags, size[eligible] >= 4),
        "terminal_bundles_action_only": int(
            (action_flags & terminal[eligible] & (size[eligible] >= 4)).sum()
        ),
        "twelve_twelves_all_deals": opportunities(legal, act, dozen),
        "matched_nonterminal_decisions": int(valid.sum()),
        "windows": metrics,
        "test_deals": int((ids >= 900).sum()),
        "deals": {
            key: summarize(mask, has_bundle & (ids >= 900))
            for key, mask in [
                ("mean_state", mean_selected),
                ("rarest_action", peak_selected),
            ]
        },
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("policy", type=Path)
    p.add_argument("encoder", type=Path)
    args = p.parse_args()
    torch.set_num_threads(1)
    encoder = load_policy(args.encoder)
    batches = [gather(args.policy, encoder, offset) for offset in range(0, 1500, 300)]
    result = audit({k: torch.cat([b[k] for b in batches]) for k in batches[0]})
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
