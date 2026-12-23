"""Post-hoc diagnostic: can one scalar per physical play explain the decoder?"""

import argparse
from dataclasses import replace
from itertools import combinations
from pathlib import Path
from random import Random

import torch
from torch.nn.utils.rnn import pad_sequence

from experiments.dalmuti_ab_probe import openings
from experiments.dalmuti_dual import OUTPUT, PLAYS
from experiments.dalmuti_goal_eval import load
from experiments.dalmuti_token_probe import ARCHIVE, calibration, held_out
from scripts.dalmuti_gate_eval import save, wait_for
from vlm_rl.envs.dalmuti import DECK, JESTER, Action, plays


def support_hands():
    """Cover all physical plays without assigning arbitrary logits to rare plays."""
    rng = Random(1031)
    for rank in range(1, JESTER):
        # A four-player opening with every copy of one rank, both jesters,
        # and randomly selected fillers. No opponent information is exposed.
        obs = next(openings(1, 2**41 + rank))
        rest = [r for r in DECK if r not in (rank, JESTER)]
        hand = tuple(sorted([rank] * rank + [JESTER] * 2 + rng.sample(rest, 18 - rank)))
        yield replace(obs, hand=hand, choices=plays(hand, ()))


class StaticPlays:
    """A scalar per physical action, with optional frozen tax/revolution scores."""

    def __init__(self, model, table, setup=None):
        self.model, self.table, self.setup = model, table, setup

    def sampled_logits(self, observations, rngs):
        width = max(len(o.choices) for o in observations)
        scores = self.table.new_full((len(observations), width), -torch.inf)
        setup_indices = []
        for i, o in enumerate(observations):
            ids = [OUTPUT[a] for a in o.choices]
            if ids[0] < len(PLAYS):
                scores[i, : len(ids)] = self.table[ids]
            elif self.setup is not None:
                scores[i, : len(ids)] = self.setup[[k - len(PLAYS) for k in ids]]
            else:
                setup_indices.append(i)
        if setup_indices:
            setup = self.model.sampled_logits(
                [observations[i] for i in setup_indices],
                [rngs[i] for i in setup_indices],
            )
            scores[setup_indices, : setup.size(1)] = setup.to(scores)
        return scores


def static_controls(model, fit, groups):
    from experiments.dalmuti_token_probe import mean_features

    augmented = [*fit, *support_hands()]
    if {a for o in augmented for a in o.choices} != set(PLAYS):
        raise ValueError("incomplete support for fixed scores")
    lp = log_probs(model, augmented)
    ids = indices(augmented, lp.size(1))
    table = fit_table(ids, lp.exp())
    with torch.inference_mode():
        setup = model.setup(mean_features(model, fit))[0]
    result = {"n": len(augmented), "scores": table.tolist(), "setup": setup.tolist()}
    for phase, obs in groups.items():
        actual = log_probs(model, obs)
        fixed = fixed_logits(table, indices(obs, actual.size(1))).softmax(-1)
        result[phase] = metrics(actual, fixed)
        if phase == "response":
            result["pass_changes"] = response_changes(actual, fixed)
    return {
        "table": StaticPlays(model, table),
        "constant": StaticPlays(model, table, setup),
    }, result


@torch.inference_mode()
def log_probs(model, obs):
    """Use the actual gate marginal. No sampled actions or rewards are labels."""
    rows = []
    for i in range(0, len(obs), 64):
        x = model._inputs(obs[i : i + 64])
        scores, _ = model(x)
        rows.extend(scores.double().log_softmax(-1).unbind(0))
    return pad_sequence(rows, batch_first=True, padding_value=-torch.inf)


def indices(obs, width):
    return torch.tensor(
        [[OUTPUT[a] for a in o.choices] + [-1] * (width - len(o.choices)) for o in obs]
    )


def fixed_logits(table, ids):
    return table[ids.clamp_min(0)].masked_fill(ids < 0, -torch.inf)


def fit_table(ids, targets):
    # Fit soft labels by convex cross-entropy on the calibration split only.
    # A shared additive offset cancels when the legal scores are normalized.
    table = torch.zeros(len(PLAYS), dtype=torch.float64, requires_grad=True)
    opt = torch.optim.LBFGS(
        [table],
        max_iter=300,
        tolerance_change=1e-12,
        tolerance_grad=1e-10,
        line_search_fn="strong_wolfe",
    )

    def closure():
        opt.zero_grad()
        lp = fixed_logits(table, ids).log_softmax(-1).masked_fill(ids < 0, 0.0)
        loss = -(lp * targets).sum(-1).mean()
        loss.backward()
        return loss

    opt.step(closure)
    return table.detach()


def metrics(lp, approx):
    p = lp.exp()
    tv = 0.5 * (p - approx).abs().sum(1)
    return {
        "n": len(tv),
        "changed": int((p.argmax(1) != approx.argmax(1)).sum()),
        "mean_tv": float(tv.mean()),
        "p95_tv": float(tv.quantile(0.95)),
    }


def response_changes(lp, approx):
    """Column zero is PASS on all reply rows. Also compare plays conditional on submitting."""
    actual, fixed = lp.argmax(1), approx.argmax(1)
    multiple = lp[:, 1:].isfinite().sum(1) > 1
    return {
        "only_decoder_passes": int(((actual == 0) & (fixed != 0)).sum()),
        "only_table_passes": int(((fixed == 0) & (actual != 0)).sum()),
        "both_submit_different": int(
            ((actual != 0) & (fixed != 0) & (actual != fixed)).sum()
        ),
        "multiple_plays": int(multiple.sum()),
        "changed_if_submitting": int(
            (lp[multiple, 1:].argmax(1) != approx[multiple, 1:].argmax(1)).sum()
        ),
    }


def identical_masks(obs, lp):
    """Pair different hands with the exact same legal moves, including PASS."""
    groups = {}
    for i, o in enumerate(obs):
        groups.setdefault(o.choices, {}).setdefault(o.hand, i)
    pairs = []
    for group in groups.values():
        ids = list(group.values())
        if len(ids) > 1:
            pairs.extend(zip(ids, ids[1:] + ids[:1], strict=True))
    if not pairs:
        return {"n": 0}
    i, j = map(list, zip(*pairs, strict=True))
    p, q = lp[i].exp(), lp[j].exp()
    tv = 0.5 * (p - q).abs().sum(1)
    # An illustrative extreme, reported separately from the mean.
    a, b = pairs[int(tv.argmax())]

    def example(index):
        o = obs[index]
        return {
            "hand": o.hand,
            "table": o.table,
            "players": len(o.order),
            "prob": lp[index, : len(o.choices)].exp().tolist(),
        }

    return {
        "n": len(pairs),
        "changed": int((p.argmax(1) != q.argmax(1)).sum()),
        "mean_tv": float(tv.mean()),
        "max_tv": float(tv.max()),
        "example": {
            "choices": [c.cards for c in obs[a].choices],
            "a": example(a),
            "b": example(b),
        },
    }


def relative_preferences(obs, lp):
    # A fixed table must give the same ratio for these alternatives in every context.
    result = {}
    for i, j in [(1, 2), (2, 3), (3, 4), (4, 5)]:
        a, b = Action("play", (12,) * i), Action("play", (12,) * j)
        odds = [
            float(lp[k, o.choices.index(b)] - lp[k, o.choices.index(a)])
            for k, o in enumerate(obs)
            if not o.table
            and JESTER not in o.hand
            and a in o.choices
            and b in o.choices
        ]
        if odds:
            p = torch.tensor(odds, dtype=torch.double).sigmoid()
            result[f"{i}_vs_{j}"] = {
                "n": len(p),
                "prefer_larger": int((p > 0.5).sum()),
                "range": [float(p.min()), float(p.max())],
                "p05_p95": p.quantile(
                    torch.tensor([0.05, 0.95], dtype=p.dtype)
                ).tolist(),
            }
    return result


def measure(model, fit, groups):
    if model.decoder is None or model.towers.gate.ready:
        raise ValueError("expected autonomous submission decoder")
    lp = log_probs(model, fit)
    ids = indices(fit, lp.size(1))
    table = fit_table(ids, lp.exp())
    # Every evaluated reply includes PASS. Co-occurrence with PASS ensures
    # every action in a reply also occurred in the reply-only calibration set.
    replies = torch.tensor([bool(o.table) for o in fit])
    reply_table = fit_table(ids[replies], lp[replies].exp())
    result = {"fit": metrics(lp, fixed_logits(table, ids).softmax(-1))}
    result["scores"] = {
        str(PLAYS[k].cards): float(table[k]) for k in ids.unique().tolist() if k >= 0
    }
    for phase, obs in groups.items():
        lp = log_probs(model, obs)
        scores = fixed_logits(table, indices(obs, lp.size(1)))
        result[phase] = metrics(lp, scores.softmax(-1))
        if phase == "lead":
            result["twelves"] = relative_preferences(obs, lp)
        else:
            result["identical_masks"] = identical_masks(obs, lp)
            result["response_changes"] = response_changes(lp, scores)
            reply_scores = fixed_logits(reply_table, indices(obs, lp.size(1)))
            result["reply_only_fit"] = metrics(lp, reply_scores.softmax(-1))
            result["reply_only_changes"] = response_changes(lp, reply_scores)
    return result


def split():
    groups = held_out(ARCHIVE)
    held = set(groups["lead"] + groups["response"])
    fit = [o for o in calibration(ARCHIVE) if o not in held]
    # Only evaluate observations where every pair co-occurred during fitting.
    seen = {pair for o in fit for pair in combinations(o.choices, 2)}
    return fit, {
        k: [o for o in obs if all(p in seen for p in combinations(o.choices, 2))]
        for k, obs in groups.items()
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path("runs/dalmuti-decoder"))
    p.add_argument("--replica", type=int, choices=(1, 2, 3), required=True)
    p.add_argument("--steps", type=int, nargs="+", default=(80, 160, 320, 480, 600))
    args = p.parse_args()
    torch.set_num_threads(1)
    fit, groups = split()
    for step in args.steps:
        dest = args.root / f"fixed-{args.replica}-{step:08d}.json"
        if dest.exists():
            continue
        model = load(
            wait_for(args.root / f"decoder-{args.replica}/update-{step:08d}.pt")
        )
        result = measure(model, fit, groups)
        save(dest, result)
        print(dest, result["lead"], result["response"], flush=True)


if __name__ == "__main__":
    main()
