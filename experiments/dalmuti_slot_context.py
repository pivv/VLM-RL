"""Separate the selected slot's state read from the parallel Actor state path."""

import argparse
from pathlib import Path

import torch

from experiments.dalmuti_actor_layers import decode, targets, variation
from experiments.dalmuti_decoder_probe import matched_indices
from experiments.dalmuti_goal_eval import load
from experiments.dalmuti_hand_dependency import held_out
from experiments.dalmuti_token_probe import ARCHIVE, calibration
from scripts.dalmuti_gate_eval import save, wait_for


@torch.inference_mode()
def slot_bank(model, fit):
    """Return one g per calibration state and slot, before insertion into A."""
    if model.decoder is None or model.towers.gate.ready:
        raise ValueError("expected an autonomous Decoder")
    distributions, strategies = [], []
    for start in range(0, len(fit), 64):
        *_, gate, g = model._routes(model._inputs(fit[start : start + 64]))
        distributions.append(gate.probs)
        strategies.append(g)
    return torch.cat(strategies), int(torch.cat(distributions).mean(0).argmax())


class ReplaceStrategy:
    """Use a constant or an unrelated g for the same slot, keeping A and the hand."""

    def __init__(self, model, bank, slot=None, *, donor=False):
        if donor and slot is None:
            raise ValueError("donor draws require a fixed slot")
        self.model, self.bank = model, bank
        self.mean = bank.mean(0)
        self.slot, self.donor = slot, donor

    def sampled_logits(self, observations, rngs):
        model = self.model
        x = model._inputs(observations)
        _, pad, state, gate, candidates = model._routes(x)
        strategies = []
        for i, (obs, rng, weights) in enumerate(
            zip(observations, rngs, gate.probs.tolist(), strict=True)
        ):
            # Use one draw from the strategy RNG per decision, just as in
            # the reference. Action sampling uses a separate per-deal RNG.
            if obs.choices[0].kind not in ("play", "pass"):
                z = rng.choices(range(len(weights)), weights)[0]
                g = candidates[i, z]
            elif self.donor:
                g = self.bank[rng.choices(range(len(self.bank)))[0], self.slot]
            else:
                z = rng.choices(range(len(weights)), weights)[0]
                g = self.mean[z if self.slot is None else self.slot]
            strategies.append(g)
        actor = model.actor_output(state, pad, torch.stack(strategies)[:, None])
        return model.action_scores(actor, x)


@torch.inference_mode()
def matched_context(model, observations, slot):
    """Use real pairs sharing hand and legal choices. Fix slot index in all arms."""
    results = {}
    for phase, obs in observations.items():
        pairs = matched_indices(obs)
        if not pairs:
            continue
        totals = {}
        for start in range(0, len(pairs), 64):
            part = pairs[start : start + 64]
            a, b = zip(*part, strict=True)
            x = model._inputs([obs[i] for i in (*a, *b)])
            _, pad, state, gate, candidates = model._routes(x)
            # Receiver inputs contain only the same submission proposals and
            # legal pairs for both members. Padding in the state follows h.
            receiver = model._inputs([obs[i] for i in a])
            h1, h2 = state.chunk(2)
            p1, p2 = pad.chunk(2)
            g1, g2 = candidates.chunk(2)

            def probs(h, p, g, inputs=receiver):
                return model.action_scores(model.actor_output(h, p, g), inputs).softmax(
                    -1
                )

            def accumulate(name, ref, alt, weight, totals=totals):
                tv = 0.5 * (ref - alt).abs().sum(-1)
                changed = ref.argmax(-1) != alt.argmax(-1)
                row = totals.setdefault(name, {"changes": 0.0, "tv": 0.0})
                row["changes"] += float((weight * changed).sum())
                row["tv"] += float((weight * tv).sum())

            for z in range(1, candidates.size(1)):
                current, other = g1[:, z : z + 1], g2[:, z : z + 1]
                ref = probs(h1, p1, current)
                for name, alt in (
                    ("g", probs(h1, p1, other)),
                    ("state", probs(h2, p2, current)),
                    ("both", probs(h2, p2, other)),
                ):
                    if z == slot:
                        accumulate(name, ref, alt, 1.0)
                    # Expected sensitivity, keeping the receiver's draw fixed.
                    # This is not the argmax of a mixture over slots.
                    accumulate("weighted_" + name, ref, alt, gate.probs[: len(part), z])
        results[phase] = {
            "decisions": len(pairs),
            **{
                key: {"changes": row["changes"], "mean_tv": row["tv"] / len(pairs)}
                for key, row in totals.items()
            },
        }
    return results


def diagnose(model, groups, fit):
    """Separate decodable content at a fixed ID from use of that content."""
    obs = groups["lead"] + groups["response"]
    seen = set(obs)
    fit = [o for o in fit if o not in seen]
    train, slot = slot_bank(model, fit)
    test, _ = slot_bank(model, obs)
    g = test[:, slot]
    return {
        "slot": slot,
        "fit": len(fit),
        "test": len(obs),
        "variation": variation(g),
        "r2": decode(train[:, slot], g, targets(fit), targets(obs)),
        **matched_context(model, groups, slot),
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("arm", choices=("decoder", "film"))
    p.add_argument("steps", type=int, nargs="+")
    p.add_argument("--root", type=Path, default=Path("runs"))
    args = p.parse_args()
    torch.set_num_threads(1)
    pool = args.root / (
        "dalmuti-decoder-film" if args.arm == "film" else "dalmuti-decoder"
    )
    groups = held_out(ARCHIVE)
    fit = calibration(ARCHIVE)
    for step in args.steps:
        dest = pool / f"within-{step:08d}"
        dest.mkdir(exist_ok=True)
        for i in (1, 2, 3):
            model = load(wait_for(pool / f"{args.arm}-{i}/update-{step:08d}.pt"))
            if bool(model.decoder.film is not None) != (args.arm == "film"):
                raise ValueError("unexpected strategy conditioning")
            result = diagnose(model, groups, fit)
            save(dest / f"probe-{i}.json", result)
            print(dest, i, result["r2"], flush=True)
