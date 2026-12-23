"""Recover only the public autonomous trajectories selected before planning."""

import json
from pathlib import Path

import torch

from vlm_rl.envs.blackjack import NAMES, RoundView

from .astra_selected import selected
from .blackjack_plateau import load
from .blackjack_prompt import public_state
from .selector_audit import batches


def extract(root):
    picks = {
        (int(row["seed"]), int(row["batch"])): (row, req) for row, req, _ in selected()
    }
    for seed in sorted({s for s, _ in picks}):
        policy = load(root / f"plateau-{seed}", 800)
        for b, batch in enumerate(batches(policy, seed + 1000000, 20000)):
            row, req = picks[seed, b]
            rollout = batch[int(row["episode"])].rollout
            j = int(row["step"])
            step = rollout.steps[j]
            if (
                not rollout.terminated
                or step.obs != req.observation
                or NAMES[step.action] != row["played"]
                or abs(step.value - float(row["v"])) > 1e-5
            ):
                raise ValueError("reproduction failed")
            yield {
                "seed": seed,
                "batch": b,
                "candidate": j,
                "trajectory": [
                    {
                        "step": i,
                        "state": public_state(s.obs),
                        "action": NAMES[s.action],
                        "reward": s.reward,
                    }
                    for i, s in enumerate(rollout.steps)
                ],
            }


def view(state):
    from vlm_rl.envs.blackjack import ACTIONS

    return RoundView(
        state["dealer_upcard"],
        tuple(map(tuple, state["hands"])),
        tuple(state["stakes"]),
        state["active_index_zero_based"],
        state["insured"],
        tuple(ACTIONS[a] for a in state["legal_actions"]),
    )


if __name__ == "__main__":
    import sys

    torch.set_num_threads(1)
    for path in extract(Path(sys.argv[1])):
        print(json.dumps(path))
