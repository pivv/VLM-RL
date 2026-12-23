"""Re-evaluate a locked public review queue with a later autonomous checkpoint."""

import argparse
import json
from pathlib import Path
from random import Random

import torch

from experiments.dalmuti_counterfactual import predict
from experiments.dalmuti_decoder_review import branch_seed, collect, confirm, remix
from experiments.dalmuti_goal_eval import load
from experiments.dalmuti_prompt import review
from scripts.dalmuti_gate_eval import save, wait_for


@torch.inference_mode()
def refresh(folder, step, draws):
    audit = json.loads((folder / "audit.json").read_text())
    requests = json.loads((folder / "queue.json").read_text())
    results = [None] * len(audit)
    for replica in sorted({r["replica"] for r in audit}):
        indices = [i for i, r in enumerate(audit) if r["replica"] == replica]
        cfg = json.loads((folder / replica / "screen.json").read_text())["config"]
        source = Path(cfg["checkpoint"])
        games = collect(
            load(source),
            cfg["seed"] + cfg["reference"],
            cfg["games"],
            indices=[audit[i]["deal"] for i in indices],
        )
        model = load(wait_for(source.parent / f"update-{step:08d}.pt"))
        for i, game in zip(indices, games, strict=True):
            r = audit[i]
            d, t = r["deal"], r["turn"]
            expected = json.loads(requests[i]["input"])["cases"][0]
            if json.loads(json.dumps(dict(review(game, t)[1], id=0))) != expected:
                raise ValueError("reconstructed window differs from public request")
            root = game[t]
            probs, _ = next(predict(model, [root.obs]))
            offset = branch_seed(cfg, d, t) + 3 * 2**18
            rng = Random(offset ^ 2**59)
            variants = [remix(root.game, rng) for _ in range(draws)]
            check = confirm(model, variants, probs, r["best"], offset)
            results[i] = {
                "replica": replica,
                "deal": d,
                "turn": t,
                "probs": probs,
                "alternative": r["actions"][r["best"]],
                "layouts": len({tuple(g.hands) for g in variants}),
                **check,
            }
            print(folder.name, i, replica, d, check["gain"], flush=True)
    save(folder / f"refresh-{step:08d}.json", results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--step", type=int, required=True)
    parser.add_argument("--draws", type=int, default=128)
    args = parser.parse_args()
    if not 0 < args.draws < 2**18:
        parser.error("draws must fit the reserved random stream")
    torch.set_num_threads(1)
    refresh(args.folder, args.step, args.draws)
