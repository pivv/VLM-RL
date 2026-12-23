"""Measure policy retention on actual historical decisions reconstructed from PPO checkpoints."""

import argparse
import json
from pathlib import Path

import torch

from experiments.dalmuti_compare import collect, update_policy
from experiments.dalmuti_goal_eval import load, load_league, probabilities
from vlm_rl.envs.dalmuti import PASS


def replay(start, end):
    state = torch.load(start, map_location="cpu", weights_only=True)
    target = torch.load(end, map_location="cpu", weights_only=True)
    if state["goals"] or state["device"] != "cpu" or not state["skip_passes"]:
        raise ValueError("requires a CPU plain decision PPO checkpoint")
    model, league = load(start), load_league(start)
    opt = torch.optim.Adam(model.parameters())
    opt.load_state_dict(state["optimizer"])
    torch.set_rng_state(state["rng"])
    episodes = state["episodes"]
    paths = []
    for u in range(state["update"] + 1, target["update"] + 1):
        offset = (u - 1) * episodes
        batch = collect(model, state["seed"] + offset, episodes, offset, True, league)
        update_policy(model, opt, batch, state["microbatch"])
        if u % state["league"]["interval"] == 0:
            league.publish(u, model)
        paths.extend(batch)
        if u % 10 == 0:
            print("replayed through", u, flush=True)
    if (
        not paths
        or sum(len(t.steps) for t in paths) != target["decisions"] - state["decisions"]
        or not torch.equal(torch.get_rng_state(), target["rng"])
        or any(
            not torch.equal(w, target["model"][k])
            for k, w in model.state_dict().items()
        )
    ):
        raise ValueError("reconstructed updates differ from saved policy")
    return paths


@torch.inference_mode()
def measure(paths, reference, policies, *, track_values=False):
    """Weight decisions equally. Group mean pass probability only over optional passes."""
    steps = [s for t in paths for s in t.steps if len(s.obs.choices) > 1]
    if not steps:
        raise ValueError("no historical decisions with multiple actions")

    def mean_or_none(x):
        return x.mean().item() if x.numel() else None

    def predict(model, obs):
        if not track_values:
            return probabilities(model, obs).double(), None
        logits, values = model(model._inputs(obs))
        return logits.softmax(-1).double(), values.double()

    passing = torch.tensor([s.obs.choices[0] == PASS for s in steps])
    report = {
        "deals": len(paths),
        "decisions": len(steps),
        "optional_passes": int(passing.sum()),
        "models": {},
    }
    chunks = []
    for i in range(0, len(steps), 64):
        chunk = steps[i : i + 64]
        obs = [s.obs for s in chunk]
        chunks.append((obs, [s.action for s in chunk], predict(reference, obs)))
    for label, model in policies.items():
        data = []
        value_errors = []
        for obs, actions, old in chunks:
            p, old_values = old
            q, values = old if model is reference else predict(model, obs)
            if track_values:
                value_errors.append((values - old_values).square())
            # Both policies are masked over the same legal set. Padding has zero mass.
            logq = q.clamp_min(1e-30).log()
            kl = (p * (p.clamp_min(1e-30).log() - logq)).sum(1)
            nll = -logq[range(len(obs)), actions]
            agree = (p.argmax(1) == q.argmax(1)).double()
            data.append(torch.stack([kl, nll, agree, q[:, 0]], 1))
        kl, nll, agree, first = torch.cat(data).T
        result = {
            "kl_nats": kl.mean().item(),
            "historical_nll": nll.mean().item(),
            "top1_agreement": agree.mean().item(),
            "pass_probability": mean_or_none(first[passing]),
            "pass_kl": mean_or_none(kl[passing]),
            "other_kl": mean_or_none(kl[~passing]),
        }
        if track_values:
            result["value_drift_rmse"] = torch.cat(value_errors).mean().sqrt().item()
            result["kl_p95"] = kl.quantile(0.95).item()
        report["models"][label] = result
        print(label, result, flush=True)
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("start", type=Path)
    p.add_argument("end", type=Path)
    p.add_argument("models", nargs="+", type=Path)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    torch.set_num_threads(1)
    paths = replay(args.start, args.end)
    args.out.mkdir(parents=True, exist_ok=True)
    torch.save(paths, args.out / "historical.pt")
    ref = load(args.end)
    models = {"before": ref, **{f.parent.name: load(f) for f in args.models}}
    result = measure(paths, ref, models)
    result.update(start=str(args.start), end=str(args.end), exact_replay=True)
    (args.out / "retention.json").write_text(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
