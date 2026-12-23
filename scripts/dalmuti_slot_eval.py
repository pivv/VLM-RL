"""Replay Sampling, gate and strategy-FiLM ablations on the same league deals."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
from pathlib import Path

import torch

from experiments.dalmuti_decoder_probe import difference, probe
from experiments.dalmuti_fixed_pairs import identical_masks, log_probs, static_controls
from experiments.dalmuti_goal_eval import load, load_league, paired
from experiments.dalmuti_hand_dependency import held_out
from experiments.dalmuti_review_eval import SharedOpponent, play_deals
from experiments.dalmuti_slot_context import ReplaceStrategy, matched_context, slot_bank
from experiments.dalmuti_token_probe import (
    ARCHIVE,
    FixedActor,
    calibration,
    mean_features,
)
from scripts.dalmuti_decoder_eval import METRICS, outcomes_for
from scripts.dalmuti_gate_eval import save, schedule, wait_for
from scripts.dalmuti_standings import paired_rows, standings

# Checkpoint directory, checkpoint prefix and the reference arm in the paired run.
RUNS = {
    "film": ("dalmuti-decoder-film", "film", "decoder"),
    "fixed": ("dalmuti-sampling", "sample", "sample"),
    "gate": ("dalmuti-decoder", "decoder", "decoder"),
    "context": ("dalmuti-decoder", "decoder", "decoder"),
    "table": ("dalmuti-decoder", "decoder", "decoder"),
}


class FixedGate:
    """Change slot selection only. Keep the entire state-conditioned actor."""

    def __init__(self, model, weights):
        self.model = model
        self.weights = weights.tolist()

    def sampled_logits(self, observations, rngs):
        x = self.model._inputs(observations)
        routes = self.model._routes(x)
        slots = []
        for obs, rng, p in zip(
            observations, rngs, routes[3].probs.tolist(), strict=True
        ):
            if obs.choices[0].kind in ("play", "pass"):
                p = self.weights
            slots.append(rng.choices(range(len(p)), p)[0])
        return self.model.action_scores(self.model._conditional(routes, slots), x)


@torch.inference_mode()
def gate_controls(model, observations, fit):
    """Estimate a state-independent prior without using rewards or test deals."""
    if model.towers.gate.ready or model.decoder is None:
        raise ValueError("expected an autonomous Decoder")
    weights = torch.cat(
        [
            model._routes(model._inputs(fit[i : i + 64]))[3].probs
            for i in range(0, len(fit), 64)
        ]
    ).mean(0)
    one = torch.zeros_like(weights)
    one[weights.argmax()] = 1
    variants = {"gate": FixedGate(model, weights), "single": FixedGate(model, one)}
    probes = {"prior": weights.tolist(), "slot": int(weights.argmax())}
    for phase, obs in observations.items():
        rows = []
        for i in range(0, len(obs), 64):
            x = model._inputs(obs[i : i + 64])
            _, pad, state, gate, candidates = model._routes(x)
            conditional = torch.stack(
                [
                    model.action_scores(
                        model.actor_output(state, pad, g[:, None]), x
                    ).softmax(-1)
                    for g in candidates[:, 1:].unbind(1)
                ],
                dim=1,
            )
            p = (conditional * gate.probs[:, 1:, None]).sum(1)
            prior = (conditional * weights[None, 1:, None]).sum(1)
            single = conditional[:, int(weights.argmax()) - 1]
            rows.append((p, prior, single))
        probes[phase] = {}
        for j, key in enumerate(("gate", "single"), 1):
            parts = [difference(row[0], row[j]) for row in rows]
            probes[phase][key] = {
                "decisions": len(obs),
                "changed": sum(d["changed"] for d in parts),
                "mean_tv": sum(d["mean_tv"] * d["decisions"] for d in parts) / len(obs),
            }
    return variants, probes


def variants(model, observations):
    """Hold the legal tree fixed for Sampling, or remove only the new FiLM path."""
    if model.towers.gate.ready:
        raise ValueError("expected an autonomous checkpoint")
    if model.decoder is None:
        fixed = FixedActor(model, mean_features(model, calibration(ARCHIVE)))
        comparisons = {}
        for phase, obs in observations.items():
            lp = log_probs(model, obs)
            static = log_probs(fixed, obs)
            comparisons[phase] = difference(lp.exp(), static.exp())
            if phase == "response":
                comparisons["identical_masks"] = identical_masks(obs, lp)
        return {"fixed": fixed}, comparisons
    neutral = deepcopy(model)
    with torch.no_grad():
        for param in neutral.decoder.film.parameters():
            param.zero_()
    models = {"film": model, "neutral": neutral}
    return models, {
        name: {k: probe(m, v) for k, v in observations.items()}
        for name, m in models.items()
    }


def compare(rows, arm, baseline):
    values = outcomes_for(rows, (arm, baseline))
    return {
        **paired(values[arm], values[baseline], metrics=METRICS),
        "changed_places": sum(
            r["arms"][arm]["place"] != r["arms"][baseline]["place"] for r in rows
        ),
    }


def evaluate_seed(root, mode, step, i, league_path):
    torch.set_num_threads(1)
    folder, prefix, baseline = RUNS[mode]
    source = root / "dalmuti-decoder" / f"paired-{step:08d}"
    rows = paired_rows(source, (i,))
    if len(rows) != 900:
        raise ValueError("incomplete paired reference")
    path = wait_for(root / folder / f"{prefix}-{i}/update-{step:08d}.pt")
    ck = torch.load(path, map_location="cpu", weights_only=True)
    if (ck["seed"], ck["update"], ck["episodes"]) != (200 + i, step, 10):
        raise ValueError(f"unmatched run at {path}")
    if ck["attention"].get("strategy_film", False) != (mode == "film"):
        raise ValueError(f"unexpected variant at {path}")
    league = load_league(league_path)
    league.models = {k: SharedOpponent(m) for k, m in league.models.items()}
    obs = held_out(ARCHIVE)
    if mode == "gate":
        models, probes = gate_controls(load(path), obs, calibration(ARCHIVE))
    elif mode == "table":
        models, probes = static_controls(load(path), calibration(ARCHIVE), obs)
    elif mode == "context":
        model = load(path)
        bank, slot = slot_bank(model, calibration(ARCHIVE))
        models = {
            "single_mean": ReplaceStrategy(model, bank, slot),
            "single_donor": ReplaceStrategy(model, bank, slot, donor=True),
            "dynamic_mean": ReplaceStrategy(model, bank),
        }
        probes = {"slot": slot, **matched_context(model, obs, slot)}
        save(root / folder / f"context-eval-{step:08d}/probe-{i}.json", probes)
    else:
        models, probes = variants(load(path), obs)
    result = play_deals(models, league, schedule(rows), 50)
    for row in rows:
        row["arms"] = {baseline: row["arms"][baseline]}
    if mode == "context":
        gate_path = root / folder / f"gate-eval-{step:08d}"
        gate = json.loads(wait_for(gate_path / "summary.json").read_text())
        reference = json.loads((gate_path / f"deals-{i}.json").read_text())
        if (
            gate["league"] != league_path
            or schedule(rows) != schedule(reference)
            or gate["by_seed"][str(200 + i)]["probes"]["slot"] != probes["slot"]
        ):
            raise ValueError("mismatched fixed-slot control")
        for row, ref in zip(rows, reference, strict=True):
            row["arms"]["single"] = ref["arms"]["single"]
    for name, stats in result.items():
        for r, (score, _) in zip(rows, stats["outcomes"], strict=True):
            n = r["players"]
            r["arms"][name] = {"place": n - round((n - 1) * score)}
    return rows, probes


def evaluate(root, mode, step, workers=1):
    source = root / "dalmuti-decoder" / f"paired-{step:08d}"
    info = json.loads(wait_for(source / "summary.json").read_text())
    if info["training_deals_per_seed"] != 10 * step:
        raise ValueError("wrong evaluation step")
    folder, _, baseline = RUNS[mode]
    dest = root / folder / f"{mode}-eval-{step:08d}"
    dest.mkdir(exist_ok=True)
    all_rows, seeds = [], {}
    with ProcessPoolExecutor(max_workers=workers) as executor:
        jobs = [
            executor.submit(evaluate_seed, root, mode, step, i, info["league"])
            for i in (1, 2, 3)
        ]
        for i, job in enumerate(jobs, 1):
            rows, probes = job.result()
            save(dest / f"deals-{i}.json", rows)
            seeds[200 + i] = {"probes": probes, **standings(rows)}
            all_rows.extend(rows)
    if schedule(all_rows) != schedule(paired_rows(source)):
        raise ValueError("unmatched deal schedule")
    report = {
        "training_deals_per_seed": 10 * step,
        "league": info["league"],
        "all": standings(all_rows),
        "by_seed": seeds,
    }
    if mode == "context":
        for arm in ("single_mean", "single_donor", "dynamic_mean"):
            base = "single" if arm.startswith("single") else "decoder"
            report[f"{arm}_minus_{base}"] = compare(all_rows, arm, base)
    else:
        report[f"{mode}_minus_{baseline}"] = compare(all_rows, mode, baseline)
    if mode == "film":
        report["film_minus_neutral"] = compare(all_rows, "film", "neutral")
    if mode == "gate":
        report["single_minus_decoder"] = compare(all_rows, "single", "decoder")
    if mode == "table":
        report["constant_minus_decoder"] = compare(all_rows, "constant", "decoder")
    save(dest / "summary.json", report)
    print(dest, report["all"], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=tuple(RUNS))
    p.add_argument("--workers", type=int, choices=(1, 2, 3), default=1)
    p.add_argument("steps", type=int, nargs="+")
    p.add_argument("--root", type=Path, default=Path("runs"))
    args = p.parse_args()
    torch.set_num_threads(1)
    for step in args.steps:
        evaluate(args.root, args.mode, step, args.workers)
