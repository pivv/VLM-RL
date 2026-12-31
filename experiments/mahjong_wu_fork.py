"""Fork one committed WU placement checkpoint without changing its source."""

import hashlib
import json
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory

import torch

from experiments import mahjong_grp, mahjong_replay_pages
from experiments import mahjong_wu_review as review
from experiments.mahjong_mixed import policy_from_config
from experiments.mahjong_wu_adam import _moments
from experiments.mahjong_wu_args import PRIVATE_OPTIONS
from experiments.run_storage import digest, write_json
from vlm_rl.envs.mahjong import calculated_hand as calc
from vlm_rl.envs.mahjong import placement

REMOVED = (
    "actor_style.",
    "actor_matchup.",
    "actor_outcomes.",
    "actor_outcome_seats.",
    "opponents.responses.",
    "opponents.tiles.matchup.",
    "opponents.tiles.pair_input.",
)
ADDED = ("actor_interaction.", "opponents.tiles.interaction.")


def without_rank_predictions(tensor):
    # Keep the deterministic nine win-quote fields and every column after
    # the learned final-rank probabilities, moments and settled ranks.
    start = calc.INPUTS + placement.WIDTH
    stop = calc.INPUTS + placement.FEATURES + 4
    return torch.cat((tensor[:, :start], tensor[:, stop:]), dim=1)


def convert(saved, out, *, actor_placement=True):
    before = saved["config"]
    public = before.get("public_interaction", False)
    if (
        before.get("wu_lr") != "ftt"
        or before.get("league_size")
        or not before.get("placement_outcomes")
        or not (public or before.get("pair_hands"))
        or before.get("actor_placement")
        or (public and not actor_placement)
    ):
        raise ValueError(
            "expected an FTT placement checkpoint with the old rank inputs"
        )
    cfg = {k: v for k, v in before.items() if k not in PRIVATE_OPTIONS}
    cfg.update(public_interaction=True, out=str(out))
    if actor_placement:
        cfg["actor_placement"] = True
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(before.get("seed", 1222))
        old = policy_from_config(before)
        old.load_state_dict(saved["policy"], strict=True)
        model = policy_from_config(cfg)

    # Adam uses positional indices. Keep histories by parameter name even
    # when removing a whole branch changes the order of the later modules.
    optimizer = saved["optimizer"]
    (group,) = optimizer["param_groups"]
    ids = dict(zip(dict(old.named_parameters()), group["params"], strict=True))
    moments = {
        name: optimizer["state"][i]
        for name, i in ids.items()
        if i in optimizer["state"]
    }
    weights = old.state_dict()
    new = model.state_dict()
    removed = REMOVED
    if actor_placement:
        removed += ("placement_state.", "placement_option.")
        key = "actor_decoder.forecast.project.weight"
        weights[key] = without_rank_predictions(weights[key])
        if key in moments:
            moments[key] = {
                k: without_rank_predictions(v)
                if k in ("exp_avg", "exp_avg_sq", "max_exp_avg_sq")
                else v
                for k, v in moments[key].items()
            }
    if any(not k.startswith(removed) for k in weights.keys() - new.keys()):
        raise ValueError("unexpected parameter removal")
    prefix = {}
    if not public:
        # The last legacy seat field is a deterministic one-draw estimate.
        # Preserve it as the first column of the shared four-seat projection.
        weights["actor_interaction.weight"] = weights["actor_style.weight"][:, -1:]
        if state := moments.get("actor_style.weight"):
            moments["actor_interaction.weight"] = {
                k: v if k == "step" else v[:, -1:] for k, v in state.items()
            }
        prefix = {
            "actor_interaction.weight": 1,
            "actor_passage.weight": weights["actor_passage.weight"].size(1),
            "placement_option.weight": calc.placement_width(0),
        }
    for key, target in new.items():
        if actor_placement and key.startswith("placement_head."):
            # The old head read a different space, including the win quotes.
            # Do not inherit even the shape-compatible parameters or clocks.
            moments.pop(key, None)
            continue
        if key not in weights:
            if not key.startswith(ADDED):
                raise ValueError(f"unexpected new parameter {key}")
            continue
        value = weights[key]
        if key in prefix:
            # Only the former personal outcome columns are discarded. Fresh
            # public probabilities and release fields start with zero influence.
            n = prefix[key]
            target.zero_()
            target[:, :n].copy_(value[:, :n])
            if key in moments:
                state = moments[key]
                if "settlement_clock" in state:
                    raise ValueError(f"unexpected split optimizer clock on {key}")
                left = {k: v if k == "step" else v[:, :n] for k, v in state.items()}
                moments[key] = _moments(value[:, :n], target[:, n:], left, {})
        else:
            if value.shape != target.shape:
                raise ValueError(f"unexpected shape change in {key}")
            new[key] = value
    model.load_state_dict(new, strict=True)
    names = list(dict(model.named_parameters()))
    saved.update(
        config=cfg,
        policy=new,
        optimizer={
            "state": {i: moments[k] for i, k in enumerate(names) if k in moments},
            "param_groups": [dict(group, params=list(range(len(names))))],
        },
    )


def fork(source: Path, out: Path, *, actor_placement=True):
    review.name(out.name)
    if (
        out.exists()
        or out.is_symlink()
        or out.resolve().is_relative_to(source.resolve())
    ):
        raise ValueError("use a new output directory outside the source run")
    manifest = review.latest(source)
    if not manifest or not (source / "fleet").exists():
        raise ValueError("no committed WU fleet checkpoint")
    pointer = review.read(manifest)
    step = pointer["step"]
    if pointer["file"] != f"recovery-{step:04}.pt" or int(manifest.stem[7:]) != step:
        raise ValueError("invalid recovery pointer")
    path = source / pointer["file"]
    if digest(path) != pointer["sha256"]:
        raise ValueError("recovery digest mismatch")
    saved = torch.load(path, map_location="cpu", weights_only=True)
    if saved["iteration"] != step:
        raise ValueError("invalid recovery step")
    run = review.read(source / "run.json")
    if bool(run.get("public_interaction")) != bool(
        saved["config"].get("public_interaction")
    ):
        raise ValueError("public predictor settings disagree with checkpoint")
    out.parent.mkdir(exist_ok=True, parents=True)
    with TemporaryDirectory(dir=out.parent) as temp:
        stage = Path(temp) / out.name
        models = stage / "models"
        models.mkdir(parents=True)
        original = {k: saved[k] for k in ("config", "policy")}
        convert(saved, out, actor_placement=actor_placement)
        torch.save(original, models / "fork-original.pt")
        for i, name in review.snapshots(original["config"]).items():
            if (
                i <= step
                and name != "model.pt"
                and (source / "models" / name).is_file()
            ):
                shutil.copyfile(source / "models" / name, models / name)
        active = saved.get("self_grp", {}).get("active")
        if active:
            data = saved["grp_file"]
            if (
                Path(active["file"]).name != active["file"]
                or hashlib.sha256(data).hexdigest() != active["sha256"]
            ):
                raise ValueError("invalid committed GRP")
            (stage / active["file"]).write_bytes(data)
            mahjong_grp.archive(stage, data)
        for page in mahjong_replay_pages.files(saved.get("aux_replay", {}), source):
            (stage / "replay").mkdir(exist_ok=True)
            shutil.copyfile(page, stage / "replay" / page.name)
        with (
            (source / "metrics.jsonl").open("rb") as rows,
            (stage / "metrics.jsonl").open("wb") as history,
        ):
            for i in range(1, step + 1):
                line = rows.readline()
                if not line.endswith(b"\n") or json.loads(line)["iteration"] != i:
                    raise ValueError(f"missing committed metric {i}")
                history.write(line)
        run.update(dict.fromkeys(PRIVATE_OPTIONS, False))
        run.update(
            public_interaction=True,
            actor_placement=actor_placement,
            fork={"step": step, "source": str(source), "sha256": pointer["sha256"]},
        )
        if "out" in run:
            run["out"] = str(out)
        if (source / "arena-options.json").exists():
            shutil.copyfile(source / "arena-options.json", stage / "arena-options.json")
        write_json(stage / "run.json", run)
        write_json(stage / "config.json", saved["config"])
        (stage / "fleet").touch()
        checkpoint = stage / path.name
        torch.save(saved, checkpoint)
        write_json(stage / manifest.name, dict(pointer, sha256=digest(checkpoint)))
        stage.rename(out)
    print(f"공개 예측으로 분기  {source}  저장 {step}회 → {out}  다음 {step + 1}회")
