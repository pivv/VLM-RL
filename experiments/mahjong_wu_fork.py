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
from experiments.mahjong_wu_adam import _moments, upgrade_draw_prices
from experiments.mahjong_wu_args import PRIVATE_OPTIONS
from experiments.run_storage import digest, write_json
from vlm_rl.envs.mahjong import calculated_hand as calc
from vlm_rl.envs.mahjong import placement, wu_latent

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


def _restore_prob_columns(model, key, value, target):
    out = value.new_zeros(target.shape)
    if key == "actions.outcomes.belief.weight":
        # The first three latent columns have been folded into extra. All
        # five predictor-dependent fields start with zero weights and moments.
        out[:, 5:] = value[:, 3:]
        return out
    columns = wu_latent.columns(model, key.removesuffix(".weight"), target.size(1))
    out[:, columns] = value
    return out


def convert(saved, out, *, actor_placement=True, public_latent=False, hybrid=False):
    before = saved["config"]
    public = before.get("public_interaction", False)
    if (
        before.get("wu_lr") != "ftt"
        or before.get("league_size")
        or not before.get("placement_outcomes")
        or not (public or before.get("pair_hands"))
        or (before.get("public_latent") and not hybrid)
        or before.get("public_hybrid")
        or (public_latent and not public)
        or (
            hybrid
            and not (public and before.get("actor_placement") and actor_placement)
        )
        or (before.get("actor_placement") and not (public_latent or hybrid))
        or (public and not actor_placement)
    ):
        raise ValueError(
            "expected an FTT prob or latent checkpoint with Actor ranks for --hybrid"
            if hybrid
            else "expected an FTT interaction checkpoint for --public-latent"
            if public_latent
            else "expected an FTT placement checkpoint with the old rank inputs"
        )
    cfg = {k: v for k, v in before.items() if k not in PRIVATE_OPTIONS}
    cfg.update(public_interaction=True, out=str(out))
    new_head = actor_placement and not before.get("actor_placement")
    if public_latent or hybrid:
        cfg["public_latent"] = True
    if hybrid:
        cfg["public_hybrid"] = True
    if actor_placement:
        cfg["actor_placement"] = True
        if new_head:
            cfg["all_seat_ranks"] = True
            cfg["joint_ranks"] = True
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(before.get("seed", 1222))
        old = policy_from_config(before)
        old.load_state_dict(saved["policy"], strict=True)
        model = policy_from_config(cfg)

    # Adam uses positional indices. Keep histories by parameter name even
    # when removing a whole branch changes the order of the later modules.
    if public:
        # Keep the archived parent and any sibling control byte-for-byte intact.
        saved["policy"] = dict(saved["policy"])
        saved["optimizer"] = dict(
            saved["optimizer"], state=dict(saved["optimizer"]["state"])
        )
        upgrade_draw_prices(old, saved)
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
    if new_head:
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
    added = ADDED
    if hybrid:
        if before.get("public_latent"):
            added = wu_latent.DROPPED
            # DrawBelief.oracle in the latent Actor and OutcomeReader.extra
            # both use hit_within on the same visible improving copies. Keep
            # their summed contribution and extra's existing Adam history.
            # Hybrid belief instead uses opponent-adjusted draw probabilities.
            extra = weights["actions.outcomes.extra.weight"].clone()
            extra[:, -3:] += weights["actions.outcomes.belief.weight"][:, :3]
            weights["actions.outcomes.extra.weight"] = extra
            for name in wu_latent.INPUTS:
                key = name + ".weight"
                weights[key] = _restore_prob_columns(model, key, weights[key], new[key])
                if key in moments:
                    moments[key] = {
                        k: _restore_prob_columns(model, key, v, new[key])
                        if k in ("exp_avg", "exp_avg_sq", "max_exp_avg_sq")
                        else v
                        for k, v in moments[key].items()
                    }
        else:
            added = ("actor_latent.",)
        for key in new.keys() - weights.keys():
            if not key.startswith(added):
                raise ValueError(f"unexpected new hybrid parameter {key}")
            # Only the first projection of each new input starts at zero.
            # A second zero projection in series would block both gradients.
            if key == "actor_table.prediction.weight":
                torch.nn.init.eye_(new[key])
            else:
                new[key].zero_()
    elif public_latent:
        removed += wu_latent.DROPPED
        added += ("actor_latent.",)
        for name in wu_latent.INPUTS:
            key = name + ".weight"
            weights[key] = wu_latent.trim(model, key, weights[key])
            if key in moments:
                moments[key] = {
                    k: wu_latent.trim(model, key, v)
                    if k in ("exp_avg", "exp_avg_sq", "max_exp_avg_sq")
                    else v
                    for k, v in moments[key].items()
                    # The release columns appended by the first fork are gone.
                    if not (key == "actor_passage.weight" and k == "settlement_clock")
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
    if not public:
        for key in new:
            if key.endswith(".draw_encoder.switch.weight") and key in weights:
                prefix[key] = weights[key].size(1)
    for key, target in new.items():
        if new_head and key.startswith("placement_head."):
            # The old head read a different space, including the win quotes.
            # Do not inherit even the shape-compatible parameters or clocks.
            moments.pop(key, None)
            continue
        if key not in weights:
            if not key.startswith(added):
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


def _committed(source, origin=None):
    if origin is None:
        manifest = review.latest(source)
    else:
        step = origin["step"]
        manifest = source / f"commit-{step:04}.json"
        if not manifest.is_file() or not (source / f"recovery-{step:04}.pt").is_file():
            raise ValueError(
                f"대조군에 필요한 원본 {step}회 학습 저장본 없음  {source}"
            )
    if not manifest or not (source / "fleet").exists():
        raise ValueError("no committed WU fleet checkpoint")
    pointer = review.read(manifest)
    if origin is not None and pointer["sha256"] != origin["sha256"]:
        raise ValueError(f"대조군 원본 {origin['step']}회 SHA-256 불일치  {source}")
    step = pointer["step"]
    if pointer["file"] != f"recovery-{step:04}.pt" or int(manifest.stem[7:]) != step:
        raise ValueError("invalid recovery pointer")
    path = source / pointer["file"]
    if digest(path) != pointer["sha256"]:
        raise ValueError("recovery digest mismatch")
    saved = torch.load(path, map_location="cpu", weights_only=True)
    if saved["iteration"] != step:
        raise ValueError("invalid recovery step")
    return pointer, saved


def _probability_control(saved, out):
    # Both arms use the same auxiliary rank head, even for legacy sources.
    cfg = saved["config"]
    if not cfg.get("public_interaction") or cfg.get("public_latent"):
        raise ValueError("expected a probability-input interaction checkpoint")
    if cfg.get("actor_placement"):
        saved["config"] = dict(cfg, out=str(out))
    else:
        convert(saved, out)


def _freeze_placement(source, target):
    pointer, saved = _committed(source)
    cfg = saved["config"]
    if not cfg.get("placement_outcomes") or cfg.get("public_interaction"):
        raise ValueError("--placement requires a pre-interaction placement run")
    torch.save({k: saved[k] for k in ("config", "policy")}, target)
    return {"source": str(source), "step": pointer["step"], "sha256": digest(target)}


def _write_branch(stage, out, run, pointer, saved):
    if "out" in run:
        run["out"] = str(out)
    write_json(stage / "run.json", run)
    write_json(stage / "config.json", saved["config"])
    (stage / "fleet").touch()
    checkpoint = stage / pointer["file"]
    torch.save(saved, checkpoint)
    write_json(
        stage / f"commit-{pointer['step']:04}.json",
        dict(pointer, sha256=digest(checkpoint)),
    )


def fork(
    source: Path | None,
    out: Path,
    *,
    actor_placement=True,
    public_latent=False,
    hybrid=False,
    placement_source=None,
    control_out=None,
    control_for=None,
    train_observer=None,
    repeat_step=None,
):
    if hybrid and (
        public_latent
        or control_for
        or control_out
        or train_observer
        or not actor_placement
    ):
        raise ValueError("use --hybrid with --from and a fresh --out")
    if train_observer is not None and (not public_latent or control_for is not None):
        raise ValueError("fine-tuning requires a latent source run")
    origin = None
    if control_for is not None:
        if (
            source is not None
            or public_latent
            or not actor_placement
            or placement_source is not None
            or control_out is not None
        ):
            raise ValueError("use --control-for with --out only")
        latent = review.read(control_for / "run.json")
        origin = latent.get("fork")
        if not (
            latent.get("public_latent")
            and not latent.get("public_hybrid")
            and latent.get("public_interaction")
            and latent.get("actor_placement")
            and origin
            and {"source", "step", "sha256"} <= origin.keys()
        ):
            raise ValueError("--control-for requires an existing latent fork")
        if out.resolve().is_relative_to(control_for.resolve()):
            raise ValueError("use a new output directory outside the latent run")
        source = Path(origin["source"])
    if source is None:
        raise ValueError("expected --from or --control-for")
    if public_latent and not actor_placement:
        raise ValueError("--public-latent requires --actor-placement")
    if control_out is not None and (
        not public_latent
        or control_out.parent.resolve() != out.parent.resolve()
        or control_out.resolve() == out.resolve()
    ):
        raise ValueError(
            "--control-out requires --public-latent and a distinct sibling directory"
        )
    for dst in (out, control_out):
        if dst is None:
            continue
        review.name(dst.name)
        if (
            dst.exists()
            or dst.is_symlink()
            or dst.resolve().is_relative_to(source.resolve())
        ):
            raise ValueError("use a new output directory outside the source run")
    checkpoint = origin
    if repeat_step is not None:
        if repeat_step < 1 or any(
            (
                hybrid,
                public_latent,
                train_observer,
                control_out,
                control_for,
                placement_source,
            )
        ):
            raise ValueError(
                "--repeat-step requires --from, a positive step and a fresh --out"
            )
        manifest = source / f"commit-{repeat_step:04}.json"
        if not manifest.is_file():
            raise ValueError(
                f"복구 저장본 없음  {manifest}  평가용 모델만으로는 대조군을 만들 수 없습니다"
            )
        checkpoint = {"step": repeat_step, "sha256": review.read(manifest)["sha256"]}
    pointer, saved = _committed(source, checkpoint)
    step = pointer["step"]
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
        # convert replaces config, policy and optimizer without mutating their
        # source tensors. Both branches use this same committed snapshot.
        control = saved.copy() if control_out is not None else None
        original = {k: saved[k] for k in ("config", "policy")}
        if train_observer is not None:
            cfg = saved["config"]
            if not (
                cfg.get("public_latent")
                and cfg.get("public_interaction")
                and cfg.get("actor_placement")
                and cfg.get("wu_lr") == "ftt"
                and not cfg.get("league_size")
            ):
                raise ValueError("천봉 추가 학습에는 WU FTT latent 저장본이 필요합니다")
            run["wu_predictor_lr_factor"] = 0.0
            saved["config"] = dict(cfg, out=str(out), wu_predictor_lr_factor=0.0)
            if control is not None:
                control["config"] = dict(saved["config"], out=str(control_out))
        elif repeat_step is not None:
            cfg = saved["config"]
            if not cfg.get("public_interaction") or cfg.get("league_size"):
                raise ValueError(
                    "--repeat-step needs a public interaction checkpoint without a league"
                )
            saved["config"] = dict(cfg, out=str(out))
            public_latent = cfg.get("public_latent", False)
            actor_placement = cfg.get("actor_placement", False)
        elif origin is not None:
            _probability_control(saved, out)
        else:
            convert(
                saved,
                out,
                actor_placement=actor_placement,
                public_latent=public_latent,
                hybrid=hybrid,
            )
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
        parent = run.get("fork")
        run.update(dict.fromkeys(PRIVATE_OPTIONS, False))
        run.update(
            public_interaction=True,
            actor_placement=actor_placement,
            all_seat_ranks=saved["config"].get("all_seat_ranks", False),
            joint_ranks=saved["config"].get("joint_ranks", False),
            public_latent=public_latent or hybrid,
            public_hybrid=saved["config"].get("public_hybrid", False),
            fork=origin
            or {"step": step, "source": str(source), "sha256": pointer["sha256"]},
        )
        if origin is None and parent:
            run["fork"]["parent"] = parent
        if hybrid:
            run["fork"]["input"] = (
                "latent" if original["config"].get("public_latent") else "prob"
            )
        if repeat_step is not None:
            run["fork"]["repeat"] = True
        reference = (
            parent
            if train_observer is not None or hybrid or repeat_step is not None
            else origin
        )
        if reference and "placement" in reference and placement_source is None:
            run["fork"]["placement"] = reference["placement"]
            target = models / "placement.pt"
            shutil.copyfile((control_for or source) / "models" / "placement.pt", target)
            if digest(target) != reference["placement"]["sha256"]:
                raise ValueError("고정 placement SHA-256 불일치")
        if placement_source is not None:
            run["fork"]["placement"] = _freeze_placement(
                placement_source, models / "placement.pt"
            )
        options = (control_for or source) / "arena-options.json"
        if options.exists():
            shutil.copyfile(options, stage / "arena-options.json")
        if train_observer is not None:
            # Finish copying all rotating source files before starting a long fit.
            # The callback replaces policy and Adam state without mutating the control.
            report = train_observer(saved)
            report["source"] = {"step": step, "sha256": pointer["sha256"]}
            write_json(stage / "tenhou.json", report)
            run["fork"]["tenhou"] = dict(trained=True, **report["training"])
        if control is not None:
            if train_observer is None:
                _probability_control(control, control_out)
                other_run = dict(run, public_latent=False)
            else:
                other_run = dict(run, fork=dict(run["fork"], tenhou={"trained": False}))
            other = Path(temp) / control_out.name
            shutil.copytree(stage, other)
            _write_branch(other, control_out, other_run, pointer, control)
        _write_branch(stage, out, run, pointer, saved)
        if control is not None:
            other.rename(control_out)
        stage.rename(out)
    if train_observer is not None:
        print(f"공개 예측기 고정  천봉 추가 학습 {out}  원본 {pointer['sha256'][:12]}")
        if control is not None:
            print(f"공개 예측기 고정  자기대국 대조군 {control_out}")
    elif control_for is not None or control_out is not None:
        print(
            f"확률 입력 대조군  {control_out or out}  공통 원본 {pointer['sha256'][:12]}  순위 보조 양쪽 동일"
        )
    if hybrid:
        print(
            f"Actor {run['fork']['input']} → prob + latent  새 입력의 초기 기여 0  기존 학습 이력 유지"
        )
    if baseline := run["fork"].get("placement"):
        print(
            f"아레나 고정 상대 placement  {baseline['source']}  저장 {baseline['step']}회  {baseline['sha256'][:12]}"
        )
    print(f"공개 예측으로 분기  {source}  저장 {step}회 → {out}  다음 {step + 1}회")
