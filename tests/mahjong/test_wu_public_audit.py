from collections import Counter, defaultdict

import numpy as np
import pytest
import torch

from experiments import mahjong_wu_analysis as analysis
from experiments import mahjong_wu_public_audit as public
from experiments.mahjong_pairs import play_match
from experiments.mahjong_wu_diagnostics import Predictions
from play.mahjong.table import Table
from vlm_rl.envs.mahjong import wu_link

from .test_wu_responses import READY, build_policy, deal


@torch.inference_mode()
def test_hybrid_removal_includes_previews_and_restores_baseline():
    model = build_policy(
        "--public-interaction",
        "--actor-placement",
        "--public-latent",
        "--public-hybrid",
    )
    views = [deal(READY, [31]).observation]
    normal = model.action_logits(views).float()
    stripped = public.stripped(model)
    codes = set()
    for key in public.VARIANTS:
        with public.masked(model, stripped, key) as actor:
            scores = actor.action_logits(views).float()
        assert scores.shape == normal.shape
        assert (
            not model.actor_latent._forward_hooks
            and not stripped.actor_latent._forward_hooks
        )
        group = defaultdict(Counter)
        public.compare(
            group, views[0], 0, normal[0], scores[0], model, np.zeros((4, 205))
        )
        assert group["전체"]["n"] == group["리치 기회"]["n"] == 1
        codes.add(group["전체"]["tv"])
    assert len(codes) == 3 and min(codes) > 0
    torch.testing.assert_close(model.action_logits(views), normal)


def test_public_targets_cover_forced_future_moves_and_external_rivals(capsys):
    moves = []
    match = play_match(
        Table((), 22, 169), 22, 0, [], lambda *args: (0, []), moves.append
    )
    data = {"match": match, "moves": moves}
    views, indices, links, rivals = public.observations(
        data, [True, False, False, False], True
    )
    assert len(views) >= len(indices) > 10
    assert not rivals[:, 0].any() and rivals[:, 1:].all()
    logits = torch.zeros(len(links), 4, 5, 69)
    stats = Predictions()
    public.measure(stats, logits, links, rivals)
    result = stats.report()
    n = int((links[:, wu_link.INTERACTION] >= 0).sum())
    assert result["release"]["n"] == n * 3 * 34
    assert result["draw"]["n"] == result["hit"]["n"] == result["wu_hit"]["n"] == n * 3
    assert result["other_hit"]["n"] == n * 6
    assert result["draw"]["brier"] == pytest.approx(0.25)
    analysis.public_results(
        [{"opponent": "epsilon", "step": 12, "public": {"response": result}}],
        "response",
        True,
    )
    text = capsys.readouterr().out
    assert "상대→WU" in text and "WU→상대" in text and "상대→상대" in text


@torch.inference_mode()
def test_public_audit_uses_archived_readings_for_all_interventions(tmp_path):
    from experiments import mahjong_wu_audit as audit
    from experiments.run_storage import digest, write_json
    from vlm_rl.envs.mahjong import wt_batch

    moves = []
    match = play_match(
        Table((), 44, 169), 44, 0, [], lambda *args: (0, []), moves.append
    )
    data = {"match": dict(match, focal=0), "moves": moves}
    game = tmp_path / "44-ppo.json"
    archive = tmp_path / "44-ppo.npz"
    write_json(game, data)
    identity = {"seed": 44, "focal": 0, "side": "ppo", "opponent": "previous"}
    model = build_policy(
        "--public-interaction",
        "--actor-placement",
        "--public-latent",
        "--public-hybrid",
    )
    views, *_ = public.observations(data, [True, False, False, False], True)
    with wt_batch.feature_backend("cpu"):
        readings = audit.predict(model, list(views.values()), 32)
        audit.pack(
            archive,
            meta=audit.encoded(dict(identity, game_sha256=digest(game))),
            positions=audit.encoded([{"wu": True, "move": i} for i in views]),
            labels=np.zeros((len(views), 4, 205)),
            **{
                "wait.interaction": readings["wait.interaction"],
                "actor": readings["actor"],
            },
        )
        jobs = [(game, archive, identity, None)]
        report = public.evaluate(jobs, model, 32)
        assert set(report["inputs"]) == set(public.VARIANTS)
        assert all(g["전체"]["n"] == len(views) for g in report["inputs"].values())
        assert public.evaluate(jobs, None, 32)["response"] == report["response"]


def test_pair_results_load_terminal_rank_and_dan_from_separate_runs(tmp_path, capsys):
    from experiments.mahjong_wu_pair_audit import summarize
    from experiments.run_storage import write_json

    from .test_wu_pair_audit import row

    stats = summarize([row(0), row(1)])
    assert stats["dan"]["delta"] == -90
    cfg = {
        "step": 389,
        "opponent": "self",
        "variant": "latent",
        "start": 100,
        "device": "cpu",
    }
    folder = tmp_path / "pair-audit/0389-hash/self"
    folder.mkdir(parents=True)
    write_json(folder / "100-cpu-no-latent.json", {"config": cfg, "summary": stats})
    analysis.pair_results(tmp_path, last=1, opponent=None)
    text = capsys.readouterr().out
    assert "self@389 latent" in text and "-90.00" in text and "+2.000" in text


@torch.inference_mode()
def test_hybrid_pair_probe_keeps_other_seats_intact():
    from experiments import mahjong_wu_pair_audit as audit
    from experiments.mahjong_riichi_drills import wait_table
    from vlm_rl.envs.mahjong import wt_batch, wu_table, wu_wall

    model = build_policy(
        "--public-interaction",
        "--actor-placement",
        "--public-latent",
        "--public-hybrid",
    )
    no_prob = public.stripped(model)
    tables = [wu_table.Lane.from_table(wait_table(74952, 169, 74950, 2)[0])]
    jobs = [(0, "wu")]
    with wt_batch.feature_backend("cpu"):
        walls = wu_wall.WallPool()
        walls.reset(tables)
        wu_table.Engine(tables, walls)
        clean = audit.batch.decisions(model, tables)
        for key in (*public.VARIANTS, *audit.LOOKAHEAD):
            probe = audit.Probe(key, no_prob)
            assert probe.normal(model, tables, jobs) == clean
            assert probe.counts[jobs[0]]["offers"] == 1
            assert audit.batch.decisions(model, tables) == clean


@torch.inference_mode()
def test_discard_and_draw_interventions_are_independent():
    from contextlib import ExitStack

    from experiments import mahjong_wu_pair_audit as audit
    from vlm_rl.envs.mahjong import calculated_hand as calc

    model = build_policy(
        "--public-interaction",
        "--actor-placement",
        "--public-latent",
        "--public-hybrid",
        "--detailed-routes",
    )
    views = [deal(READY, [31]).observation]

    def inspect(key=None):
        quotes, shapes, plans, widths = [], [], [], []
        with ExitStack() as stack:
            if key:
                stack.enter_context(audit.mask_lookahead(model, key))
            stack.enter_context(
                model.actor_decoder.forecast.register_forward_pre_hook(
                    lambda m, args: quotes.append((args[0].clone(), args[3].clone()))
                )
            )
            stack.enter_context(
                model.shape_projection.register_forward_hook(
                    lambda m, args, out: shapes.append(out.clone())
                )
            )
            stack.enter_context(
                model.actions.route_widths.register_forward_hook(
                    lambda m, args, out: widths.append(out.clone())
                )
            )
            stack.enter_context(
                model.actions.draw_encoder.register_forward_pre_hook(
                    lambda m, args: plans.append(args[1].clone())
                )
            )
            scores = model.action_logits(views)
        assert quotes and shapes and plans and widths
        return scores, quotes[0], shapes[0], plans[0], widths[0]

    normal, (values, choices), shape, plans, widths = inspect()
    cut = choices[..., 0] == 1
    assert cut.any() and (choices[cut][:, 1] == 1).any()
    assert values[cut][..., : calc.QUOTE_END].any() and shape.any()
    for key in audit.LOOKAHEAD:
        scores, (facts, legal), tiles, draws, routes = inspect(key)
        torch.testing.assert_close(legal, choices)
        torch.testing.assert_close(
            facts[..., calc.EXPOSURE], values[..., calc.EXPOSURE]
        )
        torch.testing.assert_close(facts[~cut], values[~cut])
        if key == "draw":
            torch.testing.assert_close(facts, values)
            torch.testing.assert_close(tiles, shape)
            torch.testing.assert_close(routes, widths)
        else:
            torch.testing.assert_close(facts[..., 11:16], values[..., 11:16])
            assert not facts[cut][..., 0].any()
            assert not facts[cut][..., 4:11].any()
            assert not facts[cut][..., 16 : calc.EXPOSURE.start].any()
            assert not facts[cut][..., calc.EXPOSURE.stop :].any()
            assert not tiles.any() and not routes[cut].any()
        if key == "hand":
            torch.testing.assert_close(draws, plans)
        else:
            assert not draws[..., :3].any() and not torch.equal(draws, plans)
            torch.testing.assert_close(draws[..., 3] & 1, plans[..., 3] & 1)
        assert torch.isfinite(scores[torch.isfinite(normal)]).all()
        torch.testing.assert_close(model.action_logits(views), normal)


def test_backfill_upgrades_legacy_reports_once(tmp_path, monkeypatch):
    from types import SimpleNamespace

    from experiments import mahjong_wu_backfill as backfill
    from experiments import mahjong_wu_placement as placement
    from experiments import mahjong_wu_trio as trio
    from experiments.run_storage import write_json

    args = SimpleNamespace(out=tmp_path, batch=4, refresh=False)
    ckpt = SimpleNamespace(grps={123: ("judge", "grp.pt")})
    game = {"step": 123, "opponent": "epsilon", "forecast_key": "source"}
    folder = backfill.report.forecast_folder(tmp_path, game)
    folder.mkdir(parents=True)
    run = {"public_interaction": True}
    write_json(tmp_path / "run.json", run)
    ranks = {"groups": {"전체": {"baseline": {"GRP": {}}, "hand_end": {"top1": 0.72}}}}
    row = {
        **game,
        "version": analysis.VERSION,
        "source": "source",
        "sections": {},
        "placement": ranks,
        "audit": {"scores": {}},
        "missing": [],
    }
    write_json(folder / "analysis.json", row)
    assert not trio.ready(tmp_path, game, False, True)
    archive = tmp_path / "game.npz"
    archive.touch()
    jobs = [(None, archive, {}, None)]
    calls = []

    def read(*args):
        calls.append(1)
        return SimpleNamespace(), jobs, None, None

    monkeypatch.setattr(backfill, "paired_jobs", read)
    monkeypatch.setattr(
        placement,
        "evaluate",
        lambda *a, **kw: {
            "epsilon": {
                "groups": {
                    "전체": {
                        "baseline": {"GRP": {}},
                        "hand_end": {"top1": 0.72, "current_top1": 0.68},
                    }
                },
                "boundaries": {"after": {}, "post_rank_top1": 0.53},
            }
        },
    )
    monkeypatch.setattr(placement, "display", lambda r: print("rank"))
    monkeypatch.setattr(
        public, "evaluate", lambda jobs, model, batch: {"response": {}, "inputs": {}}
    )
    assert backfill.rebuild(args, game, {}, ckpt)
    assert trio.ready(tmp_path, game, False, True)
    assert backfill.rebuild(args, game, {}, ckpt)
    assert calls == [1]

    # A rotated GRP cannot prevent computing the rank-persistence baseline.
    row["public"] = {}
    row["placement"]["boundaries"] = {"after": {"top1": 0.55}}
    write_json(folder / "analysis.json", row)
    ckpt.grps[123] = (None, "당시 GRP 없음")
    assert not backfill.rebuild(args, game, {}, ckpt)
    kept = analysis.cached(tmp_path, game)["placement"]
    assert kept["groups"]["전체"]["hand_end"]["current_top1"] == 0.68
    assert kept["boundaries"]["after"]["top1"] == 0.55
    assert not trio.ready(tmp_path, game, False, True)
