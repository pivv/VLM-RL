import json
from dataclasses import replace

import numpy as np
import pytest
import torch

from experiments import mahjong_recipe as recipe
from experiments.mahjong_aux_replay import AuxiliaryReplay
from experiments.mahjong_decisions import direct_effects
from experiments.mahjong_ppo import minibatch_update, play
from vlm_rl.envs.mahjong import hand_forecast as hf
from vlm_rl.envs.mahjong.env import PublicMove
from vlm_rl.envs.mahjong.policy import MahjongPolicy

from .test_open_yaku import pon_offer
from .test_recipe import config
from .test_riichi_kan import READY, after_riichi, deal


def model(name="forecast", **kwargs):
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(1222)
        return MahjongPolicy(
            16,
            3,
            architecture="public_players_" + name,
            hand_shape=True,
            opponent_aux=True,
            call_aux=True,
            structured_aux=True,
            opponent_history=True,
            opponent_points=True,
            action_tokens=True,
            yaku_features=True,
            **kwargs,
        )


def views():
    return [
        deal(READY, [33]).observation,
        pon_offer(31).observation,
        after_riichi(20).observation,
    ]


def test_no_strategy_slot_and_initial_actor_critic_match_control():
    for name in ("direct", "forecast"):
        recipe = config("public_players_" + name)
        assert not recipe.get("strategy_slots") and not recipe.get("gate_balance")
        with pytest.raises(ValueError, match="strategy slots"):
            model(name, strategy_slots=1)
    baseline, p = model("direct"), model()
    assert p.actor_decoder.gate is None and not hasattr(p.actor_decoder, "slots")
    obs = views()
    x = p._inputs(obs)
    with pytest.raises(ValueError, match="strategy gate"):
        p(x, return_gate=True)
    with pytest.raises(ValueError, match="immediate"):
        p._inputs([baseline.encode(obs[0])])
    logits, value, pred = p(x, forecast_predictions=True)
    torch.testing.assert_close((logits, value), baseline(baseline._inputs(obs)))
    assert pred.features.shape == (*logits.shape, 59)
    assert pred.players.discards.shape == (3, 3, 35)
    assert pred.players.times.shape == (3, 3, 6)
    assert not pred.features.requires_grad and not pred.players.times.requires_grad
    assert not pred.active[2, 1]  # tsumo already decided by the rules
    assert not pred.features[~pred.active].any()
    assert not pred.active[x[2][..., 0] == 0].any()
    assert pred.active[1, :2].all()  # pass and pon
    assert not pred.features[1, 1, hf.TIME.start]  # still have to discard after pon
    for goal in ("chiitoitsu", "kokushi", "honitsu_chiitoitsu", "chinitsu"):
        assert pred.features[1, 1, hf.YAKU][hf.GOALS.index(goal)] == 0
    torch.testing.assert_close(pred.features[..., hf.TIME].sum(-1), pred.active.float())
    assert torch.all(pred.features[..., hf.YAKU] <= pred.features[..., :1])
    assert torch.allclose(
        pred.features[..., hf.GROSS],
        pred.features[..., hf.WIN] * pred.features[..., hf.POINTS],
    )


def test_immediate_wait_and_ron_opportunity_have_different_meanings():
    p = model()
    ob = views()[0]
    spent = replace(
        ob, history=tuple(PublicMove(2, "discard", (tile,)) for tile in range(80, 84))
    )
    me = replace(ob.seats[0], discards=(80,))
    furiten = replace(
        ob, seats=(me, *ob.seats[1:]), history=(PublicMove(0, "discard", (80,)),)
    )
    x = p._inputs([ob, spent, furiten])
    _, _, f = p(x, forecast_predictions=True)
    both = [i for i, c in enumerate(ob.choices) if c.tiles == (ob.hand[-1],)]
    assert len(both) == 2
    for i in both:
        assert f.features[:, i, hf.TIME.start].tolist() == [1, 1, 1]
        assert f.features[:, i, hf.DELAY].sum() == 0
        assert f.features[:, i, hf.WAIT].sum() == 3
        assert f.features[:, i, hf.WAIT][:, 20].sum() == 3
        torch.testing.assert_close(
            f.features[0, i, hf.MATCH], f.players.discards[0, :, 20]
        )
        assert not f.features[1:, i, hf.MATCH].any()
    assert not f.players.discards[1, :, 20].any()
    assert f.players.discards[2, :, 20].min() > 0
    assert not torch.equal(f.logits[0, both[0]], f.logits[0, both[1]])


def test_actor_reads_forecasts_without_training_classifiers_or_changing_critic():
    p = model()
    obs = views()
    x = p._inputs(obs)
    base, v = p(x)
    head = p.actor_decoder.forecast
    with torch.no_grad():
        head.project.weight[0, hf.WIN] = 2
        p.player_forecast.project.weight[1, 0] = 3
    observed = []
    hook = head.register_forward_hook(
        lambda module, args, out: observed.append(out[0] - args[0])
    )
    logits, value, f = p(x, forecast_predictions=True)
    hook.remove()
    assert not torch.allclose(logits, base)
    torch.testing.assert_close(value, v)
    n = x[2].shape[1]
    for row, c in enumerate(x[2]):
        for i, choice in enumerate(c):
            if not f.active[row, i]:
                continue
            slot = int(choice[2]) if choice[0] == 1 and choice[1] != 1 else i - n
            torch.testing.assert_close(
                observed[0][row, slot, 0], 2 * f.features[row, i, hf.WIN]
            )
    logits[:, 0].sum().backward()
    assert head.project.weight.grad.abs().sum() > 0
    assert p.player_forecast.project.weight.grad.abs().sum() > 0
    assert head.predict[-1].weight.grad is None
    assert p.player_forecast.discard.weight.grad is None
    assert p.player_forecast.future.weight.grad is None
    assert p.critic_encoder.layers[0].linear1.weight.grad is None
    variants = direct_effects(p.eval(), obs)
    assert variants["all_forecasts"]["discard"]["tv_sum"] > 0


def test_round_labels_follow_the_first_wait_and_actual_next_discard():
    labels = hf.RoundLabels()
    # The forced discard of seat 3 changes both the next tile and readiness.
    cold = (False, False, False, False)
    labels.pending = [
        (5, 2, 32, 7, (), cold),
        (None, 3, 31, 6, (23,), cold),
        (6, 0, 28, 2, (), (False, False, False, True)),
        (7, 2, 27, 3, (1, 4), cold),
        (8, 3, 26, 11, (), cold),
        (9, 2, 20, 9, (22,), cold),
    ]
    a = {
        "seat": 2,
        "han": 5,
        "hand_points": 8000,
        "yakuman": 0,
        "yaku": [(34, 3), (22, 2)],
    }
    b = {"seat": 3, "han": None, "hand_points": 32000, "yakuman": 1, "yaku": [(47, 13)]}
    sup = {}
    labels.settle([a, b], 19, sup)
    t = sup["forecast", 5]
    assert t.result[:4] == (1, 5, 13, 8000)
    assert t.result[hf.YAKU][hf.GOALS.index("honitsu_chiitoitsu")]
    assert t.when == 2 and t.delay == 5 and np.flatnonzero(t.waits).tolist() == [1, 4]
    assert t.discards == (6, 2, 34) and t.opponents == (1, hf.NEVER, hf.NEVER)
    assert sup["forecast", 6].opponents == (hf.NEVER, 1, 0)
    assert sup["forecast", 6].when == hf.NEVER and not any(sup["forecast", 6].waits)
    assert sup["forecast", 6].result[1:] == (-1,) * (hf.YAKU.stop - 1)
    assert sup["forecast", 7].when == 0
    assert sup["forecast", 8].result[hf.HAN] == 13
    assert sup["forecast", 8].result[hf.YAKU][hf.GOALS.index("kokushi")]
    assert not labels.pending and len(sup) == 5
    labels.pending.append((10, 2, 69, 1, (), cold))
    labels.settle([], 0, sup)
    assert sup["forecast", 10].discards == (34, 34, 34)
    assert sup["forecast", 10].when == hf.NEVER


def test_timing_bounds_and_only_observed_actions_supervise_the_predictors():
    p = model()
    obs = [replace(ob, remaining=4) for ob in views()]
    _, _, f = p(p._inputs(obs), forecast_predictions=True)
    assert not f.players.times[..., 2:5].any()
    assert not f.features[..., hf.TIME][..., 2:5].any()
    f.logits.retain_grad()
    target = hf.Target(
        (0,) + (-1,) * (hf.YAKU.stop - 1),
        hf.NEVER,
        0,
        (0,) * 34,
        (20, 34, 22),
        (0, 1, hf.NEVER),
    )
    ready = target._replace(when=1, delay=2, waits=tuple(i == 11 for i in range(34)))
    costs = hf.losses(f, [0, 1, 1], [target, ready, None])
    assert costs["forecast_goal"] == costs["forecast_points"] == 0
    sum(costs.values()).backward()
    grad = f.logits.grad
    assert grad[0, 0, hf.WIN] and not grad[0, 0, hf.WAIT_LOGITS].any()
    assert not grad[0, 1:].any() and not grad[1, 0].any() and not grad[2].any()
    assert grad[1, 1, hf.WAIT_LOGITS][11] < 0
    assert p.actor_decoder.decoder.layers[0].linear1.weight.grad is not None
    assert p.actor_decoder.decoder.layers[1].linear1.weight.grad is None
    assert p.actor_decoder.forecast.project.weight.grad is None
    assert p.player_forecast.discard.weight.grad.abs().sum() > 0
    assert p.player_forecast.future.weight.grad.abs().sum() > 0


def test_real_pon_then_discard_and_no_labels_for_tsumo():
    table = pon_offer(31)
    p = model()
    labels = hf.RoundLabels()
    call = p.encode(table.observation)
    labels.record(call, 1, table)
    table.play(1)
    discard = p.encode(table.observation)
    i = next(i for i, c in enumerate(table.choices) if c.tiles[0] // 4 == 8)
    labels.record(discard, i, table)
    sup = {}
    labels.settle([], 0, sup)
    after = sup["forecast", id(call)]
    assert after.when == 1 and after.delay == 0
    assert np.flatnonzero(after.waits).tolist() == [22, 25]
    assert sup["forecast", id(discard)].when == 0
    t = after_riichi(20)
    labels.record(p.encode(t.observation), 1, t)
    labels.settle([], 0, sup)
    assert len(sup) == 2


def test_self_play_ppo_and_replay_keep_outcomes_out_of_observations():
    p = model()
    sup = {}
    paths, stats = play(p, [524], start="tenpai", round_rewards=True, supervision=sup)
    assert 0 < stats["forecast_ready_samples"] <= stats["forecast_future_samples"]
    assert stats["forecast_discard_samples"] > 0
    actual = [s for path in paths for s in path.steps if ("forecast", id(s.obs)) in sup]
    assert len(actual) == stats["forecast_samples"]
    prior = [s.log_prob for s in actual]
    replay = AuxiliaryReplay(64, 1222)
    replay.collect(paths, sup)
    state = replay.state_dict()
    assert "forecast" not in state
    restored = AuxiliaryReplay.restore(state)
    p._inputs([restored.rows[0].obs])
    results = minibatch_update(
        p,
        torch.optim.Adam(p.parameters(), lr=0.001),
        paths,
        1,
        128,
        0.95,
        supervision=sup,
        aux_weight=0.1,
        call_weight=0.1,
    )
    assert np.isfinite(list(results.values())).all()
    assert results["aux_forecast"] > 0
    assert prior == [s.log_prob for s in actual]
    assert p.actor_decoder.forecast.project.weight.abs().sum() > 0


def test_forecast_status_reports_separate_denominators(tmp_path):
    (tmp_path / "config.json").write_text(json.dumps(config("public_players_forecast")))
    rows = []
    for i, n in enumerate([10, 20], start=1):
        row = {
            "iteration": i,
            "seconds": i,
            "start": "normal",
            "kind": "self_play",
            "matches": 8,
        }
        for count, names in recipe.FORECAST_METRICS.items():
            size = n if count == "samples" else (0 if i == 2 else 2)
            row["forecast_" + count] = size
            if size:
                for name in names:
                    row["forecast_" + name] = i / 10
        rows.append(row)
    (tmp_path / "metrics.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    result = recipe.progress(tmp_path)["stages"]["normal"]
    assert result["forecast_samples"] == 30
    assert result["forecast_win_brier"] == pytest.approx(5 / 30)
    assert result["forecast_wait_hit"] == pytest.approx(0.1)
    assert result["forecast_ready_samples"] == 2
