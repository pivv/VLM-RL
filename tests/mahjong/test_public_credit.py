"""Policy gradients, opponent outcomes, and payments on another seat's turn."""

import hashlib

import pytest
import torch

from experiments import mahjong_grp
from experiments import mahjong_ppo as train
from vlm_rl import ppo
from vlm_rl.envs.mahjong import hand_forecast as hf
from vlm_rl.envs.mahjong.policy import MahjongPolicy

from .test_hand_forecast import model, views
from .test_riichi_kan import READY, deal


@pytest.mark.parametrize("shaped", [False, True])
def test_discarder_receives_ron_payment_before_next_hand(monkeypatch, tmp_path, shaped):
    # East draws and discards 3s into South's only wait. Continue the entire
    # match through the actual table, including the terminal placement bonus.
    t = deal([3, 5, 6, 8, 10, 12, 13, 14, 15, 17, 21, 22, 23], [20], READY)
    monkeypatch.setattr(train, "Table", lambda *args, **kwargs: t)
    moves = []

    def predict(model, obs, u, forecast):
        a = next(
            (
                i
                for i, c in enumerate(t.choices)
                if c.kind in ("ron", "tsumo")
                or (c.kind == "discard" and c.tiles[0] == t.observation.hand[-1])
            ),
            0,
        )
        moves.append((t.turn, t.choices[a].kind))
        return [(a, 0.0, 0.0, None)]

    checkpoint = None
    change = [0.0] * 4
    if shaped:
        path = tmp_path / "grp.pt"
        torch.save({"model": mahjong_grp.GlobalReward().state_dict()}, path)
        checkpoint = (str(path), hashlib.sha256(path.read_bytes()).hexdigest())
        rng = torch.get_rng_state()
        grp = mahjong_grp.frozen(*checkpoint)
        assert torch.equal(rng, torch.get_rng_state())
        assert not grp.training and not any(p.requires_grad for p in grp.parameters())
        before = [4, 0, 0, 25000, 25000, 25000, 25000]
        after = [4, 1, 0, 17000, 33000, 25000, 25000]
        change = (
            mahjong_grp.placement(grp, [after]) - mahjong_grp.placement(grp, [before])
        )[0].tolist()
        assert abs(change[0]) > 0
    paths, stats = train.play(
        MahjongPolicy(16, 1),
        [1],
        round_rewards=True,
        predict=predict,
        record_grp=True,
        grp_checkpoint=checkpoint,
    )
    assert moves[:2] == [(0, "discard"), (1, "ron")]
    (game,) = stats["grp"]
    assert game["boundaries"][0] == [1, 0, 17000, 33000, 25000, 25000]
    assert len(game["boundaries"]) == stats["rounds"] - 1
    assert game["points"] == t.result["points"]
    east, south = paths[:2]
    assert stats.get("grp_boundaries", 0) == (stats["rounds"] - 1 if shaped else 0)
    assert east.steps[0].reward == pytest.approx((-8000 + change[0]) / 50000)
    assert south.steps[0].reward == pytest.approx((8000 + change[1]) / 50000)
    assert east.steps[1].obs.state[0] == pytest.approx(-8000 / 25000)
    assert sum(s.reward for s in east.steps) == pytest.approx(
        t.result["points"][0] / 50
    )
    for lam in (0.8, 0.95):
        cfg = ppo.PPO(gamma=1, gae_lambda=lam)
        adv = ppo.gae(east, cfg)
        # Accounting for the next hand, the loss hits the exact discard
        # with coefficient one, even though South performed the ron action.
        assert adv[0] - lam * adv[1] == pytest.approx(east.steps[0].reward)


@pytest.mark.parametrize("yaku", [False, True])
def test_predictor_is_readable_but_ppo_cannot_train_it(yaku):
    base = model("forecast_critic")
    p = model("forecast_critic", separate_public=True, opponent_yaku=yaku)
    x = p._inputs(views())
    logits, v, defense, public = p(x, predictions=True, public_predictions=True)
    torch.testing.assert_close((logits, v), base(x), rtol=0, atol=0)
    assert p.face.weight.data_ptr() != p.public_inputs.face.weight.data_ptr()
    (-logits.log_softmax(-1)[:, 0].sum() + v.sum()).backward(retain_graph=True)
    for module in (
        p.public_inputs,
        p.public_state,
        p.public_encoder,
        p.opponents.player,
        p.opponents.correction,
        p.opponents.ready_wait,
        p.opponents.memory_norm,
        p.opponents.projection,
        p.player_forecast.discard,
        p.player_forecast.future,
    ):
        assert all(w.grad is None for w in module.parameters())
    assert p.player_forecast.project.weight.grad.abs().sum() > 0
    assert (
        p.actor_decoder.decoder.layers[0]
        .multihead_attn.out_proj.weight.grad.abs()
        .sum()
        > 0
    )
    if yaku:
        assert p.player_forecast.yaku.weight.grad is None
        assert p.player_forecast.yaku_project.weight.grad.abs().sum() > 0
        assert p.critic_forecast.yaku_project.weight.grad.abs().sum() > 0
    p.zero_grad(set_to_none=True)
    (public.sum() + defense[..., :63].sum()).backward()
    assert p.public_inputs.face.weight.grad.abs().sum() > 0
    assert p.public_encoder.layers[0].linear1.weight.grad.abs().sum() > 0
    assert p.face.weight.grad is None
    assert all(w.grad is None for w in p.encoder.parameters())


def test_public_yaku_is_blind_to_our_hand_and_trains_only_on_real_winning_yaku():
    p = model("forecast_critic", separate_public=True, opponent_yaku=True)
    ob = deal(READY, [33]).observation
    other = deal(list(range(13)), [17]).observation
    obs = [p.encode(o) for o in [ob, other, ob]]
    _, _, f = p(p._inputs(obs), forecast_predictions=True)
    logits = f.players.yaku_logits
    assert logits.shape == (3, 3, len(hf.GOALS) + 1)
    torch.testing.assert_close(logits[0], logits[1], rtol=0, atol=0)
    prob = f.players.outcomes()
    assert not prob.requires_grad and (prob[..., 1:] <= prob[..., :1]).all()
    # Double ron against seat 2. Opponents are ordered 3, 0, 1.
    labels = hf.RoundLabels()
    keys = [id(o) for o in obs]
    labels.pending = [(keys[0], 2, 60, 2, (), (False,) * 4)]
    w = {"han": 5, "yakuman": 0, "hand_points": 8000}
    sup = {}
    labels.settle(
        [
            dict(w, seat=0, yaku=[(34, 3), (22, 2)]),
            dict(w, seat=3, yaku=[(47, 13)], yakuman=1),
        ],
        40,
        sup,
    )
    labels.pending = [(keys[1], 2, 60, 2, (), (False,) * 4)]
    labels.settle([], 0, sup)
    targets = [sup.get(("forecast", k)) for k in keys]
    logits.retain_grad()
    parts = hf.losses(f, [0] * 3, targets)
    (parts["forecast_opponent_win"] + parts["forecast_opponent_yaku"]).backward()
    grad = logits.grad
    assert grad[0, :, 0].sign().tolist() == [-1, -1, 1]
    assert grad[0, 0, 1 + hf.GOALS.index("kokushi")] < 0
    assert grad[0, 1, 1 + hf.GOALS.index("honitsu_chiitoitsu")] < 0
    assert grad[0, 2, 1:].count_nonzero() == 0
    assert (grad[1, :, 0] > 0).all() and not grad[1, :, 1:].any()
    assert not grad[2].any()
    assert p.public_state.weight.grad.abs().sum() > 0
    assert p.opponents.correction.counts.weight.grad is None
    before = hf.selected(f, obs, torch.zeros(3, dtype=torch.long))
    stats = hf.metrics(before, sup)
    assert stats["forecast.opponent.win.hits"] == 2
    assert stats["forecast.opponent.kokushi.hits"] == 1
    assert 0 < stats["forecast.opponent.win.brier"] < 1
