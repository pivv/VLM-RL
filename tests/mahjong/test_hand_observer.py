"""WG separates this hand, match outcomes and the two decision towers."""

import torch

from experiments import mahjong_ppo, mahjong_recipe
from experiments.mahjong_mixed import load
from vlm_rl.envs.mahjong import hand_forecast as hf
from vlm_rl.envs.mahjong.constants import YAKUS
from vlm_rl.envs.mahjong.hand_observer import ForecastInput

from .test_action_critic import batch
from .test_t_inputs import policy


def test_observer_runs_first_and_mirrored_inputs_have_independent_weights(tmp_path):
    p = policy("WG")
    assert len(p.hand_observer.encoder.layers) == 2
    x = p._inputs(batch())
    log, enc, before = [], [], []
    hooks = []
    for key, m in (
        ("rival", p.opponents),
        ("own", p.hand_observer),
        ("actor projection", p.actor_decoder.forecast),
        ("critic projection", p.critic_forecast.early),
        ("actor hand", p.encoder),
        ("actor table", p.actor_decoder.decoder.layers[0].multihead_attn),
        ("critic hand", p.critic_encoder),
        ("critic table", p.critic_decoder.layers[0].multihead_attn),
    ):
        hooks.append(
            m.register_forward_hook(lambda _, args, out, key=key: log.append(key))
        )
    for enc_in, enc_out in (
        (p.encoder, p.actor_decoder.decoder),
        (p.critic_encoder, p.critic_decoder),
    ):
        hooks.append(
            enc_in.register_forward_pre_hook(lambda _, args: before.append(args[0]))
        )
        hooks.append(
            enc_out.register_forward_hook(lambda _, args, out: enc.append(out[0]))
        )
    try:
        expected = p(x, action_values=True)
    finally:
        for hook in hooks:
            hook.remove()
    assert log == [
        "rival",
        "own",
        "actor projection",
        "critic projection",
        "actor hand",
        "actor table",
        "critic hand",
        "critic table",
    ]
    torch.testing.assert_close(before[0], before[1])
    torch.testing.assert_close(enc[0], enc[1])
    for a, b in (
        (p.actor_decoder.forecast, p.critic_forecast.early),
        (p.encoder, p.critic_encoder),
        (p.actor_decoder.decoder, p.critic_decoder),
        (p.opponents.advice, p.critic_forecast.risk),
        (p.opponents.calls.project, p.critic_forecast.call_risk),
        (p.actor_table, p.critic_table),
    ):
        for u, v in zip(a.parameters(), b.parameters(), strict=True):
            assert torch.equal(u, v) and u.data_ptr() != v.data_ptr()
    torch.testing.assert_close(expected[0], p(x, actor_only=True)[0])
    cmd = mahjong_recipe.command(
        "public_players_forecast_critic", "train", experiment="WG"
    )
    cfg = mahjong_ppo.training_config(mahjong_ppo.parse_args(cmd[4:])[1])
    file = tmp_path / "wg.pt"
    torch.save({"config": cfg, "policy": p.state_dict()}, file)
    torch.testing.assert_close(expected, load(file)(x, action_values=True))


def test_no_actor_critic_or_match_gradient_can_train_the_hand_observer():
    p = policy("WG")
    x = p._inputs(batch())
    logits, v, opened, pred, q = p(
        x, forecast_predictions=True, action_values=True, call_predictions=True
    )

    def trained(loss):
        p.zero_grad(set_to_none=True)
        loss.backward(retain_graph=True)
        return {
            n
            for n, w in p.named_parameters()
            if w.grad is not None and w.grad.abs().sum() > 0
        }

    actor = trained(-logits.log_softmax(-1)[:, 0].mean())
    assert "actor_decoder.forecast.project.weight" in actor
    assert "actor_decoder.forecast.details.weight" in actor
    assert not any(
        n.startswith(("critic", "hand_observer", "open_hand", "placement_"))
        for n in actor
    )
    critic = trained(v.sum() + q.square().sum())
    assert "critic_forecast.early.project.weight" in critic
    assert "critic_forecast.early.details.weight" in critic
    assert all(n.startswith("critic") for n in critic)
    rank = trained(pred.rank_logits.square().sum())
    assert rank and all(n.startswith("placement_") for n in rank)
    own = trained(pred.logits.square().sum() + pred.details.released.square().sum())
    assert own and all(n.startswith("hand_observer.") for n in own)
    call = trained(opened.square().sum())
    assert any(n.startswith("hand_observer.") for n in call)
    assert all(n.startswith(("hand_observer.", "open_hand.")) for n in call)


def test_observed_action_only_and_conditional_winning_labels():
    p = policy("WG")
    x = p._inputs([batch()[-1]] * 3)
    pred = p(x, forecast_predictions=True)[-1]
    i = pred.active[0].nonzero()[0].item()
    target = hf.Target(
        (0,) + (-1,) * (hf.YAKU.stop - 1),
        1,
        2,
        tuple(int(f == 3) for f in range(34)),
        (3, 34, 34),
        (hf.NEVER,) * 3,
        ((0,) + (-1,) * len(hf.GOALS),) * 3,
        deal_in=(0, 1, 0),
        released=(1 << 3, 0, 0),
        offered=(1, 0, 0),
    )
    win = target._replace(
        result=(1, 3, 4, 3900, *([0] * len(hf.GOALS))),
        finish=(1,) * len(hf.FINISH),
        deal_in=(0, 0, 0),
    )
    terms = hf.losses(pred, [i] * 3, [target, win, None])
    outputs = (
        pred.logits,
        pred.details.finish,
        pred.details.deal_in,
        pred.details.released,
        pred.details.offered,
    )
    grads = torch.autograd.grad(sum(terms.values()), outputs)
    for grad in grads:
        assert not grad[2].any()
        assert not grad[:, torch.arange(grad.size(1)) != i].any()
    main, finish, deal, release, offered = grads
    assert main[0, i, hf.WIN] > 0 and main[1, i, hf.WIN] < 0
    assert not main[0, i, 1 : hf.YAKU.stop].any() and not finish[0].any()
    assert main[1, i, hf.HAN] and main[1, i, hf.POINTS] and finish[1, i].abs().sum()
    assert deal[0, i, 1] < 0 and deal[0, i, 2] > 0
    assert offered[0, i, 0] < 0 and offered[0, i, 1] > 0
    assert release[0, i, 0, 3] < 0 and release[0, i, 1, 3] > 0


def test_future_discards_start_at_decision_and_offer_starts_at_wait():
    labels = hf.RoundLabels()
    cold = (False,) * 4
    labels.pending = [
        (1, 3, 60, 1, (), cold),
        (None, 0, 59, 4, (), cold),
        (2, 3, 56, 2, (4, 33), cold),
        (None, 1, 54, 33, (), cold),
        (3, 3, 50, 5, (), cold),
    ]
    winners = [
        dict(
            seat=s,
            kind="ron",
            han=2,
            hand_points=2000,
            yakuman=0,
            yaku=[(YAKUS.index("pinfu"), 1)],
            **{"from": 3},
        )
        for s in (0, 2)
    ]
    sup = {}
    labels.settle(winners, 49, sup)
    early, ready, late = (sup["forecast", i] for i in (1, 2, 3))
    assert early.released == (1 << 4, 1 << 33, 0)
    assert ready.released == (0, 1 << 33, 0)
    assert early.offered == ready.offered == (False, True, False)
    assert late.offered == () and late.released == (0, 0, 0)
    assert late.deal_in == (True, False, True)
    assert hf.finish(winners[0])[0] and not hf.finish(winners[0])[-1]


def test_relative_waits_do_not_wrap_suits_or_honors_and_exhausted_releases_are_zero():
    p = policy("WG")
    pred = p(p._inputs(batch()), forecast_predictions=True)[-1]
    ids = torch.full(pred.active.shape, 9)
    ids[:3, 0] = torch.tensor([1, 28, 39])
    pred.active.fill_(True)
    pred.features[..., hf.WAIT] = torch.arange(34) / 34
    pred.details.possible[:, 0] = False
    fields = ForecastInput.local(pred, ids, p.opponents.tiles.indices)
    valid, waits, releases = (
        fields[..., -25:-20],
        fields[..., -20:-15],
        fields[..., -15:],
    )
    assert valid[0, 0].tolist() == [0, 0, 1, 1, 1]
    assert valid[1, 0].tolist() == [0, 0, 1, 0, 0]
    assert valid[3, 0].tolist() == [1, 1, 1, 0, 0]
    torch.testing.assert_close(waits[2, 0], torch.arange(2, 7) / 34)
    assert not releases[0, 0].reshape(3, 5)[:, :3].any()
    assert not releases[3, 0].reshape(3, 5)[:, 3:].any()
