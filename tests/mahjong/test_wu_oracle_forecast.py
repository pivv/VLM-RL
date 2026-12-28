from types import SimpleNamespace

import pytest
import torch

from experiments import mahjong_ppo as ppo
from experiments import mahjong_wu_args as opts
from experiments.mahjong_mixed import policy_from_config
from play.mahjong.table import Table
from vlm_rl.envs.mahjong import oracle_forecast as oracle
from vlm_rl.envs.mahjong import vrpo, wu_table
from vlm_rl.envs.mahjong import yaku_distance as yd
from vlm_rl.envs.mahjong.table_context import HAND_CAPACITY

from .test_wu_scale import build, cli


def test_switches_and_existing_run():
    config = opts.settings(cli("--critic-mode", "vrpo"), 2)
    assert build(config).oracle_forecast
    assert not build(config).oracle_predictor and not build(config).oracle_risk
    assert build(
        opts.settings(cli("--critic-mode", "vrpo", "--oracle-predictor"), 2)
    ).oracle_risk
    with pytest.raises(ValueError, match="new run"):
        opts.settings(cli("--oracle-predictor"), 2, config)
    del config["oracle_forecast"], config["oracle_risk"]
    assert not build(opts.settings(cli(), 2, config)).oracle_forecast
    with pytest.raises(ValueError, match="new run"):
        opts.settings(cli("--oracle-forecast"), 2, config)
    assert not build(
        opts.settings(cli("--critic-mode", "vrpo", "--no-oracle-risk"), 2)
    ).oracle_risk
    with pytest.raises(ValueError, match="VRPO"):
        opts.settings(cli("--oracle-forecast"), 2)


@pytest.mark.parametrize(
    "device",
    [
        "cpu",
        pytest.param(
            "cuda",
            marks=pytest.mark.skipif(
                not torch.cuda.is_available(), reason="requires CUDA"
            ),
        ),
    ],
)
def test_actual_discard_only_and_current_stock(device):
    states = torch.zeros(4, 258, device=device, dtype=torch.int32)
    # Actor in slot 2 chooses a declaration (2nd action). The other
    # simultaneously scheduled table chooses an ordinary cut.
    p = states[:, 40:152].view(4, 4, 28)
    p[:, :, 0] = 13
    p[:, 0, 0] = 14
    p[:, 0, 17] = 1
    p[:, 0, 1:15] = torch.arange(14, device=device)
    states[:, 152:156] = states.new_tensor([1, 13, 2, 5])
    routes = states.new_tensor([[2], [0]])
    d = SimpleNamespace(
        pool=SimpleNamespace(states=states), routes=routes, targets=None
    )
    x = [None] * 21
    x[2] = states.new_tensor([[[1, 0, 14], [1, 1, 6]]]).expand(2, -1, -1).long()
    x[7] = states.new_zeros(2, 2, yd.WIDTH)
    x[7][..., yd.PARENT] = states.new_tensor([1, 2])
    x[7][..., yd.KNOWN] = 1
    x[7][..., yd.SHANTEN] = states.new_tensor([2, 1])
    x[17] = states.new_zeros(2, 2, 34, 4).short()
    # Reverse the plan ordering to ensure links, not array offsets, are used.
    x[17][:, 0, 20, 3] = 33
    x[17][:, 1, 7, 0] = 2
    x[18] = states.new_tensor([[HAND_CAPACITY + 1, 14]]).expand(2, -1)
    original = vrpo.hands(d, True)
    oracle.remember(d, x, torch.tensor([1, 0], device=device))
    assert not original[..., oracle.DIST].any()
    routes[:, 0] = states.new_tensor([1, 3])
    states[:, 17] = 1
    p[:, 0, 17] = 0
    p[:, 0, 0] = 13
    p[3, 0, 6] = 13
    got = vrpo.hands(d, True)
    assert got[:, 3, oracle.DIST].tolist() == [3, 2]
    assert got[:, 3, oracle.MAP + 20].tolist() == [0, 2]
    assert got[:, 3, oracle.MAP + 7].tolist() == [4, 0]
    stock = torch.ones(2, 34, 4, device=device)
    stock[1, 20, 3] = 0
    s, f = oracle.facts(got, stock)
    assert not f[1, 20].any() and s[1, 3, 7] == 0
    stock[1, 20, 3] = 0.25
    assert oracle.facts(got, stock)[1][1, 20, 17] == 0.25
    # A fresh draw preserves the 13-equivalent shape. Chi, changed closed
    # tiles, a restored new hand and replacement sets invalidate the snapshot.
    p[1, 0, 0] = 14
    p[1, 0, 17] = 1
    p[1, 0, 14] = 70
    assert vrpo.hands(d, True)[0, 3, oracle.DIST] == 3
    p[1, 0, 17] = 0
    p[3, 0, 1] = 35
    assert not vrpo.hands(d, True)[..., oracle.DIST].any()
    p[1, 0, 0] = 13
    p[3, 0, 1] = 0
    states[1, 2] = 1
    p[3, 0, 20] = 7
    assert not vrpo.hands(d, True)[..., oracle.DIST].any()


@pytest.mark.parametrize("with_predictor", [True, False])
def test_live_quotes_waits_actor_isolation_and_q_gradients(with_predictor):
    flags = ["--oracle-predictor"] if with_predictor else []
    cfg = opts.settings(cli("--critic-mode", "vrpo", *flags), 2)
    model = policy_from_config(ppo.training_config(build(cfg))).eval()
    t = Table((), 1222, 169)
    x = model._inputs([t.observation])
    rows = torch.as_tensor(wu_table.Lane.from_table(t)._snap)[None]
    rival = (t.turn + 1) % 4
    p = rows[:, 40:152].view(1, 4, 28)
    p[0, rival, 15:18] = torch.tensor([1, 1 << 16, 96])
    targets = SimpleNamespace(device=torch.full((1, 926), -1, dtype=torch.int16))
    targets.device[0, 35:37] = torch.tensor([1, 0])
    targets.device[0, 49] = 320
    codes = vrpo.encode_hands(rows)
    packet = oracle.packet(rows, codes, targets=targets)
    assert packet[0, 1, oracle.QUOTES : oracle.QUOTES + 4].tolist() == [65, 1, 1, 0]
    assert packet[0, 1, oracle.FLAGS] == 7
    assert packet[0, 1, [oracle.MAP, oracle.MAP + 33]].tolist() == [1, 1]
    # Subsequent labels and other data in the target bank are forbidden.
    targets.device[:, 63:205] = 1
    targets.device[:, 820:] = 2
    assert torch.equal(packet, oracle.packet(rows, codes, targets=targets))
    kwargs = {"action_values": True, "vector_q": True}
    act, _, q = model((*x, packet), **kwargs)
    q.sum().backward()
    for param in model.central.forecast.parameters():
        assert param.grad is not None and param.grad.abs().sum() > 0
    hidden = packet.clone()
    hidden[..., oracle.FLAGS :] = 0
    alt, _, other = model((*x, hidden), **kwargs)
    assert torch.equal(act, alt) and not torch.equal(q, other)
    if with_predictor:
        model.oracle_risk = False
        alt, _, other = model((*x, packet), **kwargs)
        assert torch.equal(act, alt) and not torch.equal(q, other)
    torch.testing.assert_close(model(x, actor_only=True)[0], act)


@torch.no_grad()
def test_oracle_ignores_learned_forecasts_and_cached_call_risks():
    from .test_grouped_responses import chi_table

    cfg = opts.settings(cli("--critic-mode", "vrpo"), 2)
    model = policy_from_config(ppo.training_config(build(cfg))).eval()
    tables = [Table((), 1222, 169), chi_table()]
    x = model._inputs([t.observation for t in tables])
    rows = torch.stack(
        [torch.as_tensor(wu_table.Lane.from_table(t)._snap) for t in tables]
    )
    packet = oracle.packet(rows, vrpo.encode_hands(rows))
    kw = {"action_values": True, "vector_q": True, "predictions": True}
    act, _, pred, q = model((*x, packet), **kw)
    for module in (
        model.opponents,
        model.player_forecast,
        model.opponent_scores,
        model.open_hand,
        model.placement_head,
        model.calibration,
    ):
        for param in module.parameters():
            param.add_(0.1 * torch.randn_like(param))
    # Keep the chosen follow-up action fixed but change its learned risk quote.
    x[-6][..., 1:].fill_(0.8)
    changed, v, other, after = model((*x, packet), **kw)
    assert not torch.equal(pred, other) and not torch.equal(act, changed)
    assert torch.equal(q, after)
    torch.testing.assert_close(v, (changed.softmax(-1) * after[..., 0]).sum(1))


def test_oracle_improving_draws_use_only_actual_remaining_copies():
    from vlm_rl.envs.mahjong.draw_belief import DrawBelief

    left = torch.zeros(1, 34)
    left[0, 0], left[0, 33] = 3, 1
    masks = torch.tensor([[[0, 0, 1 << 9], [2, 0, 0]]])
    facts = torch.randn(1, 2, 10)
    result = DrawBelief().oracle(left, masks, facts)
    torch.testing.assert_close(result[0, 0, :3], torch.tensor([0.25, 0.5, 0.75]))
    assert not result[0, 1, :3].any()
    assert torch.equal(result[..., 3:], facts[..., 5:])


def test_two_joint_reads_and_early_blockers_are_seat_private():
    cfg = opts.settings(cli("--critic-mode", "vrpo"), 2)
    args = build(cfg)
    assert args.reader_layers == 2
    model = policy_from_config(ppo.training_config(args)).eval()
    probe = model.opponents.tiles
    assert len(model.public_encoder.layers) == 2
    assert args.reader_ffn
    first_block, second_block = probe.joint_encoder.layers
    first, second = first_block.self_attn, second_block.self_attn
    assert first.in_proj_weight is not second.in_proj_weight
    assert first_block.linear1.weight is not second_block.linear1.weight
    assert all(
        b.norm_first and b.linear1.out_features == 64
        for b in probe.joint_encoder.layers
    )
    legacy = cfg.copy()
    del legacy["reader_ffn"]
    del legacy["reader_layers"]
    legacy_args = build(opts.settings(cli(), 2, legacy))
    assert legacy_args.reader_layers is None
    assert (
        policy_from_config(
            ppo.training_config(legacy_args)
        ).opponents.tiles.private_read
        is not None
    )
    assert probe.private_read is None
    with pytest.raises(ValueError, match="new run"):
        opts.settings(cli("--reader-layers", "2"), 2, legacy)
    t = Table((), 1222, 169)
    x = model._inputs([t.observation])
    inputs = []

    def watch(layer, data):
        inputs.append(data[0].detach().clone())

    hooks = [layer.register_forward_pre_hook(watch) for layer in (first, second)]
    original = model(x, actor_only=True, predictions=True, public_predictions=True)
    # Change only the visibility of one private tile, holding every event
    # and public count fixed. No such count should reach our public row.
    modified = x[0].clone()
    modified[:, 54] = (modified[:, 54] + 0.25) % 1
    changed = model(
        (modified, *x[1:]), actor_only=True, predictions=True, public_predictions=True
    )
    # The public estimate of our tenpai and waits must not see this private count.
    torch.testing.assert_close(original[3][:, 0], changed[3][:, 0], atol=0, rtol=0)
    for h in hooks:
        h.remove()
    assert len(inputs) == 4
    for a, b in zip(inputs[:2], inputs[2:], strict=True):
        torch.testing.assert_close(a[:, :35], b[:, :35], atol=0, rtol=0)
        if a.size(1) > 140:
            torch.testing.assert_close(a[:, 140:-14], b[:, 140:-14], atol=0, rtol=0)
        for seat in (1, 2, 3):
            assert not torch.equal(
                a[:, seat * 35 : (seat + 1) * 35], b[:, seat * 35 : (seat + 1) * 35]
            )
    assert inputs[0].size(1) >= 140 + 5 + 14
    assert inputs[1].size(1) == 140
    original[2].square().mean().backward()
    for block in probe.joint_encoder.layers:
        for weight in (
            block.self_attn.in_proj_weight,
            block.linear1.weight,
            block.linear2.weight,
        ):
            assert weight.grad is not None and weight.grad.abs().sum() > 0


def test_previous_joint_reader_resumes_without_new_weights():
    old = opts.settings(cli("--no-reader-ffn"), 2)
    del old["reader_ffn"]
    resumed = opts.settings(cli(), 2, old)
    assert not resumed["reader_ffn"] and resumed["reader_layers"] == 2
    config = ppo.training_config(build(resumed))
    assert "reader_ffn" not in config
    before = policy_from_config(config)
    assert before.opponents.tiles.joint_encoder is None
    assert len(before.opponents.tiles.more_reads) == 1
    policy_from_config(config).load_state_dict(before.state_dict(), strict=True)
    with pytest.raises(ValueError, match="new run"):
        opts.settings(cli("--reader-ffn"), 2, old)


@pytest.mark.parametrize("fast", [False, True])
def test_no_direct_or_relay_leaks_from_hand_or_other_rivers(monkeypatch, fast):
    from vlm_rl.envs.mahjong import wu_fast

    cfg = opts.settings(cli("--critic-mode", "vrpo"), 2)
    model = policy_from_config(ppo.training_config(build(cfg))).eval()
    r = model.opponents.tiles
    monkeypatch.setattr(wu_fast, "fused", lambda _: fast)
    q = torch.randn(2, 4, 35, 32)
    events = torch.zeros(2, 4, 12, dtype=torch.long)
    events[..., 5] = torch.arange(4)
    events[..., 6] = 1
    public = torch.randn(2, 9, 32)
    h = torch.randn(2, 14, 128, requires_grad=True)

    def run(hand, hist=public, query=q):
        return r.joint_faces(
            query,
            hist,
            torch.zeros(2, 9, dtype=torch.bool),
            events,
            hand,
            torch.zeros(2, 14, dtype=torch.bool),
        )

    own, local, others = run(h)
    perturb = run(torch.randn_like(h))
    torch.testing.assert_close(own, perturb[0], atol=0, rtol=0)
    assert ((perturb[1] - local).abs().sum((2, 3)) > 0).all()
    assert ((perturb[2] - others).abs().sum((2, 3)) > 0).all()
    # Change only relative seat two. The public round and private hand
    # are also queries, so test both direct and two-hop leaks.
    for change_query in (False, True):
        memory = public.clone()
        query = q.clone()
        if change_query:
            query[:, 2] = torch.randn_like(query[:, 2])
        else:
            memory[:, 5 + 2] = torch.randn_like(memory[:, 5 + 2])
        a, b, c = run(h, memory, query)
        torch.testing.assert_close(own, a, rtol=0, atol=0)
        for first, second in ((local, b), (others, c)):
            torch.testing.assert_close(
                first[:, [0, 2]], second[:, [0, 2]], rtol=0, atol=0
            )
            assert not torch.equal(first[:, 1], second[:, 1])
    assert (
        torch.autograd.grad(own[..., 0].sum(), h, retain_graph=True)[0].count_nonzero()
        == 0
    )
    assert torch.autograd.grad(others[..., 0].sum(), h)[0].abs().sum() > 0
