"""WK prediction ablations use only facts available at the time of the decision."""

import torch

from experiments.mahjong_mixed import policy_from_config
from experiments.mahjong_observer_fit import VARIANTS, wk_config
from experiments.mahjong_riichi_probe import declarations
from vlm_rl.envs.mahjong import hand_forecast as hf
from vlm_rl.envs.mahjong import wait_profiles as wp
from vlm_rl.envs.mahjong import yaku_distance as yd
from vlm_rl.envs.mahjong.hand_observer import yaku_distances
from vlm_rl.envs.mahjong.opponent_tiles import seat_history_mask

from .test_action_critic import batch


def test_combined_observer_width_does_not_change_decision_towers():
    policy = policy_from_config(wk_config() | VARIANTS["combined"])
    inputs = policy._inputs(batch())
    logits, v, z, pred = policy(inputs, predictions=True, forecast_predictions=True)
    assert policy.hand_observer.face.embedding_dim == 128
    for encoder in (policy.encoder, policy.critic_encoder, policy.public_encoder):
        assert encoder.layers[0].self_attn.embed_dim == 96
    assert pred.logits.shape[:2] == logits.shape
    assert torch.isfinite(z[..., :35]).all()
    (logits[:, 0].sum() + v.sum()).backward()
    assert all(p.grad is None for p in policy.hand_observer.parameters())
    assert policy.opponents.wait_head.count_weight.grad is None
    _, _, _, seat, f = policy(inputs, observer_only=True)
    (seat.position_logits.sum() + f.logits[..., hf.YAKU].sum()).backward()
    assert policy.opponents.wait_head.count_weight.grad.abs().sum() > 0
    assert policy.hand_observer.distance_weight.grad.abs().sum() > 0


def test_seat_scope_preserves_shared_round_and_dora_keys():
    # The caller and the discarder may have an event for the same physical tile.
    events = torch.zeros(1, 4, 12, dtype=torch.long)
    events[0, :, 5] = torch.tensor([0, 1, 3, 2])
    events[0, :, 6] = torch.tensor([0, 3, 2, 1])
    mask = seat_history_mask(events, 4)[0]
    keys = seat_history_mask(events, 4, queries=True)[0]
    assert keys.shape == (136, 9)
    assert not mask[:, [0, 5]].any()
    assert mask[0, 1:5].all() and mask[5, 6:].all()
    assert (~mask[2]).nonzero().flatten().tolist() == [0, 2, 5, 6]
    assert (~keys[34]).nonzero().flatten().tolist() == [0, 2, 5, 6]
    assert torch.equal(mask[2], mask[6])
    assert torch.equal(keys[3 * 34 + 33], mask[4])


def test_yaku_distance_uses_only_siblings_and_ignores_impossible_routes():
    rows = torch.zeros(1, 4, yd.EXTENDED_END, dtype=torch.long)
    rows[0, :, yd.PARENT] = torch.tensor([1, 1, 2, 0])
    rows[0, :, yd.KNOWN] = 1
    rows[0, :, yd.POSSIBLE] = 1
    rows[0, :, yd.DIST] = torch.tensor([2, 1, 4, 0])
    rows[0, 0, yd.WIDTH : yd.WIDTH + 2] = torch.tensor([3, 2])
    rows[0, 2, yd.MORE_YAKU] = -1
    result = yaku_distances(rows, 3)
    assert result[0, :, 0].tolist() == [1, 4, 99]
    assert result[0, :, len(yd.YAKU)].tolist() == [3, 99, 99]
    assert result[0, 1, len(hf.GOALS)] == 99
    assert result[0, 2].eq(99).all()


def test_declaring_or_opening_removes_player_but_closed_kan_does_not():
    actions = [
        (0, 1, "pon"),
        (0, 2, "ankan"),
        (0, 3, "riichi"),
        (0, 0, "discard"),
        (0, 2, "discard"),
        (0, 2, "riichi"),
        (1, 3, "riichi"),
    ]
    moves = [
        {"seat": s, "action": [action], "forced": i != 3, "deal": deal}
        for i, (deal, s, action) in enumerate(actions)
    ]
    [(key, elig, y)] = list(declarations(moves, 12, 1, 1))
    assert key == (12, 1, 0, 0)
    assert elig == [False, True, False]
    assert y[1] == [False, True, True]
    assert not any(y[2])


def test_suji_count_has_no_dependence_on_hidden_truth():
    head = wp.SeatHead(8)
    head.position.weight.data.zero_()
    head.position.bias.data.zero_()
    head.count_weight = torch.nn.Parameter(torch.ones(wp.P))
    codes = torch.tensor([[wp.river_codes(frozenset([3]))]])
    p = head(torch.zeros(1, 1, 34, 8), torch.zeros(1, 1, 35), codes)
    count = wp.unpack(codes, torch.float32)[..., wp.S :].sum(-2)
    torch.testing.assert_close(p.position_logits, count.log1p())


def test_early_visibility_is_private_only_for_rival_queries():
    from vlm_rl.envs.mahjong.constants import PAD_HAND

    from .test_riichi_kan import deal
    from .test_turn_forecast import sample

    view = deal([7] * 4 + [0, 3, 10, 13, 17, 18, 21, 23, 30], [33]).observation
    for variant in ("joint_aux", "split_aux", "wl"):
        policy = policy_from_config(wk_config() | VARIANTS[variant]).eval()
        p = policy.opponents.tiles
        x = policy._inputs([view, sample(policy).obs])
        first = []
        last = []
        h = p.read.register_forward_pre_hook(
            lambda _, args, first=first: first.append(args[0].detach().clone())
        )
        h2 = p.private_read.register_forward_pre_hook(
            lambda _, args, last=last: last.append(args[1].shape[1])
        )
        with torch.no_grad():
            _, pub, counts, s, _ = policy(x, observer_only=True)
            # Replace private counts and keys without changing public evidence.
            stripped = [v.clone() for v in x]
            state, tokens = stripped[:2]
            state[:, 54:88] -= state[:, 20:54]
            state[:, 20:54] = 0
            tokens[:, :PAD_HAND, 1] = 1
            _, pub2, counts2, s2, _ = policy(stripped, observer_only=True)
        h.remove()
        h2.remove()
        torch.testing.assert_close(first[0][:, :34], first[1][:, :34])
        assert not torch.allclose(first[0][:, 34:], first[1][:, 34:])
        torch.testing.assert_close(pub, pub2)
        torch.testing.assert_close(counts[:, 0], counts2[:, 0])
        torch.testing.assert_close(s.joint[:, 0], s2.joint[:, 0])
        assert s.local_counts[0, :, 7, 1:].isneginf().all()
        assert counts[0, 1:, 7, 1:].isneginf().all()
        assert counts[0, 0, 7, 1].isfinite()
        assert (last[0] > PAD_HAND) == (variant in ("joint_aux", "wl"))


def test_local_loss_sees_structural_wait_and_final_loss_sees_ron_threat():
    from vlm_rl.envs.mahjong import opponents as op

    from .test_turn_forecast import sample

    policy = policy_from_config(wk_config() | VARIANTS["joint_aux"])
    row = sample(policy)
    y = row.defense
    y[0, 0] = 1
    y[0, 1:35] = 0
    y[0, 1] = 1
    y[0, op.SAFE.start] = 1
    z, pub, counts, seat, _ = policy(policy._inputs([row.obs]), observer_only=True)
    parts = op.losses(z, [y], public_logits=pub, count_logits=counts, profiles=seat)
    assert {"local_counts", "local_wait", "local_tenpai"} <= parts.keys()
    intermediate = torch.autograd.grad(
        parts["local_wait"], seat.local_ready_wait, retain_graph=True
    )[0]
    final = torch.autograd.grad(parts["wait"], z, retain_graph=True)[0]
    assert intermediate[0, 0, 1] < 0 and final[0, 0, 1] > 0
    assert y[0, 1] == 1
    reader = policy.opponents.tiles
    local_grad = torch.autograd.grad(
        parts["local_wait"],
        (reader.read.in_proj_weight, reader.private_read.in_proj_weight),
        retain_graph=True,
        allow_unused=True,
    )
    assert local_grad[0].abs().sum() > 0 and local_grad[1] is None
    final_grad = torch.autograd.grad(
        parts["wait"], (reader.read.in_proj_weight, reader.private_read.in_proj_weight)
    )
    assert all(g.abs().sum() > 0 for g in final_grad)


def test_wk_ppo_configuration_round_trip_keeps_ablation_choices():
    from experiments import mahjong_ppo, mahjong_recipe

    argv = mahjong_recipe.command(
        "public_players_forecast_critic", "train", experiment="WK"
    )[4:]
    args = mahjong_ppo.parse_args(
        [
            *argv,
            "--hand-observer-width",
            "128",
            "--final-read",
            "split",
            "--local-supervision",
            "--direct-yaku",
        ]
    )[1]
    cfg = mahjong_ppo.training_config(args)
    policy = policy_from_config(cfg)
    assert policy.opponents.tiles.table_read is not None
    assert policy.opponents.tiles.local_supervision
    assert policy.opponents.wait_head.count_weight is None
    assert policy.hand_observer.distance_weight is not None
    assert policy.hand_observer.face.embedding_dim == 128
    assert "river_counts" not in cfg
    assert "final_read" not in wk_config()


def test_forecast_query_mix_keeps_seats_and_public_self_separate():
    from vlm_rl.envs.mahjong.constants import PAD_HAND

    from .test_riichi_kan import deal

    cfg = wk_config("WQ") | {"observer_face_self": True}
    p = policy_from_config(cfg).eval()
    reader = p.opponents.tiles
    queries = torch.randn(2, 4, 34, reader.read.embed_dim, requires_grad=True)
    output = reader.mix_faces(queries)
    grad = torch.autograd.grad(output[0, 1, 0, 0], queries)[0]
    assert grad[0, 1, 1:].abs().sum() > 0
    assert not grad[0, [0, 2, 3]].any() and not grad[1].any()
    v = deal([7] * 4 + [0, 3, 10, 13, 17, 18, 21, 23, 30], [33]).observation
    x = p._inputs([v])
    other = [t.clone() for t in x]
    other[0][:, 54:88] -= other[0][:, 20:54]
    other[0][:, 20:54] = 0
    other[1][:, :PAD_HAND, 1] = 1
    with torch.no_grad():
        _, pub, counts, waits, _ = p(x, observer_only=True)
        _, pub2, counts2, waits2, _ = p(other, observer_only=True)
    torch.testing.assert_close(pub, pub2)
    torch.testing.assert_close(counts[:, 0], counts2[:, 0])
    torch.testing.assert_close(waits.joint[:, 0], waits2.joint[:, 0])
    assert counts[0, 1:, 7, 1:].isneginf().all()


def test_hand_only_defers_status_and_seats_but_keeps_private_melds():
    from contextlib import ExitStack

    from vlm_rl.envs.mahjong.table_context import HAND_CAPACITY

    from .test_full_hand import called

    p = policy_from_config(
        wk_config("WQ") | {"hand_late_context": True, "observer_face_self": True}
    ).eval()
    obs = p._inputs([called("pon").observation, called("chakan").observation])
    hand = p.hand_observer
    sizes = []
    with ExitStack() as stack:
        for module in (hand.encoder, hand.table.read):
            stack.enter_context(
                module.register_forward_pre_hook(
                    lambda m, args: sizes.append(
                        args[0 if m is hand.encoder else 1].size(1)
                    )
                )
            )
        logits, v, pred, q = p(obs, forecast_predictions=True, action_values=True)
    assert sizes == [HAND_CAPACITY, 39]
    assert torch.isfinite(logits[:, 0] + q[:, 0] + v).all()
    grads = torch.autograd.grad(
        pred.logits[..., 0].sum(),
        (
            hand.status.weight,
            hand.seats.weight,
            hand.meld_kind.weight,
            hand.table.faces.weight,
            p.opponents.tiles.face_mix.in_proj_weight,
        ),
        allow_unused=True,
    )
    assert all(g.norm() > 0 for g in grads[:-1]) and grads[-1] is None


def test_pool_control_reads_round_and_seats_but_averages_only_physical_tiles():
    from experiments.mahjong_observer_fit import model
    from vlm_rl.envs.mahjong.table_context import HAND_CAPACITY

    from .test_full_hand import called

    p = model("wq_pool", 1222).eval()
    obs = p._inputs([called("pon").observation, called("chakan").observation])
    enc, summaries = [], []

    def record(module, args, kwargs, result):
        enc.append((result, kwargs["src_key_padding_mask"]))

    hand = p.hand_observer
    with (
        torch.no_grad(),
        hand.encoder.register_forward_hook(record, with_kwargs=True),
        hand.register_forward_hook(lambda m, args, out: summaries.append(out[2])),
    ):
        p(obs, observer_only=True)
    encoded, padding = enc[0]
    assert encoded.size(1) == 5 + HAND_CAPACITY
    for row, mask, summary in zip(encoded, padding, summaries[0], strict=True):
        torch.testing.assert_close(summary[0], row[5:][~mask[5:]].mean(0))
