"""Actor inputs use the current seat's knowledge and the candidate's own waits."""

import torch

from vlm_rl.envs.mahjong import yaku_distance as yd
from vlm_rl.envs.mahjong.action_tokens import discard_widths, unseen_window
from vlm_rl.envs.mahjong.hands import ORPHANS, waits
from vlm_rl.envs.mahjong.policy import MahjongPolicy
from vlm_rl.envs.mahjong.shape import _available, distance

from .test_riichi_kan import READY, deal


def model(on, *, yaku_widths=False):
    return MahjongPolicy(
        16,
        3,
        architecture="public_players_forecast_critic",
        opponent_aux=True,
        opponent_points=True,
        action_tokens=True,
        hand_shape=True,
        yaku_features=True,
        opponent_history=True,
        tile_safety=True,
        tile_context=on,
        yaku_widths=yaku_widths,
    ).eval()


def test_neighbors_respect_suit_edges_honors_red_and_padding():
    state = torch.zeros(1, 89)
    state[0, 54:63] = torch.tensor([1, 0, 1, 0, 0.5, 0.25, 0.75, 0, 0.5])
    tokens = torch.zeros((1, 14, 9), dtype=torch.long)
    tokens[0, :6, 1] = torch.tensor([1, 9, 10, 28, 5, 39])
    window = unseen_window(state, tokens)[0]
    assert window[0].tolist() == [-1, -1, 0, 1, 0]
    assert window[1].tolist() == [0.25, 1, 0.5, -1, -1]
    assert window[2].tolist() == [-1, -1, 1, 1, 1]
    assert window[3].tolist() == [-1, -1, 1, -1, -1]
    assert window[4].tolist() == window[5].tolist() == [0, 1, 0.5, 0.75, 0.25]
    assert not window[6:].any()


def test_widths_are_per_discard_not_summed_over_riichi_or_red_quotes():
    c = torch.zeros(1, 7, 6, dtype=torch.long)
    c[0, :, 0] = torch.tensor([1, 1, 1, 1, 1, 3, 0])
    c[0, :, 1] = torch.tensor([-1, 1, 0, 0, 0, 0, 0])
    rows = torch.zeros((1, 8, yd.IMMEDIATE), dtype=torch.long)
    rows[0, :, yd.PARENT] = torch.tensor([1, 1, 2, 3, 4, 5, 6, 0])
    rows[0, 4:6, yd.SHANTEN] = 1
    rows[0, :, yd.IMPROVING : yd.IMMEDIATE] = torch.tensor(
        [
            [1, 3, 0, 0, 1, 3],
            [1, 3, 0, 0, 1, 3],
            [1, 3, 1, 3, 1, 3],
            [2, 7, 2, 7, 2, 7],
            [4, 12, 0, 0, 0, 0],
            [3, 11, 0, 0, 0, 0],
            [8, 22, 0, 0, 0, 0],
            [0] * 6,
        ]
    )
    w = discard_widths(c, rows)[0]
    assert w[0].tolist() == [1, 3, 0, 0, 1, 3, -4, -7, -4]
    assert w[1].tolist() == [1, 3, 1, 3, 1, 3, 0, 0, 0]
    assert not w[2:4, 6:].any()
    assert w[4, 6:].tolist() == [-1, 0, 0]
    assert not w[5:].any()


def test_special_waits_and_overlap_count_unseen_physical_tiles_once():
    for hand, expected in [
        (list(ORPHANS), set(ORPHANS)),
        ([0, 0, 2, 2, 10, 10, 13, 13, 26, 26, 27, 27, 32], {32}),
        ([0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6], {0, 3, 6}),
    ]:
        counts = [hand.count(i) for i in range(34)]
        shanten, mask = distance(counts)
        assert shanten == 0 and set(waits(counts)) == expected
        assert {i for i in range(34) if mask & (1 << i)} == expected
        assert _available(mask, counts) == (
            len(expected),
            sum(4 - counts[i] for i in expected),
        )
        seen = counts.copy()
        seen[min(expected)] = 4
        assert _available(mask, seen)[0] == len(expected) - 1


def test_tile_context_starts_neutral_and_receives_policy_gradients():
    torch.manual_seed(901)
    old = model(False)
    torch.manual_seed(901)
    new = model(True)
    obs = deal(READY, [33]).observation
    inputs = new._inputs([obs])
    a, v = old(inputs)
    b, w = new(inputs)
    torch.testing.assert_close(a, b, rtol=0, atol=0)
    torch.testing.assert_close(v, w, rtol=0, atol=0)
    b[0, 0].backward()
    assert new.actions.widths.weight.grad.abs().sum() > 0
    assert new.neighborhood.weight.grad.abs().sum() > 0
    with torch.no_grad():
        before, original_value = new(inputs)
        new.actions.widths.weight.normal_()
        new.neighborhood.weight.normal_()
        after, value = new(inputs)
    assert not torch.allclose(before, after)
    torch.testing.assert_close(value, original_value, rtol=0, atol=0)


def test_route_fields_survive_worker_and_replay_without_changing_the_initial_actor():
    from experiments.mahjong_aux_replay import Example, compress, expand
    from experiments.mahjong_parallel import View
    from vlm_rl.envs.mahjong.prospects import GOALS, discard_routes

    obs = deal(READY, [33]).observation
    torch.manual_seed(332)
    r = model(True)
    torch.manual_seed(332)
    s = model(True, yaku_widths=True)
    worker = View(s).encode(obs)
    encoded = expand(compress(Example(worker, None, None))).obs
    assert encoded.candidates.shape == (len(obs.choices), 2 + 4 * len(GOALS))
    assert (encoded.candidates == s.encode(obs).candidates).all()
    api = discard_routes(obs)
    for action, row, choice in zip(
        obs.choices, encoded.candidates, encoded.choices, strict=True
    ):
        if choice[0] == 1 and choice[1] != 1:
            assert (row[2:].reshape(-1, 4) == api[action.tiles[0] // 4]).all()
        else:
            assert not row[2:].any()
    expected = r.action_logits([obs])
    logits = s.action_logits([encoded])
    torch.testing.assert_close(logits, expected, rtol=0, atol=0)
    logits[0, 0].backward()
    assert s.actions.route_widths.weight.grad.abs().sum() > 0


def test_remaining_safe_copies_and_faces_by_riichi_opponent():
    from dataclasses import replace

    import numpy as np

    from vlm_rl.envs.mahjong.action_tokens import discard_reserves
    from vlm_rl.envs.mahjong.safety import tile_safety

    # Both fives (one red) are safe to both riichi seats. Only one seat
    # has discarded the six. The third seat has not declared riichi.
    o = deal([4, 4, 5, 0, 1, 2, 9, 10, 11, 18, 19, 31, 31], [33]).observation
    seats = list(o.seats)
    seats[1] = replace(seats[1], reached=True, discards=(18, 21))
    seats[2] = replace(seats[2], reached=True, discards=(19,))
    seats[3] = replace(seats[3], discards=(22,))
    o = replace(o, seats=tuple(seats), indicators=(12, 13))
    x = discard_reserves(o, tile_safety(o))
    for i, tile in enumerate(o.hand):
        if tile in (16, 17):
            assert x[i, :8].tolist() == [2, 2, 1, 1, 0, 0, 1, 1]
            assert x[i, 8:].tolist() == [2, int(tile == 16), 2 + int(tile == 17)]
        elif tile == 20:
            assert x[i].tolist() == [1, 2, 1, 2, 0, 0, 1, 2, 0, 0, 5]
        else:
            assert x[i].tolist() == [2, 3, 1, 2, 0, 0, 1, 2, 0, 0, 5]
    no_red = replace(o, game_type=o.game_type | 2)
    data = discard_reserves(no_red, tile_safety(no_red))
    assert not data[:, 9].any()
    np.testing.assert_array_equal(data[:, 8] + data[:, 10], 4)


def test_yakuless_open_wait_and_yakuhai_have_the_same_shape_but_different_quotes():
    from dataclasses import replace

    import numpy as np

    from experiments.mahjong_parallel import View

    from .test_hand_forecast import model as forecast
    from .test_open_yaku import pon_offer

    s = forecast(
        "forecast_critic", discard_context=True, yaku_widths=True, tile_safety=True
    )
    for face, live in ((3, 0), (31, 8)):
        t = pon_offer(face)
        assert not View(s).encode(t.observation).candidates[:, -11:].any()
        t.play(1)
        o = t.observation
        index = next(j for j, c in enumerate(o.choices) if c.tiles[0] // 4 == 8)
        encoded = View(s).encode(o)
        rows = encoded.outcomes[encoded.outcomes[:, yd.PARENT] == index + 1]
        assert rows[0, yd.SHANTEN] == 0
        assert np.flatnonzero(rows[0, yd.IMMEDIATE :]).tolist() == [22, 25]
        assert rows[0, yd.IMPROVING : yd.IMMEDIATE].tolist() == [
            2,
            8,
            live // 4,
            live,
            live // 4,
            live,
        ]
        assert encoded.candidates[index, -3:].tolist() == [0, 0, 1]
        # A new visible dora matching the exposed set adds three dora.
        # The non-yaku triplet still cannot score.
        indicator = 9 if face == 3 else 132
        revised = View(s).encode(replace(o, indicators=(*o.indicators, indicator)))
        assert revised.candidates[index, -1] == 4
        if not live:
            assert not revised.outcomes[
                revised.outcomes[:, yd.PARENT] == index + 1, yd.POINTS
            ].any()


def test_discard_reserves_actor_only_and_replay_roundtrip():
    from experiments.mahjong_aux_replay import Example, compress, expand
    from experiments.mahjong_parallel import View

    from .test_hand_forecast import model as forecast

    opts = {"yaku_widths": True, "tile_safety": True, "tile_context": True}
    a = forecast("forecast_critic", **opts)
    b = forecast("forecast_critic", **opts, discard_context=True)
    o = deal([4, 4, 5, 0, 1, 2, 9, 10, 11, 18, 19, 31, 31], [33]).observation
    from dataclasses import replace

    seats = list(o.seats)
    seats[1] = replace(seats[1], reached=True, discards=(18,))
    o = replace(o, seats=tuple(seats))
    e = View(b).encode(o)
    assert e.candidates.shape == (len(o.choices), 57)
    row = expand(compress(Example(e, None, None))).obs
    assert (row.candidates == e.candidates).all()
    x, v = a(a._inputs([o]))
    y, w = b(b._inputs([row]))
    torch.testing.assert_close(x, y, rtol=0, atol=0)
    torch.testing.assert_close(v, w, rtol=0, atol=0)
    # Value can read the hand forecast, but must not train its input projection.
    assert (
        torch.autograd.grad(
            w.sum(), b.actions.reserves.weight, allow_unused=True, retain_graph=True
        )[0]
        is None
    )
    y[0, 0].backward()
    assert b.actions.reserves.weight.grad[:, :8].abs().sum() > 0
    assert b.actions.reserves.weight.grad[:, 8:].abs().sum() > 0
    with torch.no_grad():
        before = b.action_logits([row])
        b.actions.reserves.weight.normal_()
        assert not torch.allclose(before, b.action_logits([row]))
