"""Check the compact two-channel probe against physical draws and normal scoring."""

from dataclasses import replace

import numpy as np
import pytest
import torch

from experiments import mahjong_wu_draw_bench as bench
from vlm_rl.envs.mahjong import hands, policy, prospects
from vlm_rl.envs.mahjong import yaku_distance as yd
from vlm_rl.envs.mahjong.env import PublicMove

from .test_open_yaku import pon_offer
from .test_riichi_kan import deal


def reference(view, discard, *, sums=False):
    seat = view.seats[view.seat]
    melds = [(kind, tiles) for kind, _, _, tiles in seat.melds]
    visible = prospects.visible_tiles(view)
    board = yd._preview(view, melds, False)
    faces = policy.PLAIN_FACE if view.game_type & 2 else policy.FACE
    river = {t // 4 for t in (*seat.discards, discard)}
    hand = set(view.hand) - {discard}

    def score(cards, seen, thrown):
        waits = hands.waits(yd._counts(cards))
        base = np.zeros(yd.WIDTH, np.int32)
        base[yd.FURITEN] = bool(thrown.intersection(waits))
        out = np.zeros(2, np.int32)
        wins = set()
        for row in yd._quotes(base, board, view, list(cards), waits, seen, faces):
            j = row[yd.MODE] - yd.RON
            out[j] = max(out[j], row[yd.POINTS])
            if j == 1:
                wins.add(row[yd.WAIT])
        return out, wins

    result = np.zeros((36, 2), np.int32)
    now, wins = score(hand, visible, river)
    result[34] = now
    for draw in set(range(136)) - visible:
        if faces[draw] in wins:
            continue
        choices = hand | {draw}
        best = np.zeros(2, np.int32)
        for cut in choices:
            value, _ = score(choices - {cut}, visible | {draw}, river | {cut // 4})
            best = np.maximum(best, value)
        f = draw // 4
        result[f] = result[f] + best if sums else np.maximum(result[f], best)
        result[35] += best > now
    return result


def cases():
    # A different cut after drawing 8m gives the dealer a Nine Gates opportunity.
    view = deal([int(x) - 1 for x in "1112234556799"], [33]).observation
    yield view, 33
    seats = list(view.seats)
    seats[0] = replace(seats[0], discards=(6,), reach_discards=(False,))
    yield (
        replace(view, seats=tuple(seats), history=(PublicMove(0, "discard", (6,)),)),
        33,
    )
    for face in (31, 3):
        t = pon_offer(face)
        t.play(1)
        yield t.observation, 8
    yield deal([0, 1, 2, 9, 10, 11, 19, 20, 21, 22, 23, 27, 28], [33]).observation, 33
    yield deal([1, 2, 3, 9, 10, 11, 20, 21, 22, 23, 24, 30, 30], [33]).observation, 33


@pytest.mark.parametrize(
    "device", ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
)
def test_peak_and_unseen_copy_counts(device):
    views, cuts = zip(*cases())
    batch = list(bench.decisions(views))
    arrays = bench.pack(batch)
    base, added, _, prices = (bench.gpu if device == "cuda" else bench.host)(arrays)
    base()
    added()
    if device == "cuda":
        prices = prices.cpu().numpy()
    rows = arrays[0][: len(prices)]
    for i, (view, cut) in enumerate(zip(batch, cuts, strict=True)):
        (idx,) = np.where((rows[:, 113] == i) & (rows[:, 114] == cut))
        disc = next(c.tiles[0] for c in view.choices if c.tiles[0] // 4 == cut)
        idx = idx.item()
        np.testing.assert_array_equal(prices[idx], reference(view, disc))
        if i == 0:
            assert prices[idx, 34, 0] == 180
            assert prices[idx, 7, 0] == 480
            # 40,000 behind, a direct 18,000 or a 24,000 tsumo is short.
            chase = replace(view, scores=(100, 500, 200, 200))
            item = rows[[idx]], np.array([0]), prices[[idx]]
            assert bench.openings([chase], *item) == (1, 1)
            assert bench.openings([view], *item) == (0, 0)
        if i == 1:
            assert prices[idx, 34, 0] == 0
            assert prices[idx, 34, 1] > 0
        if i == 3:
            assert not prices[idx, 34].any()


def test_no_change_after_reach_or_near_exhaustion():
    view, _ = next(cases())
    seat = replace(view.seats[0], reached=True)
    assert not list(
        bench.decisions(
            [replace(view, remaining=4), replace(view, seats=(seat, *view.seats[1:]))]
        )
    )


def test_red_ceiling_and_weight_use_only_available_physical_fives():
    view, _ = list(cases())[-1]
    views = []
    # Same visible count for the first two boards. Only the first still
    # permits the physical red 5m. On the third board all four are public.
    for river in ((17,), (16,), (16, 17, 18, 19)):
        other = replace(
            view.seats[1], discards=river, reach_discards=(False,) * len(river)
        )
        views.append(replace(view, seats=(view.seats[0], other, *view.seats[2:])))
    arrays = bench.pack(list(bench.decisions(views)))
    normal, added, _, prices = bench.host(arrays)
    normal()
    added()
    prices = prices[arrays[0][: len(prices), 114] == 33]
    assert prices[:, 4].tolist() == [[58, 78], [29, 39], [0, 0]]
    assert (prices[0, 35] - prices[1, 35]).tolist() == [1, 1]
    for row, obs in zip(prices, views, strict=True):
        np.testing.assert_array_equal(row, reference(obs, obs.hand[-1]))


def test_price_inputs_match_physical_wins_and_color_order():
    from vlm_rl.envs.mahjong import draw_recovery, wt_batch, wu_suits

    from .test_wu_responses import build_policy

    model = build_policy("--public-interaction")
    examples = list(cases())
    # Identical structural form, but the two cuts keep different red dora.
    twin = deal([0, 1, 2, 3, 4, 4, 5, 6, 7, 8, 23, 23, 23], [29]).observation
    examples.append((twin, 4))
    with wt_batch.feature_backend("cpu", check=True):
        encoded = wt_batch.encode_batch(model, [o for o, _ in examples])
    samples = []
    for row, (obs, face) in zip(encoded, examples, strict=True):
        state = torch.from_numpy(row.state)[None]
        for data in row.choice_draws:
            i = int(row.outcomes[data[0] - 1, yd.PARENT]) - 1
            option = obs.choices[i]
            if option.kind != "discard" or option.tiles[0] // 4 != face:
                continue
            raw = reference(obs, option.tiles[0], sums=True)
            plans = torch.from_numpy(data[1:].reshape(1, 1, 34, 4))
            value, fraction = draw_recovery.price_features(plans, state)
            left = 4 - 4 * state[0, 54:88]
            expected = torch.tensor(raw[:34], dtype=torch.float32) / left[
                :, None
            ].clamp_min(1)
            torch.testing.assert_close(value[0, 0] * 80, expected)
            torch.testing.assert_close(
                fraction[0, 0, 0] * left.sum(), torch.tensor(raw[35]).float()
            )
            suits = wu_suits.View(torch.tensor([[1, 2, 0]]))
            remapped, total = draw_recovery.price_features(
                suits.plans(plans), suits.state(state)
            )
            torch.testing.assert_close(remapped, value[:, :, suits.faces[0]])
            torch.testing.assert_close(total, fraction)
            if obs is twin:
                samples.append(value)
    assert len(samples) >= 2 and not torch.equal(samples[0], samples[1])


def test_red_only_improvement_is_not_applied_to_all_fives():
    from vlm_rl.envs.mahjong import draw_recovery

    from .test_wu_responses import build_policy

    view, _ = list(cases())[-1]
    model = build_policy("--public-interaction")
    for river, average in (
        ((17,), (116 / 3, 52)),
        ((16,), (29, 39)),
        ((17, 18, 19), (58, 78)),
        ((16, 17, 18, 19), (0, 0)),
    ):
        other = replace(
            view.seats[1], discards=river, reach_discards=(False,) * len(river)
        )
        history = tuple(PublicMove(1, "discard", (t,)) for t in river)
        obs = replace(
            view, seats=(view.seats[0], other, *view.seats[2:]), history=history
        )
        row = model.encode(obs)
        data = next(
            x
            for x in row.choice_draws
            if view.choices[row.outcomes[x[0] - 1, yd.PARENT] - 1].kind == "discard"
            and view.choices[row.outcomes[x[0] - 1, yd.PARENT] - 1].tiles[0] // 4 == 33
        )
        plans = torch.tensor(data[1:]).view(1, 1, 34, 4)
        values, _ = draw_recovery.price_features(
            plans, torch.from_numpy(row.state)[None]
        )
        torch.testing.assert_close(values[0, 0, 4] * 80, torch.tensor(average).float())
