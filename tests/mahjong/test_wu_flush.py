"""Shared WU flush supervision and the boundary between public and oracle facts."""

from types import SimpleNamespace

import pytest
import torch

from experiments import mahjong_wu_args as opts
from experiments.mahjong_wu_diagnostics import Predictions
from vlm_rl.envs.mahjong import event_forecast as ef
from vlm_rl.envs.mahjong import hand_forecast as hf
from vlm_rl.envs.mahjong import score_forecast, wu_link
from vlm_rl.envs.mahjong.action_tokens import fixed_yaku
from vlm_rl.envs.mahjong.constants import YAKUS
from vlm_rl.envs.mahjong.policy import KINDS
from vlm_rl.envs.mahjong.response_decoder import CARDINALITY

from .test_wu_event_forecast import sets
from .test_wu_scale import cli


def test_run_contract():
    prior = {"critic_mode": "vrpo", "meld_yaku": True}
    assert not opts.evidence_settings(cli(), "vrpo", prior)["flush_profiles"]
    assert opts.evidence_settings(cli(), "vrpo")["flush_profiles"]
    assert not opts.evidence_settings(cli("--no-meld-yaku"), "vrpo")["flush_profiles"]
    with pytest.raises(ValueError, match="new run"):
        opts.evidence_settings(cli("--flush-profiles"), "vrpo", prior)


def profile(*tiles, kans=0):
    events = sets(*tiles, seat=1)
    events[0, :-1:3, CARDINALITY] = 3
    if kans:
        fixed = events[0, : 3 * kans].reshape(kans, 3, -1)
        groups = torch.cat([fixed, fixed[:, :1]], dim=1)
        groups[..., 0] = KINDS.index("ankan")
        groups[:, 0, CARDINALITY] = 4
        events = torch.cat((groups.flatten(0, 1)[None], events[:, 3 * kans :]), dim=1)
    state = torch.zeros(1, 89)
    state[0, 8] = 1
    head = ef.MeldYaku(
        8, flush_profiles=True, outside_profiles=True, concealed_profiles=True
    )
    with torch.no_grad():
        head.concealed.weight.zero_()
        head.concealed.bias.zero_()
        head.outside.weight.zero_()
        head.outside.bias.zero_()
        head.flush.weight.zero_()
        head.flush.bias.zero_()
    pred = head(
        torch.randn(*events.shape[:2], 8),
        torch.randn(1, 4, 8),
        events,
        state,
        hf.possible_yaku(events, include_self=True),
        torch.zeros(1, 34),
    )
    return pred, fixed_yaku(events, state, KINDS, flush_profiles=True)


@pytest.mark.parametrize(
    "tiles, expected",
    [
        (((0, 1, 2),), [0.5, 0.25, 0.25, 0]),
        ((31,), [0.5, 0.25, 0, 0.25]),
        ((4,), [0, 0, 0, 0]),
        ((0, 8, 27, 31), [0.5, 0, 0, 0.5]),
    ],
)
def test_outside_families_follow_public_groups(tiles, expected):
    meld, _ = profile(*tiles)
    p = meld.outside_probs()[0, 1]
    assert p.tolist() == pytest.approx(expected)
    torch.testing.assert_close(p[0], p[1:].sum())
    assert not meld.outside_probs(torch.zeros(1, 4, 1)).any()


def test_outside_labels_retain_flush_and_honor_bits_in_signed_storage():
    def code(*names):
        win = {"yaku": [(YAKUS.index(name), 2) for name in names], "tiles": [0]}
        return ef.settled(win, hf.goals(win))

    codes = torch.tensor(
        [
            [
                code("chanta"),
                code("junchan", "chinitsu"),
                code("honroutou", "shousangen"),
                -1,
            ]
        ],
        dtype=torch.int16,
    )
    assert ef.outside_targets(codes).tolist() == [[1, 2, 3, -1]]
    assert ef.flush_targets(codes)[2].tolist() == [[-1, 0, -1, -1]]
    meld, _ = profile(31)
    _, family, pattern = meld.targets(codes)
    assert family[0, :, 0].tolist() == [0, 0, 1, -1]
    assert pattern.tolist() == [[0, 0, 0, -1]]


def test_value_meld_is_certain_even_if_learned_evidence_is_masked():
    # Seat 1 is south, the round wind is east. West is not a value wind.
    meld, fixed = profile(27, 28, 29, 31)
    assert fixed[0, 1, -7:-5].tolist() == pytest.approx([1 / 3, 3 / 4])
    assert fixed[0, 1, -5:].tolist() == [1, 0, 0, 0, 1]
    masked = meld.inputs(torch.zeros(1, 4, 1))
    assert masked.members[0, 1, :, 1].tolist() == [1, 1, 0, 1]
    assert not masked.members[0, 1, :, 3:5].any()
    assert not meld.flush_probs()[1][0, 1].any()


def test_shared_suit_purity_and_multiple_fixed_suits():
    meld, fixed = profile((10, 11, 12), 14)
    assert fixed[0, 1, -5:].tolist() == [0, 0, 1, 0, 0]
    for scale in (None, torch.full((1, 4, 1), 2.0)):
        either, pure, suit = meld.flush_probs(scale)
        assert suit[0, 1].tolist() == [0, 1, 0]
        p = meld.inputs(scale).members[0, 1, :2, 3:5]
        torch.testing.assert_close(p.sum(-1), either[0, 1].expand(2))
        torch.testing.assert_close(p[:, 1], (either * pure)[0, 1].expand(2))
    meld, _ = profile(31, 0)
    assert meld.inputs().members[0, 1, :2, 3:5].tolist() == [[0.5, 0], [0.5, 0]]
    meld, _ = profile(14, 0)
    assert not meld.inputs().members[0, 1, :, 3:5].any()
    assert not meld.flush_probs()[2][0, 1].any()


@pytest.mark.parametrize("name", ["honitsu", "chinitsu"])
@pytest.mark.parametrize("suit", range(3))
def test_suit_code_is_disjoint_from_patterns_and_handles_legacy_labels(name, suit):
    win = {"seat": 0, "yaku": [(YAKUS.index(name), 3)], "tiles": [suit * 36]}
    code = ef.settled(win, hf.goals(win))
    assert code >> 9 == 20 + suit
    legacy = code & 511
    straight = legacy | ((17 + suit) << 9)
    codes = torch.tensor([[code, legacy, straight, -1]], dtype=torch.int16)
    either, pure, suits = ef.flush_targets(codes)
    assert either.tolist() == [[1, 1, 1, -1]]
    assert pure[0, :3].tolist() == [int(name == "chinitsu")] * 3
    assert suits.tolist() == [[suit, -1, suit, -1]]
    meld, _ = profile(31)
    assert meld.targets(codes)[2].tolist() == [[0, 0, 17 + suit, -1]]
    assert ef.flush_targets(torch.tensor([straight & ~31]))[2].item() == -1


def test_flush_suit_from_only_fixed_tiles_and_straight():
    player = SimpleNamespace(
        chis=[[36 + 4 * i for i in range(low, low + 3)] for low in (0, 3, 6)],
        pons=[],
        ankans=[],
        daiminkans=[],
        chakans=[],
    )
    board = SimpleNamespace(players=[player])
    win = {
        "seat": 0,
        "yaku": [(YAKUS.index("honitsu"), 2)],
        "tiles": [108],
        "concealed": [109],
    }
    assert ef.settled(win, hf.goals(win), board) >> 9 == 21
    win["yaku"].append((YAKUS.index("ittsu"), 1))
    assert ef.settled(win, hf.goals(win), board) >> 9 == 18


def test_low_probability_ranking_retains_calibration_buckets():
    meter = Predictions()
    meter.binary(
        "rare", torch.tensor([0.0001, 0.0008, 0.0625, 1.0]), torch.tensor([0, 1, 1, 1])
    )
    value = meter.report()["rare"]
    assert value["auc"] == 1
    neg, pos = value["histogram"]
    assert neg[0] == pos[0] == pos[1] == pos[15] == 1 and sum(pos) == 3


@pytest.mark.parametrize(
    "tiles, kans, expected",
    [
        ((), 0, [0.5, 0.5, 0.25, 0.25]),
        ((1,), 0, [0.5, 0, 0, 0]),
        ((1, 2), 0, [0, 0, 0, 0]),
        ((1, 2), 1, [0.5, 0, 0, 0]),
        ((1,), 1, [0.5, 0.5, 0.5, 0]),
        ((1, 2), 2, [0.5, 0.5, 0.5, 0]),
        ((1, 2, 3), 3, [0.5, 0, 0, 0]),
    ],
)
def test_concealed_profiles_follow_fixed_sets(tiles, kans, expected):
    pred, _ = profile(*tiles, kans=kans)
    assert pred.concealed_probs()[0, 1].tolist() == expected
    p = pred.concealed_probs(torch.full((1, 4, 1), 2.0))
    torch.testing.assert_close(p[..., 1], p[..., 2:].sum(-1))
    assert not pred.concealed_probs(torch.zeros(1, 4, 1)).any()


def test_concealed_suits_ignore_padding_and_collapse_red():
    ids = torch.tensor([[[0, 5, 39, 48, 57, 32]]], dtype=torch.uint8)
    torch.testing.assert_close(
        ef.concealed_suits(ids) * 14, torch.tensor([[[2.0, 1.0, 1.0, 1.0]]])
    )


def test_metrics_score_unresolved_winning_seats_once():
    events = torch.cat(
        [sets(31, seat=1), sets(0, seat=1), sets(0, seat=1), sets(0, seat=1)]
    )
    events[2:] = 0
    n = len(events)
    state = torch.zeros(n, 89)
    state[:, 8] = 1
    meld = ef.MeldYaku(
        8, flush_profiles=True, outside_profiles=True, concealed_profiles=True
    )(
        torch.rand(n, 4, 8),
        torch.rand(n, 4, 8),
        events,
        state,
        hf.possible_yaku(events, include_self=True),
        torch.zeros(n, 34),
    )
    forecast = SimpleNamespace(
        players=SimpleNamespace(
            meld=meld,
            scores=SimpleNamespace(
                han=torch.zeros(n, 3, 13),
                contribution=torch.zeros(n, 3, 14),
                points=torch.zeros(n, 3, len(score_forecast.POINTS)),
            ),
            tsumo_logits=None,
            later_calls=None,
            yaku_logits=torch.zeros(n, 3, 8),
            yaku_mask=None,
        )
    )
    linked = torch.full((n, wu_link.WIDTH), -1, dtype=torch.int16)
    linked[:, wu_link.CONCEALED_YAKU.start + 1] = torch.tensor([1, 0, 2, 3])
    linked[:, 1199] = 1
    linked[:, 1112:1120] = 0
    linked[:, 1145] = torch.tensor([3, 13, 1, 2])
    linked[:, 1151] = torch.tensor([0, 0, 1, 0])
    linked[:, 1201] = torch.tensor(
        [(20 << 9) | 8 | 2, (20 << 9) | 16, (21 << 9) | 16, -16384 | (1 << 5)]
    )
    meters = Predictions()
    meters.add(
        (torch.zeros(n, 3, 139), torch.zeros(n, 4, 35), torch.zeros(n, 4, 34, 5)),
        linked,
        forecast,
        (
            state,
            torch.zeros(n, 15, 12, dtype=torch.long),
            torch.zeros(n, 1, 4, dtype=torch.long),
        ),
        torch.zeros(n, dtype=torch.long),
    )
    result = meters.report()
    assert "meld_yakuhai" not in result and result["rival_yakuhai"]["n"] == 3
    assert (result["rival_flush"]["positive"], result["rival_flush"]["n"]) == (3, 4)
    assert result["rival_pure_given_flush"]["n"] == 2
    assert result["rival_sangen"]["positive"] == 1
    assert result["rival_honroutou_or_chinroutou"]["positive"] == 1
    assert result["rival_outside"]["n"] == 4
    assert (
        result["rival_sanankou"]["n"] == 4 and result["rival_sanankou"]["positive"] == 1
    )
    assert result["rival_peikou"]["n"] == result["rival_peikou"]["positive"] == 2
    for key in ("rival_iipeiko", "rival_ryanpeikou", "rival_ryan_given_peikou"):
        assert result[key]["n"] == 2 and result[key]["positive"] == 1
    for key in ("rival_pinfu", "rival_yakuman"):
        assert result[key]["n"] == 4 and result[key]["positive"] == 1
    assert result["rival_big_given_sangen"]["n"] == 1
    assert result["rival_big_given_sangen"]["positive"] == 0
    assert result["rival_big_given_suushi"]["n"] == 0
    assert result["rival_big_given_suushi"]["auc"] is None
    assert (
        result["rival_flush_pin"]["n"] == 2
        and result["rival_flush_pin"]["positive"] == 1
    )


@pytest.mark.parametrize("tiles,index", [((31, 32), 0), ((27, 28, 29), 1)])
def test_honor_marginals_follow_one_family_and_one_conditional_type(tiles, index):
    meld, _ = profile(*tiles)
    family, typ = meld.honors.sigmoid().unbind(-1)
    for scale in (None, torch.full((1, 4, 1), 2.0), torch.zeros(1, 4, 1)):
        inputs = meld.inputs(scale)
        probability = inputs.seats[0, 1, 2 * index : 2 * index + 2]
        expected = ef.adjust(family, scale)[0, 1, index]
        torch.testing.assert_close(probability.sum(), expected)
        torch.testing.assert_close(probability[1], expected * typ[0, 1, index])
        torch.testing.assert_close(
            inputs.members[0, 1, : len(tiles), 5 + 2 * index : 7 + 2 * index],
            probability.expand(len(tiles), 2),
        )
    forced, _ = profile(*tiles, 33 if index == 0 else 30)
    assert forced.inputs(torch.zeros(1, 4, 1)).seats[
        0, 1, 2 * index : 2 * index + 2
    ].tolist() == [0.0, 1.0]
    small_only, _ = profile(*tiles, *((0, 1) if index == 0 else (0,)))
    chosen = small_only.inputs().seats[0, 1, 2 * index : 2 * index + 2]
    assert chosen[0] > 0 and chosen[1] == 0
