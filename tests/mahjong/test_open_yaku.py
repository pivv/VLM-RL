from dataclasses import replace

import numpy as np
import pytest
import torch

from experiments.mahjong_ppo import minibatch_update, play
from vlm_rl.envs.mahjong import open_yaku
from vlm_rl.envs.mahjong.env import PublicMove
from vlm_rl.envs.mahjong.policy import MahjongPolicy, encode

from .test_riichi_kan import deal, discard_draw


def pon_offer(face, tail=None):
    # Opening the triplet leaves two sequences, a two-sided wait, a wind
    # pair and one surplus terminal. No closed-hand yaku can be assumed.
    east = [4, 4, 5, 5, 6, 7, 8, 10, 11, 16, 19, 20, 30]
    south = [face, face, *(tail or [0, 1, 2, 12, 13, 14, 23, 24, 27, 27, 8])]
    t = deal(east, [face], south)
    discard_draw(t, 0)
    while t.choices[0].kind == "pass" and (t.turn != 1 or t.choices[1].kind != "pon"):
        t.play(0)
    assert t.turn == 1 and t.choices[1].kind == "pon"
    return t


@pytest.mark.parametrize(("face", "yaku"), [(31, 1), (3, 0)])
def test_call_and_open_discard_use_the_same_yaku_check(face, yaku):
    t = pon_offer(face)
    before = t.board.players[1].hand[:]
    # Multiple dora do not give an otherwise yakuless hand a legal win.
    t.board.doras = [face, face]

    def labels():
        return open_yaku.targets(
            t.board, t.observation, encode(t.observation, hand_shape=True)
        )

    expected = labels()
    assert expected.tolist() == [[-1, -1], [1, yaku]]
    assert t.board.players[1].hand == before and not t.board.players[1].pons
    t.play(1)
    assert t.turn == 1 and t.choices[0].kind == "discard"
    drop = next(i for i, c in enumerate(t.choices) if c.tiles[0] // 4 == 8)
    assert labels()[drop].tolist() == [1, yaku]
    t._state.game.mahjong_tiles[55:] = 0
    for seat in (0, 2, 3):
        t.board.players[seat].hand = []
    assert labels()[drop].tolist() == [1, yaku]


def test_far_from_tenpai_is_not_a_negative_yaku_label():
    t = pon_offer(31, [0, 2, 4, 7, 9, 12, 14, 16, 18, 22, 32])
    ob = t.observation
    target = open_yaku.targets(t.board, ob, encode(ob))
    assert target[1].tolist() == [0, -1]
    pred = torch.zeros((1, len(ob.choices), 2), requires_grad=True)
    sum(open_yaku.losses(pred, [target]).values()).backward()
    assert pred.grad[0, 1, 0] > 0 and pred.grad[0, :, 1].count_nonzero() == 0


def test_exhausted_wait_is_not_a_live_yaku_example():
    t = pon_offer(31)
    ob = t.observation
    history = ob.history + tuple(
        PublicMove(2, "discard", (i,))
        for face in (22, 25)
        for i in range(4 * face, 4 * face + 4)
    )
    ob = replace(ob, history=history)
    assert open_yaku.targets(t.board, ob, encode(ob))[1].tolist() == [1, -1]


def test_chi_respects_kuikae_and_open_kan_does_not_peek():
    from types import SimpleNamespace

    from vlm_rl.envs.mahjong.env import Choice

    p = SimpleNamespace(hand=[1, 4, 8, 12, 16])
    # 1m called with 2m+3m. Neither 1m nor 4m may be discarded.
    legal = list(open_yaku.after_call(p, Choice("chi", (0, 4, 8))))
    assert legal == [[1, 12]]
    p.hand = [1, 2, 3, 16]
    assert list(open_yaku.after_call(p, Choice("daiminkan", (0, 1, 2, 3)))) == [[16]]


@pytest.mark.parametrize("opponents", [False, True])
def test_open_prediction_trains_on_all_legal_options(opponents):
    threads = torch.get_num_threads()
    try:
        torch.set_num_threads(1)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(1222)
            policy = MahjongPolicy(
                hand_shape=True, opponent_aux=opponents, call_aux=True
            )
            supervision = {}
            paths, _ = play(
                policy,
                [799],
                start="tenpai",
                round_rewards=True,
                supervision=supervision,
            )
            before = policy.open_hand.predict[-1].weight.detach().clone()
            info = minibatch_update(
                policy,
                torch.optim.Adam(policy.parameters()),
                paths,
                1,
                128,
                0.95,
                supervision=supervision,
                aux_weight=0.1 if opponents else 0.0,
                call_weight=0.1,
            )
            assert info["aux_open_yaku"] > 0 and info["aux_open_ready"] > 0
            assert np.isfinite(list(info.values())).all()
            assert not torch.equal(before, policy.open_hand.predict[-1].weight)
            assert policy.open_hand.bias.weight.count_nonzero() > 0
    finally:
        torch.set_num_threads(threads)


def test_only_the_yaku_path_can_change_a_pon_without_changing_value():
    from experiments.mahjong_decisions import direct_effects

    with torch.random.fork_rng(devices=[]), torch.no_grad():
        torch.manual_seed(9)
        model = MahjongPolicy(width=8, layers=1, call_aux=True).eval()
        offer = pon_offer(31).observation
        inputs = model._inputs([offer])
        model.response[-1].weight.zero_()
        model.response[-1].bias.fill_(-0.5)
        model.open_hand.predict[-1].weight.zero_()
        model.open_hand.predict[-1].bias.zero_()
        before, value = model(inputs)
        assert before.argmax() == 0
        model.open_hand.bias.weight[0, 1] = 4
        after, adjusted = model(inputs)
        assert after.argmax() == 1
        torch.testing.assert_close(value, adjusted)
        effects = direct_effects(model, [offer])
        assert effects["yaku_only"]["pon"]["changed"] == 1
        torch.testing.assert_close(model(inputs)[0], after)


def test_open_yakuless_wait_can_become_toitoi_without_losing_tenpai():
    # Recreate the 1m/3p pon and 68p 777s CC wait from seed 1000060044,
    # with a short sequence of intervening discards. C is the red dragon.
    from .test_riichi_kan import kinds

    east = [4, 4, 5, 5, 6, 7, 8, 10, 11, 16, 19, 20, 30]
    south = [0, 0, 9, 11, 11, 14, 16, 24, 24, 24, 33, 33, 32]
    t = deal(east, [0, 25, 29, 11, 31, 22, 2, 14], south)

    def offer():
        while t.choices[0].kind == "pass" and (t.turn != 1 or "pon" not in kinds(t)):
            t.play(0)
        assert t.turn == 1 and kinds(t) == ["pass", "pon"]

    def discard(face):
        assert t.turn == 1
        i = next(
            i
            for i, c in enumerate(t.choices)
            if c.kind == "discard" and c.tiles[0] // 4 == face
        )
        label = open_yaku.targets(t.board, t.observation, encode(t.observation))[i]
        t.play(i)
        return label.tolist()

    discard_draw(t, 0)
    offer()
    t.play(1)
    discard(32)
    for seat in (2, 3, 0):
        discard_draw(t, seat)
    offer()
    assert open_yaku.targets(t.board, t.observation, encode(t.observation))[
        1
    ].tolist() == [1, 0]
    t.play(1)
    assert discard(9) == [1, 0]
    for seat in (2, 3, 0):
        discard_draw(t, seat)
    while t.choices[0].kind == "pass":
        t.play(0)
    assert discard(16) == [1, 1]
    assert set(t.board.players[1].waiting_type) == {14, 33}


def test_pon_diagnostics_use_the_wind_of_the_acting_seat():
    from experiments.mahjong_decisions import pon_group

    assert pon_group(pon_offer(3).observation) == "suited"
    assert pon_group(pon_offer(31).observation) == "yakuhai"
    ob = pon_offer(29).observation
    assert ob.seat == 1 and ob.dealer == 0
    assert pon_group(ob) == "other_wind"  # West when South during East
    assert pon_group(replace(ob, dealer=3)) == "yakuhai"
    assert pon_group(replace(ob, round_index=8)) == "yakuhai"


def test_oracle_probe_only_replaces_known_yaku_predictions():
    from experiments.mahjong_decisions import call_probe

    with torch.random.fork_rng(devices=[]), torch.no_grad():
        torch.manual_seed(5)
        model = MahjongPolicy(width=8, layers=1, call_aux=True).eval()
        model.response[-1].weight.zero_()
        model.response[-1].bias.fill_(-1.5)
        model.open_hand.predict[-1].weight.zero_()
        model.open_hand.predict[-1].bias.zero_()
        model.open_hand.bias.weight[0, 1] = 4
        examples = []
        for face, category in ((31, "with_yaku"), (3, "no_yaku")):
            t = pon_offer(face)
            ob = t.observation
            known = open_yaku.targets(t.board, ob, encode(ob))[:, 1]
            examples.append((ob, known, "pon", category))
        result = call_probe(model, examples)
        assert result["auc"] == 0.5
        assert result["candidates"] == 2
        assert result["offers"]["pon.with_yaku.takes"] == 0
        assert result["oracle_yaku_only"]["changed"] == 1
        assert result["oracle_yaku_only"]["pon.with_yaku.takes"] == 1
        assert result["oracle_yaku_only"]["pon.no_yaku.takes"] == 0


def test_branching_keeps_original_and_can_follow_a_yaku_line():
    from experiments.mahjong_call_comparison import fork_offer, settle, summarize
    from experiments.mahjong_pairs import wall_id
    from experiments.mahjong_wind_probe import wind_offer

    with torch.random.fork_rng(devices=[]), torch.inference_mode():
        torch.manual_seed(17)
        policy = MahjongPolicy(width=8, layers=1, call_aux=True).eval()
        t = wind_offer(1111, 1, 28)
        assert fork_offer(wind_offer(1111, 2, 28), policy)[0]["yaku"] == 0
        before = t.observation
        row, arms = fork_offer(t, policy)
        assert row["yaku"] == 1
        assert all(wall_id(a) == wall_id(t) for a in arms.values())
        assert not arms["pass"].board.players[1].pons
        assert arms["call"].board.players[1].pons
        row.update(seed=1111)
        rows = []
        settle(policy, [(row, arms)], rows)
        result = summarize(rows)
        assert result["offers"] == 1 and result["seeds"] == 1
        diff = row["keep"]["points"] - row["pass"]["points"]
        assert result["keep"]["ci95"] == [diff, diff]
        assert t.observation == before and not t.board.players[1].pons


def test_score_readout_has_disjoint_walls_and_no_test_outcome_features():
    from experiments.mahjong_call_probe import evaluate

    def row(seed, yaku):
        return {
            "seed": seed,
            "yaku": yaku,
            "single": True,
            "log_odds": -3.0,
            "p_ready": 0.9,
            "p_yaku": 0.5,
            "kind": "chi",
            "policy_called": False,
            "call": {"points": 100 if yaku else -100},
            "pass": {"points": 0},
        }

    train = [row(1, 0), row(1, 1)]
    test = [row(2, 0), row(2, 1), dict(row(2, 0), single=False)]
    with pytest.raises(ValueError):
        evaluate(train, train)
    result = evaluate(train, test)
    assert result["test"] == 2
    assert result["checker"]["mean_vs_ppo"] == 50
    assert result["checker_guarded"]["changed"] == 1
    assert result["predicted_guarded"]["changed"] == 0
    test[1]["call"]["points"] = -200
    changed = evaluate(train, test)
    assert changed["checker"]["takes"] == result["checker"]["takes"] == 1
    assert changed["checker"]["mean_vs_ppo"] == -100


def test_checked_call_only_within_support_and_reverts_when_uncertain():
    from experiments.mahjong_call_probe import choose_call

    # The columns are intercept, pon, call log odds, conditional yaku.
    models = np.array([[-1.0, 0, 0, 2.0], [-2.0, 0, 0, 4.0]])
    logits = torch.tensor([0.0, -3.0])
    yes, no = pon_offer(31), pon_offer(3)
    assert choose_call(yes, logits, 0, models) == 1
    assert choose_call(no, -logits, 1, models) == 0
    no_decision = np.vstack((models, -models))
    for base in (0, 1):
        assert choose_call(yes, logits, base, no_decision) == base
    far = pon_offer(31, [0, 2, 4, 7, 9, 12, 14, 16, 18, 22, 32])
    assert choose_call(far, logits, 0, -models) == 0
    yes.play(1)
    assert choose_call(yes, logits, 0, models) == 0
