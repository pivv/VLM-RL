"""T only uses information its acting seat could observe."""

from dataclasses import replace
from math import comb

import numpy as np
import pytest
import torch

from experiments import mahjong_ppo, mahjong_recipe
from experiments.mahjong_aux_replay import AuxiliaryReplay, Example
from experiments.mahjong_decision_drills import decision_table
from experiments.mahjong_mixed import policy_from_config
from experiments.mahjong_parallel import View
from vlm_rl.envs.mahjong import action_tokens as at
from vlm_rl.envs.mahjong import extra_routes, placement
from vlm_rl.envs.mahjong import yaku_distance as yd
from vlm_rl.envs.mahjong.board import MahjongBoard
from vlm_rl.envs.mahjong.policy import FACE, KINDS
from vlm_rl.envs.mahjong.shape import distance

from .chi_probe import alternatives, offers
from .test_hand_forecast import views
from .test_open_yaku import pon_offer
from .test_riichi_kan import READY, added_kan, after_riichi, deal


def policy(experiment):
    command = mahjong_recipe.command(
        "public_players_forecast_critic", "train", experiment=experiment
    )
    args = mahjong_ppo.parse_args(command[4:])[1]
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(args.seed)
        return policy_from_config(mahjong_ppo.training_config(args)).eval()


@pytest.fixture(scope="module")
def actor():
    return policy("T")


def test_rival_thresholds_match_engine_settlement():
    board = MahjongBoard()
    cases, expected = [], []
    bases = sorted(
        {
            board.compute_basic_score(h, f)[0]
            for h in (1, 2, 3, 4, 5, 6, 8, 11, 13, 26, 39)
            for f in (20, 25, *range(30, 111, 10))
            if h > 1 or f >= 30
        }
    )
    for dealer in range(4):
        board.oya = dealer
        for index in (0, 3, 7, 9):
            board.combo, board.reach_stick = index % 3, index % 2
            first = (dealer - index) % 4
            payments = {
                (r, s): [board.compute_score(r, s, b, True) for b in bases]
                for r in (1, 2, 3)
                for s in (0, r)
            }
            for gap in (-1, 0, 1, 20, 26, 40, 78, 79, 80, 100, 211, 397, 470):
                scores = np.array([500, 500 - gap, 500 - gap, 500 - gap])
                state = torch.zeros(89)
                state[:4] = torch.tensor((scores - 250) / 250)
                state[8 + dealer] = 1
                state[16:19] = torch.tensor(
                    [index / 12, board.combo / 5, board.reach_stick / 4]
                )
                cases.append(state)

                def ahead(sc, r, first=first):
                    return placement.index(sc, r, first) < placement.index(sc, 0, first)

                def threshold(r, s, scores=scores, payments=payments):
                    if ahead(scores, r):
                        return 0
                    return next(
                        int(d[r]) - 10 * board.reach_stick - 3 * board.combo
                        for d in payments[r, s]
                        if ahead(scores + d, r)
                    )

                expected.append([[threshold(r, 0), threshold(r, r)] for r in (1, 2, 3)])
    states = torch.stack(cases)
    got = placement.overtake_thresholds(states, placement.defense_ladder())
    torch.testing.assert_close(got[..., :4], placement.overtake_thresholds(states))
    torch.testing.assert_close(got[..., 4:] * 80, torch.tensor(expected).float())


def test_hit_probabilities_without_replacement_even_before_tenpai():
    u = torch.tensor([[0, 4, 10], [0, 1, 2]])
    got = at.hit_within(u, torch.tensor([[10], [2]]))
    for i, n in enumerate((10, 2)):
        for j, k in enumerate(u[i]):
            for draw in (1, 2, 3):
                m = min(draw, n)
                assert got[i, j, draw - 1].item() == pytest.approx(
                    1 - comb(n - int(k), m) / comb(n, m)
                )
    assert not at.hit_within(torch.zeros(1, 1), torch.zeros(1, 1)).any()


def test_closed_special_does_not_hide_standard_shanten(actor):
    faces = [0, 0, 8, 8, 10, 10, 15, 15, 22, 22, 29, 29, 30]
    t = deal(faces, [2])
    ob = actor.encode(t.observation)
    j = next(
        i
        for i, c in enumerate(t.choices)
        if c.kind == "discard" and c.tiles[0] // 4 == 2
    )
    row = ob.outcomes[ob.outcomes[:, yd.PARENT] == j + 1][0]
    assert row[yd.SHANTEN] == 0
    assert (
        row[yd.STANDARD]
        == distance(np.bincount(faces, minlength=34), standard_only=True)[0]
        > 0
    )


def test_chi_route_uses_exact_suit_and_start():
    # 123p 12s EEE WW with either 123m or 456m fixed.
    counts = tuple(np.bincount([9, 10, 11, 18, 19, 27, 27, 27, 28, 28], minlength=34))

    def routes(first):
        fixed = extra_routes.pack_melds([("chi", [4 * (first + i) for i in range(3)])])
        return dict(
            zip(
                extra_routes.FAMILIES,
                extra_routes.routes(counts, fixed, 0, 0)[34],
                strict=True,
            )
        )

    assert routes(0)["sanshoku_doujun"] == 0
    assert routes(3)["sanshoku_doujun"] > 0
    assert routes(0)["pinfu"] == routes(0)["peikou"] == -1


@torch.inference_mode()
def test_alternative_sequences_are_not_three_melds_in_hand(actor):
    o = next(offers())
    before = actor.encode(o)
    assert not o.seats[o.seat].melds
    assert before.choices[:, 0].tolist() == [2, 3, 3, 3]
    for start, row in enumerate(before.choices[1:]):
        hand = [o.hand[i - 1] // 4 for i in row[2:6] if i]
        assert sorted(hand + [2]) == [start, start + 1, start + 2]
    views = list(alternatives(o))
    for other in views[1:]:
        np.testing.assert_array_equal(before.tokens, actor.encode(other).tokens)
    logits, _ = actor(actor._inputs(views))
    assert torch.isfinite(logits).sum(1).tolist() == [4, 4, 2, 2, 2]
    torch.testing.assert_close(logits[0], logits[1, [0, 3, 2, 1]], atol=1e-5, rtol=1e-5)


def test_pon_holds_two_hand_pointers_then_one_actor_event(actor):
    t = pon_offer(13, [0, 1, 2, 9, 10, 11, 18, 19, 27, 27, 8])
    before = actor.encode(t.observation)
    ids = before.choices[1, 2:6]
    assert (ids > 0).sum() == 2
    assert all(before.tokens[i - 1, 1] in (14, 48) for i in ids if i)
    t.play(1)
    view = t.observation
    after = actor.encode(view)
    event = after.tokens[after.tokens[:, 0] == KINDS.index("pon")]
    assert len(event) == 1 and event[0, 5] == 0 and event[0, 8] == 3
    assert sorted(event[0, 1:4]) == sorted(FACE[x] for x in view.seats[1].melds[0][3])
    assert not np.isin(after.tokens[after.tokens[:, 0] == 1, 1], (14, 48)).any()
    i = next(
        i
        for i, c in enumerate(t.choices)
        if c.kind == "discard" and c.tiles[0] // 4 == 8
    )
    rows = after.outcomes[after.outcomes[:, yd.PARENT] == i + 1]
    assert rows[0, yd.MORE_YAKU + extra_routes.FAMILIES.index("sanshoku_doujun")] == 0


def test_public_counts_kakan_and_double_wind_once():
    o = views()[0]
    assert o.seat == o.dealer == 0
    p = replace(
        o.seats[0],
        melds=(("pon", 1, 0, (108, 109, 110)), ("chakan", 1, 0, (108, 109, 110, 111))),
    )
    # North indicator -> east. One set, double wind and four visible dora.
    x = at.table_facts(replace(o, indicators=(120,), seats=(p, *o.seats[1:])))
    np.testing.assert_allclose(x[2:5], [1, 2 / 5, 4 / 8])


def test_nagashi_furiten_and_kan(actor):
    t = after_riichi(31, north_draw=20)
    before = actor.encode(t.observation)
    assert not before.situation[:2].any()
    assert before.outcomes[0, yd.FURITEN]
    t.play(0)
    assert actor.encode(t.observation).situation[0]
    for table in (after_riichi(27), added_kan()):
        assert actor.encode(table.observation).outcomes.shape[1] == yd.EXTENDED_END
    ob = actor.encode(deal(READY, [33]).observation)
    for i, c in enumerate(ob.choices):
        if c[0] != 1:
            continue
        face = (ob.tokens[c[2] - 1, 1] - 1) % 34
        assert (
            ob.outcomes[ob.outcomes[:, yd.PARENT] == i + 1, yd.NAGASHI]
            == (face in yd.ORPHANS)
        ).all()


def test_riichi_deltas_on_matching_discard_change_with_scores(actor):
    t, _, pair = decision_table(1222, 169, "wait_drill", 1222)
    o = t.observation
    assert t.choices[pair[1]].kind == "riichi"
    row = actor.encode(o).rank_quotes[:, placement.WIDTH :]
    assert not row[pair[0]].any() and row[pair[1]].any()
    assert not row[pair[1], [0, 2, 4, 6]].any()
    last = replace(o, round_index=7, scores=(245, 255, 260, 240))
    late = actor.encode(last).rank_quotes[:, placement.WIDTH :]
    assert not np.allclose(row[pair[1]], late[pair[1]])
    assert not late[pair[0]].any()


@pytest.mark.parametrize("compact", [False, True])
def test_replay_restores_all_t_facts(actor, compact):
    o = View(actor).encode(views()[0])
    buf = AuxiliaryReplay(4, 45, compact=compact)
    buf.add(Example(o, np.zeros(actor.opponents.target_shape, np.int8), None))
    restored = AuxiliaryReplay.restore(buf.state_dict())
    row = restored.rows[0]
    if compact:
        from experiments.mahjong_aux_replay import expand

        row = expand(row)
    for key in ("situation", "outcomes", "rank_quotes"):
        np.testing.assert_array_equal(getattr(o, key), getattr(row.obs, key))


def test_zero_projections_keep_s_logits_and_training_can_use_each_path(actor):
    s = policy("S")
    t = decision_table(1222, 169, "wait_drill", 1222)[0]
    obs = [
        t.observation,
        views()[1],
        added_kan().observation,
    ]
    with torch.no_grad():
        logits, value = actor(actor._inputs(obs))
        old_logit, old_value = s(s._inputs(obs))
    torch.testing.assert_close(logits, old_logit)
    torch.testing.assert_close(value, old_value)
    # T also corrects the post-pass quote when already furiten. Test the added
    # private context on that case separately from equal-input initialization.
    obs[1] = replace(obs[1], temp_furiten=True)
    logits, value = actor(actor._inputs(obs))
    actor.zero_grad(set_to_none=True)
    (-logits.log_softmax(-1).amax(-1).sum() + value.sum()).backward()
    for layer in (
        actor.actor_targets,
        actor.critic_targets,
        actor.actor_situation,
        actor.critic_situation,
        actor.actor_seats,
        actor.critic_seats,
        actor.actions.outcomes.extra,
        actor.actions.riichi_delta,
    ):
        assert torch.isfinite(layer.weight.grad).all()
        assert layer.weight.grad.norm() > 0
    actor.zero_grad(set_to_none=True)


def test_our_furiten_is_private_even_with_nonzero_projection(actor):
    from copy import deepcopy

    p = deepcopy(actor)
    o = views()[1]
    with torch.no_grad():
        p.actor_situation.weight[:, 1].copy_(torch.linspace(-1, 1, 96))
        q = p.encode(replace(o, temp_furiten=True))
        assert q.situation[:2].tolist() == [0, 1]
        assert q.outcomes[0, yd.TEMP] == 1
        _, _, _, pub, counts = p(
            p._inputs([o, q]),
            predictions=True,
            public_predictions=True,
            count_predictions=True,
        )
        torch.testing.assert_close(pub[0], pub[1])
        torch.testing.assert_close(counts[0], counts[1])


def test_declaration_utility_difference_uses_each_payer_and_tie_order():
    # Only the extra riichi han turns a dama ron of 1000 into 2000.
    # Which of the other seats pays determines whether we catch second.
    table = decision_table(1222, 169, "wait_drill", 1222)[0]
    o = replace(table.observation, round_index=7, dealer=3, scores=(250, 280, 320, 150))
    choices = np.array([[1, -1, 4], [1, 1, 4]])
    rows = np.zeros((2, yd.EXTENDED_END), dtype=int)
    rows[:, yd.PARENT] = [1, 2]
    rows[:, yd.MODE] = yd.RON
    rows[:, yd.UNSEEN] = 4
    rows[:, yd.POINTS] = [10, 20]
    delta = placement.riichi_deltas(o, choices, rows, mahjong_recipe.S_UTILITY)
    expected = (mahjong_recipe.S_UTILITY[1] - mahjong_recipe.S_UTILITY[2]) / 50000 / 3
    # Both end regardless of payer (even 32000 - 2000 >= 30000).
    np.testing.assert_allclose(
        delta[1, :4], [0, expected, expected, 1000 / 8000], atol=1e-6
    )
    assert not delta[0].any() and not delta[1, 4:].any()


def test_called_honor_removes_only_discarder_nagashi(actor):
    t = pon_offer(31)
    before = actor.encode(t.observation).situation[2:].reshape(4, 3)
    assert before[3, 0] == 1 and before[0, 1] == 0
    t.play(1)
    after = actor.encode(t.observation).situation[2:].reshape(4, 3)
    np.testing.assert_array_equal(after[:, 0], [1, 1, 1, 0])
    assert after[0, 1] == pytest.approx(1 / 5)
    for i in range(4):
        assert bool(after[i, 0]) == t.board.check_nm((t.turn + i) % 4)


def test_own_forecasts_separate_conditional_yaku_and_future_waits():
    from experiments.mahjong_own_forecast import summarize
    from vlm_rl.envs.mahjong import hand_forecast as hf

    pred = np.zeros(hf.GROSS + 1)
    pred[hf.WIN] = 0.25
    pred[hf.YAKU.start] = 0.125
    pred[hf.WAIT.start] = 1
    win = (1, 2, 5, 2000, 1, *([0] * (len(hf.GOALS) - 1)))
    loss = (0, *([-1] * (len(win) - 1)))
    waits = (1, *([0] * 33))
    rows = [
        (pred, hf.Target(win, 1, 4, waits, (), ())),
        (pred, hf.Target(loss, 0, 0, waits, (), ())),
    ]
    metrics = summarize(rows)
    assert metrics["win"]["auc"] == 0.5
    assert metrics["yaku"]["tanyao"]["given_win"]["predicted"] == 0.5
    assert metrics["yaku"]["tanyao"]["joint"]["predicted"] == 0.125
    assert metrics["future_tenpai"]["candidates"] == 1
    assert metrics["future_wait_top1"] == 1 and metrics["delay_mae"] == 4
