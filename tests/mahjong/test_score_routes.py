"""WQ. Observable scoring evidence, relative rank opportunities, compact yaku heads."""

from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch

from experiments.mahjong_curriculum import endgame_table
from experiments.mahjong_parallel import View
from vlm_rl.envs.mahjong import hand_forecast as hf
from vlm_rl.envs.mahjong import overtake, placement
from vlm_rl.envs.mahjong import score_forecast as sf
from vlm_rl.envs.mahjong import yaku_distance as yd
from vlm_rl.envs.mahjong.action_tokens import fixed_yaku
from vlm_rl.envs.mahjong.board import MahjongBoard
from vlm_rl.envs.mahjong.constants import PAD_HAND
from vlm_rl.envs.mahjong.env import PublicMove
from vlm_rl.envs.mahjong.policy import KINDS, encode

from .test_riichi_kan import READY, deal, discard_draw
from .test_t_inputs import policy


@pytest.fixture(scope="module")
def wq():
    return policy("WQ")


def event(seat, kind, face):
    tiles = (
        tuple(4 * (face + j) for j in range(3))
        if kind == "chi"
        else tuple(4 * face + j for j in range(3 if kind == "pon" else 4))
    )
    return PublicMove(seat, kind, tiles, called=1, source=(seat - 1) % 4)


@pytest.mark.parametrize(
    "sets,han,limit",
    [
        ([("pon", 31)], 1, False),
        ([("pon", 31), ("chakan", 31)], 1, False),
        ([("pon", 27)], 2, False),
        ([("pon", 28)], 0, False),
        ([("pon", 4)], 0, False),
        ([("chi", 0), ("chi", 3), ("chi", 6)], 1, False),
        ([("chi", 1), ("chi", 10), ("chi", 19)], 1, False),
        ([("pon", 0), ("pon", 9), ("pon", 18)], 2, False),
        ([("pon", 0), ("pon", 1), ("pon", 2), ("pon", 3)], 2, False),
        ([("ankan", 0), ("ankan", 1), ("ankan", 2)], 4, False),
        ([("pon", 31), ("pon", 32), ("pon", 33)], 0, True),
        ([("pon", 27), ("pon", 28), ("pon", 29), ("pon", 30)], 0, True),
    ],
)
def test_public_only_fixed_yaku(sets, han, limit):
    view = deal(READY, [33]).observation
    # The player at relative position three is East. 5m is dora.
    view = replace(
        view,
        dealer=3,
        round_index=0,
        indicators=(12,),
        history=tuple(event(3, k, f) for k, f in sets),
    )
    obs = encode(view, rank_forecast=True, grouped_responses=True)
    events = torch.tensor(obs.tokens[None, PAD_HAND:])
    facts = fixed_yaku(events, torch.tensor(obs.state[None]), KINDS)[0]
    assert not facts[:3].any()
    assert facts[3].tolist() == pytest.approx(
        [float(bool(han or limit)), han / 13, float(limit)]
    )


def test_wait_routes_follow_engine_for_all_seats_methods_and_ties():
    board = MahjongBoard()
    states, truth, rows = [], [], []
    for dealer in range(4):
        board.oya = dealer
        for index in (0, 2, 5, 7, 9):
            board.combo, board.reach_stick = index % 3, index % 2
            first = (dealer - index) % 4
            for diff in (0, 1, 32, 79, 80, 81, 99, 129, 161):
                scores = torch.tensor([250, 250 + diff, 270, 249])
                state = torch.zeros(89)
                state[:4] = (scores - 250) / 250
                state[dealer + 8] = 1
                state[16:19] = torch.tensor(
                    [index / 12, board.combo / 5, board.reach_stick / 4]
                )
                states.append(state)
                cases, expected = [], []
                for h, f in (
                    (1, 30),
                    (2, 25),
                    (3, 30),
                    (3, 40),
                    (5, 30),
                    (8, 30),
                    (13, 0),
                    (26, 0),
                ):
                    basic = board.compute_basic_score(h, f)[0]
                    for mode, source in ((yd.RON, 1), (yd.TSUMO, 0)):
                        r = torch.zeros(yd.WIDTH, dtype=torch.long)
                        r[yd.MODE], r[yd.UNSEEN] = mode, 1
                        r[yd.POINTS] = int(
                            board.compute_score(0, source, basic, False)[0]
                        )
                        cases.append(r)

                        def crossed(
                            seat, payer, first=first, scores=scores, basic=basic
                        ):
                            def ahead(v):
                                return placement.index(v, 0, first) < placement.index(
                                    v, seat, first
                                )

                            final = scores + torch.tensor(
                                board.compute_score(0, payer, basic, True)
                            )
                            return not ahead(scores) and ahead(final)

                        expected.append(
                            [
                                [
                                    mode == yd.RON and crossed(k, k),
                                    mode == yd.RON and crossed(k, k % 3 + 1),
                                    mode == yd.TSUMO and crossed(k, 0),
                                ]
                                for k in range(1, 4)
                            ]
                        )
                truth.append(expected)
                rows.append(torch.stack(cases))
    targets = placement.overtake_thresholds(torch.stack(states))
    ok, _ = overtake.waits(torch.stack(rows), targets)
    torch.testing.assert_close(ok, torch.tensor(truth))


def test_fixed_quotes_win_over_model_and_missing_methods_do_not_backfill():
    rows = torch.zeros(1, 7, yd.WIDTH, dtype=torch.long)
    rows[..., yd.PARENT] = torch.tensor([1, 1, 1, 2, 3, 4, 5])
    rows[..., yd.KNOWN] = 1
    rows[..., yd.MODE] = torch.tensor(
        [yd.RON, yd.RON, yd.TSUMO, yd.TSUMO, yd.UNKNOWN, yd.RON, yd.UNKNOWN]
    )
    rows[..., yd.POINTS] = torch.tensor([10, 80, 40, 80, 0, 320, 0])
    rows[..., yd.UNSEEN] = torch.tensor([3, 1, 2, 1, 0, 1, 0])
    rows[0, 5, yd.FOLLOWUP] = 4
    rows[0, 6, yd.SHANTEN] = 1
    targets = torch.tensor([[[80, 40, 80, 60], [190, 95, 190, 140], [0, 0, 0, 0]]]) / 80
    pts = torch.full((1, 5, len(sf.POINTS)), -torch.inf)
    pts[..., sf.POINTS.index(8000)] = 0
    pts[..., sf.POINTS.index(16000)] = 0
    scores = SimpleNamespace(points=pts.requires_grad_())
    x = overtake.candidate_features(
        rows,
        targets,
        scores,
        torch.ones((1, 5), dtype=torch.bool),
        torch.ones((1, 5, 6)),
        torch.zeros((1, 5, 16)),
    )[0]
    assert not x.requires_grad
    assert x[0, :3].tolist() == [0.25, 0.25, 0]
    assert x[0, 9:12].tolist() == [1, 1, 1]
    assert x[1, :3].tolist() == [0, 0, 1]
    assert x[1, 9:12].tolist() == [1, 0, 1]
    assert not x[2, :9].any()
    assert x[2, 9:12].tolist() == [1, 0, 0]
    # A pon's unresolved follow-up cannot fix the choice on our behalf.
    torch.testing.assert_close(x[3], x[4])
    assert x[4, :9].tolist() == [1, 1, 1, 0.5, 0, 0.5, 0, 0, 0]


def test_identical_ron_points_different_payer_and_both_encoders(wq):
    t, _ = endgame_table(56, 169, False, 0, scenario="close")
    first = t.observation
    t.play(0)
    discard_draw(t, 0)
    discard_draw(t, 1)
    while t.turn != 0:
        t.play(0)
    second = t.observation
    assert first.win.points == second.win.points == 1300
    assert (first.win.source, second.win.source) == (3, 1)
    obs = [View(wq).encode(x) for x in (first, second)]
    inputs = wq._inputs(obs)
    actor = wq.actor_decoder.forecast.overtake
    critic = wq.critic_forecast.early.overtake
    seen = []
    hooks = [
        layer.register_forward_pre_hook(lambda m, x: seen.append(x[0]))
        for layer in (actor, critic)
    ]
    try:
        logits, v, q = wq(inputs, action_values=True)
    finally:
        for h in hooks:
            h.remove()
    assert len(seen) == 2 and actor.weight is not critic.weight
    torch.testing.assert_close(*seen)
    assert not seen[0].requires_grad
    assert seen[0][:, 1, -3:].tolist() == [[0, 0, 0], [1, 0, 0]]
    assert not seen[0][:, 0, -3:].any()
    wq.zero_grad(set_to_none=True)
    (logits[:, 1].sum() + v.sum() + q[:, 1].sum()).backward()
    assert actor.weight.grad.norm() > 0 and critic.weight.grad.norm() > 0
    assert all(p.grad is None for p in wq.hand_observer.parameters())
    wq.zero_grad(set_to_none=True)


def test_compact_heads_ignore_legacy_composite_labels(wq):
    obs = wq.encode(deal(READY, [33]).observation)
    assert obs.previous is None
    assert wq.hand_observer.predict[-1].out_features == hf.WAIT_LOGITS.stop - 3
    p = wq(wq._inputs([obs]), observer_only=True)[-1]
    assert p.players.yaku_logits.shape == (1, 3, 8)
    a = int(torch.where(p.active[0])[0][0])

    def label(val):
        goals = (0,) * 7 + (val,) * 3
        return hf.Target(
            (1, 3, 1, 3900, *goals),
            0,
            0,
            (0,) * 34,
            (0,) * 3,
            (0,) * 3,
            opponent_results=((1, *goals),) * 3,
            released=(0, 0, 0),
        )

    zero, one = label(0), label(1)
    x, y = (hf.losses(p, [a], [lab], rare_yaku_weight=2) for lab in (zero, one))
    torch.testing.assert_close(x, y)
    with torch.no_grad():
        kept = hf.selected(p, [obs], torch.tensor([a]))
    stats = hf.metrics(kept, {("forecast", id(obs)): zero}, goals=hf.SINGLE_GOALS)
    assert "forecast.opponent.honitsu.brier" in stats
    assert all(g not in key for g in hf.GOALS[7:] for key in stats)


@torch.no_grad()
def test_distance_columns_reach_matching_settled_yaku_only(wq):
    from copy import deepcopy

    from vlm_rl.envs.mahjong.constants import YAKUS

    observer = deepcopy(wq.hand_observer)
    sample = wq.encode(deal(READY, [33]).observation)
    details = wq(wq._inputs([sample]), observer_only=True)[-1].details
    # Each action changes exactly one route. Check the names against the
    # settlement labels independently of the readout's column definitions.
    labels = [
        "tanyao",
        "haku",
        "toitoi",
        "chiitoitsu",
        "kokushi musou",
        "honitsu",
        "chinitsu",
        "pinfu",
        "junchan",
        "ittsu",
        "sanshoku doujun",
        "sanshoku doukou",
        "ryanpeikou",
        "sanankou",
        "shousangen",
        "daisangen",
    ]
    n = len(labels)
    rows = torch.zeros(1, n, yd.EXTENDED_END, dtype=torch.long)
    rows[0, :, yd.PARENT] = torch.arange(1, n + 1)
    rows[..., yd.KNOWN] = 1
    rows[..., yd.POSSIBLE : yd.SHAPE] = 1
    suits = rows[0, :, yd.WIDTH : yd.IMPROVING].view(n, 3, len(yd.ROUTES), 2)
    suits[:, :, :2, 1] = 1
    for i, name in enumerate(labels):
        if i < 5:
            rows[0, i, yd.DIST + i] = 1
        elif i < 7:
            suits[i, :, i - 5, 0] = torch.tensor([4, 1, 3])
        else:
            rows[0, i, yd.MORE_YAKU + i - 7] = 1
        win = {
            "yaku": [(YAKUS.index(name), 1)],
            "yakuman": name == "daisangen",
            "kind": "ron",
        }
        assert (*hf.goals(win)[:7], *hf.finish(win)) == tuple(
            j == i for j in range(n + 1)
        )

    observer.distance_weight[:] = torch.tensor([1.0, 0.0])
    raw = torch.zeros(1, n, observer.predict[-1].out_features)
    detail = details._replace(finish=torch.zeros(1, n, len(hf.FINISH)))
    raw, detail = observer.apply_distances(raw, detail, rows)
    torch.testing.assert_close(
        torch.cat((raw[0, :, hf.YAKU.start : hf.YAKU.start + 7], detail.finish[0]), -1),
        torch.eye(n, n + 1),
    )


@torch.no_grad()
def test_no_legacy_composite_leaks_into_decision_inputs(wq):
    obs = wq.encode(deal(READY, [33]).observation)
    outcomes = obs.outcomes.copy()
    routes = outcomes[:, yd.WIDTH : yd.IMPROVING].reshape(
        len(outcomes), 3, len(yd.ROUTES), 2
    )
    routes[:, :, 2:] = 7
    assert (outcomes != obs.outcomes).any()
    inputs = wq._inputs([obs, replace(obs, outcomes=outcomes)])
    for output in wq(inputs, action_values=True):
        torch.testing.assert_close(output[0], output[1])


@torch.no_grad()
def test_wall_dora_and_special_win_quotes_reach_the_three_towers(wq):
    from vlm_rl.envs.mahjong.env import decision_view

    from .test_riichi_kan import after_riichi

    kan = after_riichi(27)
    kan.play(1)
    views = [kan.observation]
    for t in (after_riichi(20), after_riichi(31, north_draw=20)):
        t.board.remain_tile_num = 0
        v = t.observation
        payer = v.win.source
        kind = "tsumo" if payer == t.turn else "ron"
        quote = t.board.compute_agari_availables(
            t.turn, payer, t.board.agari_tile, kind
        )[0]
        views.append(
            decision_view(t.board, t.turn, ("agari", t.turn, quote), history=v.history)[
                0
            ]
        )
    for v, tag in zip(views, [4, 5, 6], strict=True):
        assert tag in v.win.yaku
    # North indicator, three East tiles, no red fives.
    last = replace(deal(READY, [33]).observation, indicators=(4 * 30,))
    views.append(last)
    obs = [wq.encode(v) for v in views]
    seen = {}

    def save(layer, inputs):
        seen.setdefault(layer, inputs[0])

    state_readers = {
        wq.public_state: 3,
        wq.hand_observer.status: 19,
        wq.state: 3,
        wq.critic_inputs.state: 3,
    }
    actions = (wq.hand_observer.actions, wq.actions, wq.critic_features.actions)
    readers = [
        *state_readers,
        *(m.outcomes.project for m in actions),
        *(m.reserves for m in actions),
    ]
    hooks = [m.register_forward_pre_hook(save) for m in readers]
    try:
        wq(wq._inputs(obs), action_values=True)
    finally:
        for h in hooks:
            h.remove()
    wall = torch.tensor([v.remaining / 70 for v in views])
    for layer, column in state_readers.items():
        torch.testing.assert_close(seen[layer][:, column], wall)
    for m in actions:
        flags = seen[m.outcomes.project][
            :3, :, yd.TYPES - yd.DIST + 4 : yd.TYPES - yd.DIST + 7
        ]
        torch.testing.assert_close(flags.amax(1), torch.eye(3))
        reserves = seen[m.reserves][3, :, -3:] * m.reserve_scale[-3:]
        assert [1.0, 0.0, 2.0] in reserves.tolist()
        assert [0.0, 0.0, 3.0] in reserves.tolist()


def test_outside_includes_closed_honroutou_seven_pairs():
    from vlm_rl.envs.mahjong import extra_routes as er
    from vlm_rl.envs.mahjong.constants import YAKUS

    def rows(cards, sets=()):
        counts = tuple(cards.count(i) for i in range(34))
        return er.routes(counts, er.pack_melds(sets), 0, 0)[:, er.OUTSIDE]

    tiles = [0, 0, 8, 8, 9, 9, 17, 17, 18, 18, 26, 26, 30]
    assert rows(tiles)[34] == 0
    assert rows([*tiles, 4])[4] == 0
    assert rows([*tiles, 4])[0] == 1
    assert rows(tiles[3:], [("chi", [4, 8, 12])])[34] == -1
    win = {
        "yakuman": False,
        "yaku": [(YAKUS.index(y), 2) for y in ("honroutou", "chiitoitsu")],
    }
    assert hf.goals(win)[3] and hf.finish(win)[er.OUTSIDE]


def test_same_improving_faces_can_leave_different_waits():
    from experiments.mahjong_wait_change_probe import branches, measure, tied_upgrades
    from vlm_rl.envs.mahjong.shape import distance

    # From a recorded one-shanten position. Both choices take 1s, 4s, 7s.
    tiles = [9, 19, 20, 22, 23, 24, 24, 25, 25, 25, 26, 26, 30, 30]
    before = [tiles.count(i) for i in range(34)]
    left = [4 - n for n in before]
    left[18] = 2
    left[24] = 1
    choices = {}
    for discard in (22, 25):
        h = before.copy()
        h[discard] -= 1
        s, mask = distance(h)
        assert s == 1 and mask == sum(1 << i for i in (18, 21, 24))
        choices[discard] = mask
    rows = measure(choices, before, left, set(), "ready")
    assert rows[22]["mean"] == pytest.approx(12 / 7)
    assert rows[25]["mean"] == pytest.approx(40 / 7)
    # 4s has already been drawn once. Its three unseen copies and the
    # other two waits give six. One river conflict blocks the entire ron.
    draw = before.copy()
    draw[25] -= 1
    _, lines = next(branches(draw, left, {18}, [21]))
    assert lines == [(9, (18, 21, 24), 6, True)]
    brute = measure(choices, before, left, set(), "widen")
    assert tied_upgrades(choices, before, left) == {
        k: v["upgrades"] for k, v in brute.items()
    }


def test_sanshoku_draw_weight_changes_with_visible_tiles():
    from experiments.mahjong_changes import approaches
    from vlm_rl.envs.mahjong.shape import distance

    # 123m 123p 12s EEE 9m 9p. The two nines and 3s improve this route.
    cards = [0, 1, 2, 9, 10, 11, 18, 19, 27, 27, 27, 8, 17]
    hand = tuple(cards.count(i) for i in range(34))
    left = [4 - n for n in hand]
    s, useful = distance(hand)
    assert s == 1
    all_draws, shared = approaches(hand, (), (0, 0), left, useful)
    assert all_draws[1] == shared[1] == 10
    left[20] = 0
    reduced, shared = approaches(hand, (), (0, 0), left, useful)
    assert reduced[1] == shared[1] == 6


def test_ron_contrast_is_within_seat_and_only_for_unconfirmed_tiles():
    import numpy as np

    from vlm_rl.envs.mahjong import opponents as op

    labels = np.full(op.TARGET_SHAPE, -1, dtype=np.int8)
    labels[:, 0] = [1, 0, 1]
    labels[:, 35:38] = [1, 0, 0]
    labels[2, 36:38] = -1
    safety = np.zeros((PAD_HAND, 3), np.int8)
    safety[2, 0] = 1
    z = torch.zeros((1, *labels.shape), requires_grad=True)
    assert "ron_pair" not in op.losses(z, [labels])
    op.losses(z, [labels], ron_safety=[safety])["ron_pair"].backward()
    assert z.grad.count_nonzero() == 2
    assert z.grad[0, 0, 35] < 0 < z.grad[0, 0, 36]


def test_wq_changes_only_replace_the_width_slot_and_keep_both_directions(wq):
    from collections import Counter

    from experiments.mahjong_changes import ChangeReview, switches

    tiles = [19 if f == 18 else 21 if f == 19 else f for f in READY]
    t = deal(tiles, [22])
    view = t.observation
    o = wq.encode(view)
    by_face = {
        c.tiles[0] // 4: i
        for i, c in enumerate(view.choices)
        if c.kind == "discard" and o.choices[i, 0]
    }
    keep, switch = by_face[22], by_face[19]
    assert ("widen", switch) in set(switches(view, o, keep))
    assert ("widen", switch) in set(switches(view, o, switch))
    review = ChangeReview(1)
    review.mix_common = True
    review.observe(t, o, switch)
    old = SimpleNamespace(kind="tactics_wide")
    forced = SimpleNamespace(kind="tactics_riichi")
    counters = Counter()
    assert review.replace_width(old, {id(o)}, counters) is old
    assert review.replace_width(forced, set(), counters) is forced
    root = review.replace_width(old, set(), counters)
    assert root.kind == "change_widen" and root.obs_id == id(o)
    assert root.actions == (keep, switch)
    assert root.table is not t
    assert not list(switches(replace(view, drawn=False), o, switch))


def test_wq_dead_wait_and_new_rank_target_have_priority(wq):
    from collections import Counter

    from experiments.mahjong_changes import ChangeReview

    tiles = [19 if f == 18 else 21 if f == 19 else f for f in READY]
    t = deal(tiles, [22])
    v = t.observation
    o = wq.encode(v)
    by_face = {
        c.tiles[0] // 4: i
        for i, c in enumerate(v.choices)
        if c.kind == "discard" and o.choices[i, 0]
    }
    keep, switch = by_face[22], by_face[19]
    state = o.state.copy()
    state[1] = 0.5
    for tag in ("revive", "enable", "overtake"):
        rows = o.outcomes.copy()
        same = rows[:, yd.PARENT] == keep + 1
        changed = rows[:, yd.PARENT] == switch + 1
        rows[same, yd.POINTS] = 10
        rows[changed, yd.POINTS] = 180
        if tag != "overtake":
            rows[same, yd.MODE] = yd.UNKNOWN
        rows[same, yd.IMPROVING + 1] = int(tag != "revive")
        sample = replace(o, state=state, outcomes=rows)
        review = ChangeReview(2)
        review.mix_common = False
        review.observe(t, sample, switch)
        root = review.replace_width(
            SimpleNamespace(kind="tactics_narrow"), set(), Counter()
        )
        assert root.kind == "change_" + tag
        assert root.actions == (keep, switch)


@pytest.mark.parametrize("compact", [True, False])
def test_uncertain_ron_sampling_preserves_budget_and_restores_fifo(wq, compact):
    import numpy as np

    from experiments.mahjong_aux_replay import AuxiliaryReplay, Example
    from vlm_rl.envs.mahjong import opponents as op

    obs = wq.encode(deal(READY, [33]).observation)
    obs = replace(obs, safety=np.zeros_like(obs.safety))
    y = np.full(wq.opponents.target_shape, -1, np.int16)
    assert op.has_turns(y.shape[1])
    y[0, 0] = 1
    y[0, 35:37] = [1, 0]
    safe = obs.safety.copy()
    safe[1, 0] = 1
    buf = AuxiliaryReplay(2, 9, compact=compact)
    buf.add(Example(obs, y, None))
    easy = Example(replace(obs, safety=safe), y, None)
    buf.add(easy)
    assert buf.uncertain_ron.tolist() == [True, False]
    np.testing.assert_allclose(buf.probabilities(), [0.5, 0.5])
    np.testing.assert_allclose(buf.probabilities(focus_ron=True), [0.55, 0.45])
    restored = AuxiliaryReplay.restore(buf.state_dict())
    np.testing.assert_allclose(restored.probabilities(focus_ron=True), [0.55, 0.45])
    restored.add(easy)
    np.testing.assert_allclose(restored.probabilities(focus_ron=True), [0.5, 0.5])


def test_adjacent_and_actual_wait_safety_reach_both_decision_towers(wq):
    # 12s waiting for 3s. Opposite declared first. Next then discarded 3s.
    # It is safe against those two players but remains our legal ron.
    table = deal(READY, [33])
    view = table.observation
    seats = list(view.seats)
    for seat, tile in ((2, 16), (1, 80)):
        seats[seat] = replace(
            seats[seat],
            discards=(tile,),
            called=(False,),
            reach_discards=(seat == 2,),
            reached=seat == 2,
        )
    view = replace(
        view,
        seats=tuple(seats),
        history=(PublicMove(2, "riichi", (16,)), PublicMove(1, "discard", (80,))),
    )
    obs = wq.encode(view)
    cut = next(
        i
        for i, c in enumerate(view.choices)
        if c.kind == "discard" and c.tiles == (view.hand[-1],)
    )
    rows = torch.as_tensor(obs.outcomes)
    picked = (rows[:, yd.PARENT] == cut + 1) & (rows[:, yd.MODE] == yd.RON)
    assert picked.any() and (rows[picked, yd.WAIT] == 21).all()
    seen = {}
    near = wq.actor_near_safe, wq.critic_near_safe
    waiting = (
        wq.actions.outcomes.wait_safety,
        wq.critic_features.actions.outcomes.wait_safety,
    )
    hooks = [
        m.register_forward_pre_hook(lambda m, x: seen.update({m: x[0]}))
        for m in (*near, *waiting)
    ]
    try:
        logits, value, q = wq(wq._inputs([obs]), action_values=True)
    finally:
        for hook in hooks:
            hook.remove()
    for a, b in (near, waiting):
        assert a.weight is not b.weight
        torch.testing.assert_close(seen[a], seen[b])
    expected = torch.tensor([1.0, 0, 0, 1, 0, 0])
    torch.testing.assert_close(seen[waiting[0]][0, picked][0], expected)
    assert not seen[waiting[0]][0, rows[:, yd.WAIT] == 0].any()
    adj = seen[near[0]][0].view(14, 4, 7)
    for face, offset in ((18, 3), (19, 2)):
        idx = next(i for i, tile in enumerate(view.hand) if tile // 4 == face)
        torch.testing.assert_close(adj[idx, offset, 1:], expected)
    for output, side in ((logits[0, cut], 0), (value.sum(), 1), (q[0, cut], 1)):
        grads = torch.autograd.grad(
            output, [near[side].weight, waiting[side].weight], retain_graph=True
        )
        assert all(g.abs().sum() > 0 for g in grads)


def test_public_rivers_match_environment_and_do_not_wrap(wq):
    import numpy as np

    from vlm_rl.envs.mahjong import safety
    from vlm_rl.envs.mahjong.constants import AKADORAS
    from vlm_rl.envs.mahjong.policy import FACE

    base = deal(READY, [33]).observation
    history = (
        PublicMove(0, "discard", (35,)),
        PublicMove(1, "riichi", (36,)),
        PublicMove(3, "discard", (AKADORAS[0],)),
        PublicMove(0, "discard", (120,)),
    )
    seats = tuple(
        replace(s, discards=tuple(m.tiles[0] for m in history if m.seat == i))
        for i, s in enumerate(base.seats)
    )
    views = [replace(base, history=history, seats=seats, seat=i) for i in range(4)]
    events = torch.tensor(np.stack([encode(v).tokens[PAD_HAND:] for v in views]))
    ids = torch.tensor([[0, 9, 10, 28, FACE[AKADORAS[0]]]] * 4)
    waits = torch.arange(1, 35).repeat(4, 1)
    near, quoted, _ = safety.durable_reads(
        events,
        ids,
        waits,
        wq.opponents.tiles.indices,
        KINDS.index("discard"),
        KINDS.index("riichi"),
    )
    for seat, view in enumerate(views):
        public = torch.tensor(safety.face_safety(view)).roll(-seat, 0)
        expected = public[1:].T[..., None] == torch.tensor(
            [safety.RIVER, safety.AFTER_RIICHI]
        )
        torch.testing.assert_close(quoted[seat], expected.flatten(1))
    near = near.view(4, 5, 4, 7)
    assert not near[:, [0, 3]].any()
    assert not near[:, 1, 2:].any() and not near[:, 2, :2].any()
    assert not quoted[0, 8, 1]  # pre-declaration discard
    assert quoted[0, 4, 1] and quoted[0, 4, 4]  # red 5m counts as 5m


def test_shared_face_evidence_single_read_and_private_gradients(wq):
    from vlm_rl.envs.mahjong.table_context import FACE_FIELDS, HAND_CAPACITY
    from vlm_rl.envs.mahjong.wait_profiles import CURRENT_FIELDS

    from .test_open_yaku import pon_offer

    x = wq._inputs([deal(READY, [33]).observation, pon_offer(31).observation])
    assert (
        wq.face_memory and wq.actor_table.inventory is wq.critic_table.inventory is None
    )
    assert (
        wq.player_forecast.project.in_features
        == wq.critic_forecast.players.in_features
        == 7
    )
    layers = wq.actor_table.faces, wq.critic_table.faces
    assert layers[0].weight is not layers[1].weight
    seen, reads, profiles = [], [], []
    hooks = [
        m.register_forward_pre_hook(lambda m, x: seen.append(x[0])) for m in layers
    ]
    for tower in (wq.actor_decoder.decoder, wq.critic_decoder):
        hooks.append(
            tower.layers[0].multihead_attn.register_forward_pre_hook(
                lambda m, x: reads.append((x[0].size(1), x[1].size(1)))
            )
        )
    for proj in (
        wq.actor_decoder.forecast.project,
        wq.critic_forecast.early.project,
    ):
        hooks.append(proj.register_forward_pre_hook(lambda m, x: profiles.append(x[0])))
    tables = []
    for table in (wq.actor_table, wq.critic_table):
        hooks.append(table.register_forward_hook(lambda m, x, y: tables.append(y)))
    try:
        logits, v, q = wq(x, action_values=True)
    finally:
        for h in hooks:
            h.remove()
    assert reads == [(HAND_CAPACITY, 5 + x[1].size(1) - PAD_HAND + 34)] * 2
    assert len(seen) == 2 and seen[0] is seen[1] and not seen[0].requires_grad
    faces = seen[0]
    from vlm_rl.envs.mahjong.draw_recovery import FACE_FIELDS as DRAW_FIELDS

    assert faces.shape == (2, 34, FACE_FIELDS + DRAW_FIELDS + CURRENT_FIELDS)
    torch.testing.assert_close(
        faces[:, :, 6:8].transpose(1, 2).flatten(1), x[0][:, 20:88]
    )
    torch.testing.assert_close(
        faces[:, :, 15:35].reshape(2, 34, 4, 5).sum(-1), torch.ones(2, 34, 4)
    )
    assert torch.isfinite(faces).all()
    assert (faces[:, :, FACE_FIELDS - 3 : FACE_FIELDS].sum(1) <= 1.00001).all()
    assert profiles[0].shape == (*x[2].shape[:2], 37)
    torch.testing.assert_close(*profiles)
    for table in tables:
        torch.testing.assert_close(table.bias[:, -34:].exp().sum(1), torch.ones(2))
    for score, idx in ((logits[0, 0], 0), (v.sum(), 1), (q[0, 0], 1)):
        grads = torch.autograd.grad(
            score,
            [layer.weight for layer in layers],
            retain_graph=True,
            allow_unused=True,
        )
        assert grads[idx].abs().sum() > 0 and grads[1 - idx] is None
    with torch.no_grad():
        torch.testing.assert_close(logits, wq(x, actor_only=True)[0])


def test_wu_targeted_bce_and_pairwise_ron_on_linked_targets():
    from vlm_rl.envs.mahjong import opponents as op

    linked = torch.full((1, 820), -1, dtype=torch.int16)
    y = linked.view(1, 4, 205)
    y[0, :2, 0] = 1
    y[0, :2, 1:4] = 0
    y[0, :2, op.SAFE] = 0
    y[0, :2, op.SAFE.start + 2] = 1
    y[0, :2, 35:38] = torch.tensor([1, 0, 0])
    safety = torch.zeros(1, PAD_HAND, 3)
    safety[:, 2] = 1
    z = torch.zeros((1, 3, op.SCORE_START), requires_grad=True)
    costs = op.losses(
        z,
        None,
        linked=linked,
        ron_safety=safety,
        defense_weight=1.5,
        declared=torch.tensor([[False, True, False]]),
        ron_pair_weight=0.2,
    )
    for key in ("tenpai", "wait", "ron"):
        assert costs[key].item() == pytest.approx(0.693147, abs=1e-6)
    (costs["tenpai"] + costs["wait"] + costs["ron"]).backward(retain_graph=True)
    grad = z.grad[0]
    assert grad[0, 0] == grad[1, 0]
    assert grad[0, 1].item() == pytest.approx(grad[1, 1].item() * 1.5)
    assert grad[0, 3] == grad[1, 3]
    assert grad[0, 36].item() == pytest.approx(grad[0, 37].item() * 1.5)
    assert grad[0, 36] == grad[1, 36]
    assert grad[2].count_nonzero() == 0
    z.grad = None
    costs["ron_pair"].backward()
    assert z.grad.count_nonzero() == 4
    assert z.grad[0, 0, 35] < 0 < z.grad[0, 0, 36]
