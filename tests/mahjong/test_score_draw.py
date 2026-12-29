"""WK forecast-only paths use no future labels as inputs."""

from types import SimpleNamespace

import numpy as np
import torch

from experiments.mahjong_reader_probe import predict, safety
from vlm_rl.envs.mahjong import draw_belief
from vlm_rl.envs.mahjong import score_forecast as sf
from vlm_rl.envs.mahjong.action_tokens import hit_within
from vlm_rl.envs.mahjong.draw_belief import DrawBelief, call_masks, pack
from vlm_rl.envs.mahjong.opponent_tiles import random_hand_log_probs
from vlm_rl.envs.mahjong.policy import KINDS, PAD_HAND
from vlm_rl.envs.mahjong.response_decoder import CARDINALITY
from vlm_rl.envs.mahjong.safety import face_safety
from vlm_rl.envs.mahjong.shape import distance

from .test_action_critic import batch
from .test_riichi_kan import deal
from .test_t_inputs import policy


def test_without_count_evidence_draws_reduce_to_sampling_without_replacement():
    left = torch.tensor([([4, 3, 2, 1, 0] * 7)[:34], [3] * 34])
    melds = torch.tensor([[2, 0, 1], [0, 0, 0]])
    prior = random_hand_log_probs()
    model = DrawBelief()
    logits = prior[left.sum(1)[:, None, None], melds[:, :, None], left[:, None, :]]
    weights = model.weights(left, melds, logits, prior)
    torch.testing.assert_close(weights[..., 0], left.float())
    useful = (
        torch.arange(34)[None, None, :] < torch.tensor([0, 1, 4, 12, 34])[None, :, None]
    )
    fixed = hit_within((left[:, None] * useful).sum(-1), left.sum(1, keepdim=True))
    torch.testing.assert_close(model.hit(weights, useful), fixed)
    logits[:, 0, 0, 2:] += 6
    p = model.hit(model.weights(left, melds, logits, prior), useful)
    assert (p[:, 1] < fixed[:, 1]).all()
    assert (p.diff(dim=-1) >= 0).all() and (p <= 1).all()
    assert not p[:, 0].any()


def test_chi_only_from_kamicha_and_pon_not_double_counted():
    # With one existing meld, only tiles 2m 3m, east, south remain.
    hand = np.bincount([1, 2, 27, 28], minlength=34)
    s, useful = distance(hand)
    assert s == 1
    pon, chi = call_masks(hand, useful)
    assert pon == 0 and chi == 1 | (1 << 3)
    hand = np.bincount([2, 2, 27, 28], minlength=34)
    pon, chi = call_masks(hand, distance(hand)[1])
    assert pon == 1 << 2 and chi == 0
    packed = torch.tensor([pack(1 << 33, pon, 1 << 3)])
    idx = torch.arange(34)
    bits = (packed.view(3, 3)[:, idx // 12] >> (idx % 12)) & 1
    assert bits.nonzero().tolist() == [[0, 33], [1, 2], [2, 3]]
    d = torch.zeros(1, 3, 34)
    d[0, :, 3] = torch.tensor([0.5, 0.5, 0.2])
    d[0, 1, 2] = 0.25
    chance = DrawBelief.offer(bits[1:2][None], bits[2:][None], d)
    torch.testing.assert_close(chance, torch.tensor([[0.4]]))


def test_open_fu_and_added_kan_with_repeated_tile_rows():
    events = torch.zeros(1, 7, 12, dtype=torch.long)
    for i, (kind, seat, face, n) in enumerate(
        [
            ("pon", 1, 27, 3),
            ("pon", 1, 27, 0),
            ("pon", 1, 27, 0),
            ("chakan", 1, 27, 4),
            ("chi", 2, 1, 3),
            ("ankan", 3, 8, 4),
            ("pon", 0, 1, 3),
        ]
    ):
        events[0, i, [0, 5, 1, CARDINALITY]] = torch.tensor(
            [KINDS.index(kind), seat, face + 1, n]
        )
    fixed, opened = sf.visible_fu(events, KINDS)
    assert fixed.tolist() == [[16, 0, 32]]
    assert opened.tolist() == [[True, True, False]]
    p = sf.ScoreHead(8)(
        torch.zeros(1, 3, 8), (fixed, opened), torch.zeros(1, 3), torch.zeros(1, 3)
    )
    assert p.fu.softmax(-1)[0, :, :2].sum() == 0
    assert p.fu.softmax(-1)[0, 2, : sf.FU.index(60)].sum() == 0


def test_interpolated_points_and_conditional_yaku_fu_masks():
    points = torch.tensor([1000, 1300, 7900, 11600, 12000, 64000, 96000, 288000])
    q = sf.point_distribution(points)
    torch.testing.assert_close(q.sum(1), torch.ones(len(points)))
    torch.testing.assert_close(q @ torch.tensor(sf.POINTS).float(), points.float())
    assert (q.gt(0).sum(-1) <= 2).all()
    scores = sf.ScoreHead(8)(
        torch.randn(1, 3, 8),
        (torch.zeros(1, 3), torch.zeros(1, 3, dtype=torch.bool)),
        torch.zeros(1, 3),
        torch.zeros(1, 3),
    )
    a = sf.target(
        {
            "yakuman": 0,
            "han": 7,
            "fu": 25,
            "yaku": [(22, 2), (34, 3), (52, 2)],
            "hand_points": 12000,
        }
    )
    b = sf.target(
        {
            "yakuman": 1,
            "han": None,
            "fu": None,
            "yaku": [(39, 13)],
            "hand_points": 32000,
        }
    )
    assert sum(a[3:]) == 7 and a[1] == sf.FU.index(25)
    terms = sf.losses(scores, [SimpleNamespace(opponent_scores=(a, b, sf.MISSING))])
    dh, df, dp, dc = torch.autograd.grad(sum(terms.values()), scores[:4])
    assert df[0, 0, a[1]] < 0 and df[0, 1:].abs().sum() == 0
    for g in (dh, dp, dc):
        assert g[0, 1].abs().sum() > 0 and g[0, 2].abs().sum() == 0
    assert not scores.features().requires_grad


@torch.inference_mode()
def test_compact_replay_probe_matches_wh_and_private_read_isolation():
    p = policy("WH").eval()
    games = [deal([f] * 4 + [0, 3, 10, 13, 17, 18, 21, 23, 30], [33]) for f in (7, 25)]
    for t in games:
        while t.choices[0].kind != "discard":
            t.play(0)
    views = [t.observation for t in games]
    obs = [p.encode(v) for v in views]
    inputs = p._inputs(obs)
    for early in (False, True):
        p.opponents.tiles.early_hand = early
        _, _, z, pub, counts = p(
            inputs, predictions=True, public_predictions=True, count_predictions=True
        )
        out = predict(p, [SimpleNamespace(obs=o) for o in obs])
        for actual, expected in zip(out[:3], (z, counts, pub), strict=True):
            torch.testing.assert_close(actual, expected)
        torch.testing.assert_close(counts[0, 0], counts[1, 0])
        torch.testing.assert_close(pub[0], pub[1])
    t = p._inputs(batch())[1]
    assert t.size(1) > PAD_HAND
    for i, v in enumerate(batch()):
        expected = np.roll(face_safety(v), -1 - v.seat, axis=0) > 0
        np.testing.assert_array_equal(safety(t)[i], expected)


def test_both_towers_receive_detached_scores_and_action_specific_draw_estimates():
    p = policy("WK")
    tables = [
        p.actions.outcomes,
        p.critic_features.actions.outcomes,
        p.hand_observer.actions.outcomes,
    ]
    seen = []
    hooks = [
        m.register_forward_pre_hook(lambda mod, args: seen.append(args[0]))
        for m in (p.actor_scores, p.critic_scores, *(t.belief for t in tables))
    ]
    try:
        logits, v, forecast = p(p._inputs(batch()), forecast_predictions=True)
    finally:
        for h in hooks:
            h.remove()
    assert len(seen) == 5
    assert all(not x.requires_grad and torch.isfinite(x).all() for x in seen)
    for x in seen:
        if x.size(-1) == sf.FEATURES:
            torch.testing.assert_close(x, forecast.players.scores.features())
        else:
            assert x.size(-1) == draw_belief.FEATURES
    draws = [x for x in seen if x.size(-1) == draw_belief.FEATURES]
    assert len(draws) == 3 and draws[0] is draws[1] is draws[2]
    (logits[:, 0].sum() + v.sum()).backward()
    assert p.opponent_scores.read.weight.grad is None
    assert (
        p.actor_scores.weight.grad.abs().sum() > 0
        and p.critic_scores.weight.grad.abs().sum() > 0
    )


def test_settled_rival_with_realistic_han_and_fu_updates_only_its_slot():
    from vlm_rl.envs.mahjong import hand_forecast as hf

    model = policy("WK")
    t = deal([7] * 4 + [0, 3, 10, 13, 17, 18, 21, 23, 30], [33])
    while t.choices[0].kind != "discard":
        t.play(0)
    obs = model.encode(t.observation)
    i = next(
        i for i, c in enumerate(t.choices) if c.kind == "discard" and obs.choices[i, 0]
    )
    seat = (t.turn + 2) % 4
    log = hf.RoundLabels(turn_forecasts=True)
    log.record(obs, i, t)
    labels = {}
    log.settle(
        [
            {
                "seat": seat,
                "from": t.turn,
                "kind": "ron",
                "han": 2,
                "fu": 40,
                "hand_points": 2600,
                "yakuman": 0,
                "yaku": [(1, 1), (54, 1)],
            }
        ],
        0,
        labels,
    )
    truth = labels["forecast", id(obs)]
    assert truth.opponent_scores[1][:3] == (2, sf.FU.index(40), 2600)
    assert truth.opponent_scores[0] == truth.opponent_scores[2] == sf.MISSING
    _, _, pr = model(model._inputs([obs]), actor_only=True, forecast_predictions=True)
    losses = hf.losses(pr, [i], [truth])
    assert losses["forecast_turn_ready"] == 0
    grad = torch.autograd.grad(losses["forecast_opponent_fu"], pr.players.scores.fu)[0]
    assert grad[0, 1, sf.FU.index(40)] < 0
    assert not grad[0, [0, 2]].any()


def test_sparse_price_loss_matches_dense_labels_and_gradients():
    from vlm_rl.envs.mahjong import action_payments, ron_prices

    for bins in (sf.POINTS, ron_prices.ANCHORS, action_payments.AMOUNTS):
        anchors = torch.tensor(bins, dtype=torch.float32)
        y = torch.stack((anchors, anchors - 250, anchors + 100, anchors * -1)).T
        hi = torch.searchsorted(anchors, y.contiguous()).clamp(1, len(bins) - 1)
        frac = ((y - anchors[hi - 1]) / (anchors[hi] - anchors[hi - 1])).clamp(0, 1)[
            ..., None
        ]
        labels = (1 - frac) * torch.nn.functional.one_hot(hi - 1, len(bins))
        labels += frac * torch.nn.functional.one_hot(hi, len(bins))
        with torch.inference_mode():
            torch.testing.assert_close(
                sf.point_distribution(y, bins), labels, atol=0, rtol=0
            )
        logits = torch.randn_like(labels, requires_grad=True)
        expected = -(labels * logits.log_softmax(-1)).sum(-1)
        actual = sf.point_loss(logits, y, bins)
        torch.testing.assert_close(actual, expected, atol=0, rtol=0)
        torch.testing.assert_close(
            torch.autograd.grad(actual.sum(), logits),
            torch.autograd.grad(expected.sum(), logits),
            atol=0,
            rtol=0,
        )
