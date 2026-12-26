"""WT adaptive PRISM uses prior predictions for sampling, real outcomes for labels."""

from collections import Counter
from dataclasses import replace

import numpy as np
import pytest
import torch

from experiments.mahjong_changes import break_pair
from experiments.mahjong_observer_data import wk_config
from experiments.mahjong_parallel import merge
from experiments.mahjong_rare import RareReview
from experiments.mahjong_yaku_review import (
    GOALS,
    MIN_CLASS,
    HandReview,
    YakuWatch,
    route_pairs,
)
from vlm_rl.envs.mahjong import hand_forecast as hf
from vlm_rl.envs.mahjong import yaku_distance as yd

from .test_riichi_kan import READY, deal
from .test_t_inputs import policy


@pytest.fixture(scope="module")
def wt():
    return policy("WT")


def test_weak_sparse_and_resume_are_different():
    scores = []
    for val in (0, 1):
        scores.extend(
            [([1 - val, val, 0.5, 0, 0, 0, 0], [val, val, val, 0, 0, 0, 0])] * MIN_CLASS
        )
    rows = merge([{"yaku_samples": scores[:3]}, {"yaku_samples": scores[3:]}])
    watch = YakuWatch([rows["yaku_samples"]])
    stats = {}
    focus = watch.priorities(stats)
    assert focus["tanyao"] == "weak" and focus["toitoi"] == "weak"
    assert "yakuhai" not in focus and focus["chiitoitsu"] == "sparse"
    assert (
        stats["yaku_watch.toitoi.auc"] == 0.5 and "yaku_watch.kokushi.auc" not in stats
    )
    assert YakuWatch(list(watch.history)).priorities({}) == focus


def test_real_pairs_and_only_real_yaku_predictor_gradients(wt):
    t = deal([0, 0, 4, 4, 9, 9, 13, 13, 19, 19, 24, 24, 30], [33])
    o = wt.encode(t.observation)
    act = next(
        i for i, c in enumerate(t.choices) if c.tiles[0] // 4 == 0 and o.choices[i, 0]
    )
    focus = {"chiitoitsu": "weak"}
    [(goal, (keep, other))] = list(route_pairs(t, o, act, focus))
    assert goal == "chiitoitsu" and act == other and keep != act
    assert list(route_pairs(t, o, act, {})) == []
    review = RareReview(31, 2)
    row = HandReview()
    row.latest[(t.turn - 1) % 4] = (99, np.ones((3, len(GOALS))) * 0.3)
    row.observe(t, o, act, focus, review, None)
    assert not review.extra({id(o)}, Counter())
    (root,) = review.extra(set(), Counter())
    assert root.kind == "rare_weak_chiitoitsu" and root.actions == (keep, other)
    # Observe the real rival winning with a different yaku. The close
    # seven-pairs route is a negative label, never an invented win.
    win = {"seat": t.turn, "yaku": [(8, 1)]}
    actual = (1, *hf.goals(win))
    missing = (0,) + (-1,) * len(hf.GOALS)
    target = hf.Target(
        (0,) + (-1,) * (hf.YAKU.stop - 1),
        1,
        0,
        (0,) * 34,
        (34,) * 3,
        (0,) * 3,
        (actual, missing, missing),
    )
    sup = {("forecast", 99): target}
    samples = row.settle([win], sup, Counter())
    assert samples[0][1][3] == 0 and not row.latest and not row.near
    matched = sup["forecast", 99]
    assert matched.yaku_review == ((0, 3),)
    pred = wt(wt._inputs([o]), observer_only=True)[-1]
    x = pred.players.yaku_logits
    packed = hf.selected(pred, [o], torch.tensor([act]))[id(o)]
    np.testing.assert_allclose(
        hf.calibrated_yaku(packed),
        pred.players.conditional()[0, :, 1:].numpy(),
        rtol=1e-5,
    )
    grads = []
    for sample in (target, matched):
        cost = hf.losses(pred, [act], [sample], rare_yaku_weight=2)[
            "forecast_opponent_yaku"
        ]
        grads.append(torch.autograd.grad(cost, x, retain_graph=True)[0])
    assert grads[1][0, 0, 4] > grads[0][0, 0, 4] > 0
    assert not grads[1][0, 1:].any()


def test_tenpai_break_is_a_legal_choice_in_both_directions(wt):
    t = deal(READY, [33])
    o = wt.encode(t.observation)
    ix = next(
        i
        for i, c in enumerate(t.choices)
        if c.kind == "discard" and c.tiles[0] // 4 == 33
    )
    assert break_pair(t, o, ix) is None
    rows = o.outcomes.copy()
    mask = rows[:, yd.PARENT] == ix + 1
    rows[mask, yd.MODE] = yd.UNKNOWN
    for left, tag in [(5, "break_no_win"), (0, "break_dead")]:
        rows[mask, yd.IMPROVING + 1] = left
        changed = replace(o, outcomes=rows)
        kind, (a, b) = break_pair(t, changed, ix)
        assert kind == tag and a == ix
        assert break_pair(t, changed, b) == (kind, (a, b))
        assert o.shape[o.choices[b, 2] - 1, 1] == 1


def test_wt_q_loss_stops_at_the_critic(wt):
    cfg = wk_config("WT")
    assert cfg["draw_recovery"] and cfg["review_predictor_errors"]
    assert cfg["q_weight"] == cfg["branch_weight"] == 0.1
    x = wt._inputs([deal(READY, [33]).observation])
    logits, v, q = wt(x, action_values=True)
    weights = dict(wt.named_parameters())
    g = torch.autograd.grad(
        q.square().sum(), list(weights.values()), allow_unused=True, retain_graph=True
    )
    touched = {k for k, v in zip(weights, g, strict=True) if v is not None}
    assert any(k.startswith("critic_decoder.") for k in touched)
    assert not {k for k in touched if not k.startswith("critic")}
    param = next(wt.critic_decoder.parameters())
    assert torch.autograd.grad(v.sum(), param, retain_graph=True)[0].abs().sum() > 0
    assert torch.autograd.grad(logits[:, 0].sum(), param, allow_unused=True)[0] is None
