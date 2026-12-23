from dataclasses import replace
from itertools import pairwise
from statistics import fmean, pstdev
from types import SimpleNamespace

import pytest
import torch

from experiments.dalmuti_league import League
from experiments.dalmuti_rank_eval import (
    differences,
    evaluation_paths,
    metrics,
    opportunity,
    probe,
)
from experiments.dalmuti_rank_penalty import TrainingEnv, reward, training_path
from vlm_rl.envs.dalmuti import Action, DalmutiGame, plays
from vlm_rl.rollout import PolicyStep, Rollout


def test_rank_penalties():
    def scores(arm):
        return [reward(6, 3, i, arm) for i in range(1, 7)]

    assert scores("base") == [5, 4, 3, 2, 1, 0]
    assert scores("drop") == [5, 4, 3, -3, -9, -15]
    assert scores("bottom") == [5, 4, 3, 2, -4, -10]
    assert reward(6, 6, 6, "drop") == 0


@pytest.mark.parametrize("n", range(4, 9))
def test_matched_penalty_keeps_base_scale_for_uniform_finishes(n):
    points = [reward(n, 1, j, "matched") for j in range(1, n + 1)]
    assert fmean(points) == pytest.approx(fmean(range(n)))
    assert pstdev(points) == pytest.approx(pstdev(range(n)))
    assert all(a > b for a, b in pairwise(points))
    assert points[-2] - points[-1] == pytest.approx(6 * (points[0] - points[1]))


def test_training_path_preserves_original_and_rejects_partial_games():
    step = PolicyStep(SimpleNamespace(order=tuple(range(6))), 2, 0.0, -0.5, 0.1)
    source = Rollout((step, replace(step, reward=1.0)), 0.0, True, False)
    assert training_path(source, 3, "base") == source
    altered = training_path(source, 3, "drop")
    assert altered.steps == (step, replace(step, reward=-9.0))
    assert source.steps[-1].reward == 1.0
    with pytest.raises(ValueError):
        training_path(replace(source, terminated=False, truncated=True), 3, "drop")
    with pytest.raises(ValueError):
        training_path(replace(source, steps=source.steps[::-1]), 3, "drop")


def test_rank_is_captured_before_opponents_play_and_reset_each_deal():
    league = League()
    league.publish(0, torch.nn.Identity())
    env = TrainingEnv(league, players=6, seat=2)
    env.opponent = lambda obs, rng: 0
    for seed in range(5):
        game = DalmutiGame(6, seed=seed)
        env.reset(seed)
        while not env.step(0).done:
            pass
        assert env.initial_place == game.order.index(2) + 1


def test_lead_probe_excludes_tax_replies_and_padding():
    o = SimpleNamespace(table=(), choices=plays((9, 12, 12), ()))
    assert opportunity(o)
    assert probe(o, torch.tensor([0.0, 0.0, 0.0, 10.0])) == pytest.approx(
        [1 / 3, 4 / 3, 1 / 2]
    )
    assert not opportunity(SimpleNamespace(table=(12, 12), choices=o.choices))
    assert not opportunity(SimpleNamespace(table=(), choices=(Action("tax", (9, 9)),)))
    assert not opportunity(SimpleNamespace(table=(), choices=plays((9, 12), ())))


def test_evaluation_paths_isolate_initial_scratch_and_continued_models(tmp_path):
    args = SimpleNamespace(
        out=tmp_path, seed=2, hand_pool=True, scratch_update=0, base_vs_both=False
    )
    initial, paths = evaluation_paths(args)
    assert paths == {"base": tmp_path / "none-2/update-00000000.pt"}
    args.scratch_update = 80
    trained, paths = evaluation_paths(args)
    assert paths["base"] == tmp_path / "none-2/update-00000080.pt"
    assert paths["both"] == tmp_path / "both-2/update-00000080.pt"
    args.base_vs_both = True
    growth, pair = evaluation_paths(args)
    assert growth == tmp_path / "growth/eval-00000080"
    assert pair == {arm: paths[arm] for arm in ("base", "both")}
    args.base_vs_both = False
    args.scratch_update = None
    continued, paths = evaluation_paths(args)
    assert paths["both"] == tmp_path / "both-2.pt"
    assert len({initial, trained, continued}) == 3


@pytest.mark.parametrize("with_value", [True, False])
def test_paired_report_counts_finishes_per_game_and_decisions_per_lead(with_value):
    rows = []
    for n, initial, p, q, leads in [(4, 1, 2, 4, 1), (6, 5, 6, 1, 3)]:
        arms = {
            key: {
                "place": place,
                "opportunities": leads,
                "large": 1,
                "common": [[prob, 1 + prob, prob]] * leads,
            }
            for key, place, prob in [("drop", p, 0.5), ("base", q, 0.25 * leads)]
        }
        if with_value:
            arms["base"]["first_value"] = n - q
            arms["drop"]["first_value"] = n - p + 0.5
        rows.append({"players": n, "start": initial, "arms": arms})
    left, right = [metrics(rows, k) for k in ("drop", "base")]
    assert left["lost_places"] == 1.0
    assert right["lost_places"] == 1.5
    assert right["common_multi"] == 0.625
    if with_value:
        assert left["first_value_mse"] == 0.25
        assert right["first_value_mse"] == 0.0
    for k, (delta, lo, hi) in differences(rows, "drop").items():
        assert delta == pytest.approx(left[k] - right[k])
        assert lo <= delta <= hi
