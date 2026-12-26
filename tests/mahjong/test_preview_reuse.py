"""WU caches are private to a single frozen decision, including worker batches."""

import pickle
from unittest.mock import patch

import pytest
import torch

from experiments.mahjong_aux_replay import narrow
from experiments.mahjong_parallel import ParallelTables, View, infer
from play.mahjong.table import Table
from vlm_rl.envs.mahjong.wt_batch import encode_batch

from .test_decision_tokens import two_kans
from .test_grouped_responses import chi_table, nine
from .test_open_yaku import pon_offer
from .test_riichi_kan import READY, added_kan, after_riichi, deal
from .test_t_inputs import policy


@pytest.fixture(scope="module")
def model():
    return policy("WU")


def sizes(mock):
    return [len(call.args[0]) for call in mock.call_args_list]


@torch.no_grad()
def test_reuse_only_identical_views_and_riichi_quotes(model):
    for view in [
        two_kans().observation,
        added_kan().observation,
        nine(),
        deal(READY, [20]).observation,
        deal(READY, [31]).observation,
        after_riichi(27).observation,
        after_riichi(31, north_draw=20).observation,
    ]:
        with (
            patch.object(
                model, "_opponent_outputs", wraps=model._opponent_outputs
            ) as opp,
            patch.object(model, "_public_memory", wraps=model._public_memory) as public,
        ):
            x = model._inputs([view])
            actual = model(x, action_values=True)
            assert sizes(opp) == [1]
            if any(a.kind == "riichi" for a in view.choices):
                assert len(sizes(public)) == 2
                assert sizes(public)[1] > 1  # pending and post-discard states
        torch.testing.assert_close(actual, model(tuple(x), action_values=True))


def views(seed):
    if seed == 0:
        return [chi_table().observation, nine(), deal(READY, [31]).observation]
    return [
        Table((), 65, 169).observation,
        two_kans().observation,
        pon_offer(31).observation,
        deal(READY, [20]).observation,
        after_riichi(27).observation,
        added_kan().observation,
    ]


@torch.no_grad()
def test_mixed_preview_batch_is_one_use_and_matches_fresh_ppo_inputs(model):
    with patch.object(model, "_opponent_outputs", wraps=model._opponent_outputs) as opp:
        rows = encode_batch(View(model), views(0) + views(1))
        rows[:] = [narrow(o) for o in rows]
        replay = pickle.loads(pickle.dumps(rows))
        x = model._inputs(rows)
        reused = model(x, predictions=True, action_values=True)
        assert sizes(opp) == [9, 4]  # 3 chi, 1 pon, 5 unchanged. Four new parents.
        for fresh in [x, model._inputs(rows), model._inputs(replay)]:
            torch.testing.assert_close(
                reused, model(fresh, predictions=True, action_values=True)
            )
        assert sizes(opp) == [9, 4, 9, 9, 9]


def test_no_reuse_during_optimization_or_for_another_model(model):
    view = [two_kans().observation]
    with torch.no_grad():
        x = model._inputs(view)
        y = model._inputs(view)
    with patch.object(model, "_opponent_outputs", wraps=model._opponent_outputs) as opp:
        pred = model(x, predictions=True)[2]
        assert pred.requires_grad and sizes(opp) == [1]
    other = policy("WU")
    with (
        torch.no_grad(),
        patch.object(other, "_opponent_outputs", wraps=other._opponent_outputs) as opp,
    ):
        other(y)
        assert sizes(opp) == [1]


def worker(view, seeds, *, predict, **kwargs):
    rows = encode_batch(view, views(seeds[0]))
    rows[:] = [narrow(o) for o in rows]
    return predict(view, rows, [0.59] * len(rows), False), {}


@torch.no_grad()
def test_worker_shards_keep_matching_preview_offsets(model):
    with (
        ParallelTables(model, 2, driver=worker) as pool,
        patch.object(model, "_opponent_outputs", wraps=model._opponent_outputs) as opp,
    ):
        actual, _ = pool.collect(model, [0, 1])
        assert sizes(opp) == [9, 4]
    rows = list(encode_batch(model, views(0) + views(1)))
    fresh = infer(model, rows, [0.59] * len(rows), False)
    torch.testing.assert_close(actual, fresh)
