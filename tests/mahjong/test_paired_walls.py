"""Verify that WC changes counterfactual sampling and the Q teacher only."""

from collections import Counter
from copy import deepcopy
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from experiments import mahjong_counterfactual as cf
from experiments import mahjong_ppo as train
from experiments import mahjong_recipe as recipe
from experiments.mahjong_decision_drills import decision_table
from play.mahjong.table import Table
from vlm_rl.envs.mahjong.policy import MahjongPolicy

from .test_riichi_kan import after_riichi


def root(table, nonce=1222, actions=(0, 1)):
    return cf.Root(1234, 123, "probe", actions, table, nonce)


@pytest.mark.parametrize("mode", ["normal", "riichi", "call_drill", "endgame"])
def test_resample_future_only_and_restore_rng(mode):
    if mode == "normal":
        t = Table((), 112, 169)
    elif mode == "riichi":
        t = after_riichi(31, north_draw=20)
    elif mode == "endgame":
        t = decision_table(32, 169, "extension_drill", 32)[0]
    else:
        t = decision_table(32, 169, mode, 32, call_offset=0)[0]
    g = t._state.game
    before = g.mahjong_tiles.copy()
    rng = deepcopy(g.rng)
    a, sa = cf.trial_wall(root(t), 0)
    b, sb = cf.trial_wall(root(t), 1)
    again, sc = cf.trial_wall(root(t), 0)
    assert sa == sc and sa != sb
    assert not np.array_equal(a, b)
    assert sorted(a) == sorted(b) == list(range(136))
    np.testing.assert_array_equal(a, again)
    np.testing.assert_array_equal(a[: g.tile_index], before[: g.tile_index])
    np.testing.assert_array_equal(g.mahjong_tiles, before)
    assert rng.uniform() == g.rng.uniform()


@pytest.mark.parametrize("task", ["tsumo_drill", "dora_drill", "extension_drill"])
@pytest.mark.parametrize("offset", [0, 2, 4, 6])
def test_preserve_scripted_tsumo_and_matched_indicator_pairs(task, offset):
    walls = []
    for i in (0, 1):
        t, *_ = decision_table(88 + offset + i, 169, task, 88)
        g = t._state.game
        wall, seed = cf.trial_wall(root(t, nonce=100 + i), 0)
        end = g.tile_index + (3 if task == "tsumo_drill" else 0)
        np.testing.assert_array_equal(wall[:end], g.mahjong_tiles[:end])
        if task != "extension_drill":
            assert wall[-1] == g.mahjong_tiles[-1]
        assert not np.array_equal(wall[end:-1], g.mahjong_tiles[end:-1])
        walls.append((wall, seed))
    assert walls[0][1] == walls[1][1]
    np.testing.assert_array_equal(walls[0][0][1:-1], walls[1][0][1:-1])


def test_twin_branches_apply_the_same_wall_even_for_immediate_ura(monkeypatch):
    t = after_riichi(31, north_draw=20)
    record = []
    play = Table.play

    def logging_play(self, a):
        g = self._state.game
        record.append(int(g.mahjong_tiles[g.tile_index]))
        play(self, a)

    monkeypatch.setattr(Table, "play", logging_play)
    r = root(t, actions=(1, 1))
    expected = [int(cf.trial_wall(r, i)[0][t._state.game.tile_index]) for i in range(4)]
    assert len(set(expected)) > 1
    stats, labels = Counter(), {}
    cf.evaluate([r], 4, None, None, labels, stats, paired_walls=True)
    assert record == [tile for tile in expected for _ in range(2)]
    assert stats["branch_wall_trials"] == 4 and stats["branch_rollouts"] == 8
    assert labels["branch", 123].trial_gaps == (0.0,) * 4
    assert t.phase == "play"


def test_tempo_keeps_raw_actor_labels_and_frozen_q_difference():
    step = SimpleNamespace(action=0, obs=object())
    key = "branch", id(step.obs)
    pair = cf.Comparison(0, 1, 8000)
    sup = {key: pair}
    q = torch.tensor([[0.1, -0.1]], requires_grad=True)
    logits = torch.tensor([[1.0, 0.0]])

    class Model:
        def _inputs(self, obs):
            return obs

        def __call__(self, obs, action_values):
            assert action_values and not torch.is_grad_enabled()
            return logits, None, q

    cf.review_before(
        Model(), [SimpleNamespace(steps=[step])], sup, tempo_gain=0.25, scale=50000
    )
    target = sup[key]
    assert target.q_target_gap == pytest.approx(-5500)
    assert target.gap == pair.gap
    assert cf.preference_sum(logits, [target]) == cf.preference_sum(logits, [pair])
    with torch.no_grad():
        q.zero_()
    loss = cf.q_gap_sum(q, [target], scale=50000)
    assert loss.item() == pytest.approx(0.11**2)
    loss.backward()
    torch.testing.assert_close(q.grad, torch.tensor([[-0.22, 0.22]]))


def test_no_ppo_path_or_deal_changes_in_normal_match():
    torch.manual_seed(3)
    p = MahjongPolicy(16, 1)
    with torch.no_grad():

        def run(paired):
            labels = {}
            paths, stats = train.play(
                p,
                [33],
                start="normal",
                supervision=labels,
                branches_per_match=2,
                branch_repeats=2,
                prism_selection=True,
                paired_walls=paired,
            )
            return [
                [(s.action, s.reward, s.log_prob, s.value) for s in path.steps]
                for path in paths
            ], stats

        original, old = run(False)
        revised, new = run(True)
    assert original == revised
    assert old["env_steps"] == new["env_steps"]
    assert new["branch_wall_trials"] == 2 * old["branch_pairs"] > 0


def test_resume_requires_preserving_the_completed_prefix():
    cmd = recipe.command("public_players_forecast_critic", "train", experiment="WC")
    config = train.training_config(train.parse_args(cmd[4:])[1])
    previous = config.copy()
    for flag in ("paired_wall_from", "tempo_from"):
        assert previous.pop(flag) == 25
    assert train.compatible_resume(previous, config, completed=24)
    assert not train.compatible_resume(previous, config, completed=25)
    assert train.tempo_gain(24, 25) is None and train.tempo_gain(25, 25) == 0.9
    assert 0 < train.tempo_gain(388, 25) < train.tempo_gain(100, 25) < 0.9
