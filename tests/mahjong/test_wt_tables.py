"""Native action ordering, fixed dead-wall PRISM and immutable WH comparisons."""

import json
from pathlib import Path

import numpy as np
import pytest

from experiments import mahjong_counterfactual as cf
from experiments import mahjong_ppo as ppo
from experiments import mahjong_recipe as recipe
from experiments import mahjong_wt_duels as duels
from experiments.mahjong_jax_check import new_table, options
from experiments.mahjong_jax_wt import Batch, exchange
from experiments.mahjong_mahjax import RIICHI


@pytest.fixture(scope="module")
def data():
    with np.load(
        Path(__file__).parent / "data/jax-red-four.npz", allow_pickle=False
    ) as f:
        return dict(f)


class Recorded:
    """Check WT -> native actions against previously generated JAX traces."""

    def __init__(self, trace, lane):
        self.d = trace
        self.lane = lane
        self.i = 0

    def send(self, msg):
        if msg[0] == "step":
            actions, _ = msg[1]
            assert actions == [self.d["action"][self.i, self.lane]]
            self.i += 1

    def recv(self):
        d, i, k = self.d, self.i, self.lane
        seat = d["seat"][i, k]
        return dict(
            deck=d["deck"][[k]],
            seat=np.asarray([seat]),
            round=[0],
            honba=[0],
            done=[False],
            hand=d["hand"][i, [k], seat],
            **{s: d[s][i, [k]] for s in ("remaining", "dora", "legal")},
        )


@pytest.mark.parametrize("lane", range(8))
@pytest.mark.parametrize("mirror", (False, True))
def test_wt_local_choices_reproduce_native_actions(data, lane, mirror):
    conn = Recorded(data, lane)
    b = Batch(conn)
    b.reset([lane], lambda _: mirror)
    t = b.tables[lane]
    # Single-round fixture. Stop before the final move that would deal
    # the next round in the hanchan trainer.
    end = int(data["done"][:, lane].argmax())
    while conn.i < end:
        a = int(data["action"][conn.i, lane])
        declare = a == RIICHI
        if declare:
            a = int(data["action"][conn.i + 1, lane])
        passes, idx = options(t, declare)[exchange(a) if mirror else a]
        for choice in [0] * passes + ([] if idx is None else [idx]):
            b.play(lane, t, choice)
            b.advance()
    assert b.stats["jax_steps"] == end


def test_native_branch_shuffle_excludes_dealt_drawn_and_public_tiles(data):
    t = new_table(data["deck"][0], int(data["dealer"][0]))
    g = t._state.game
    root = cf.Root(1, 2, "probe", (0, 1), t, 42)
    before = g.mahjong_tiles.copy()
    first, _ = cf.trial_wall(root, 0)
    second, _ = cf.trial_wall(root, 1)
    np.testing.assert_array_equal(before, g.mahjong_tiles)
    np.testing.assert_array_equal(first, cf.trial_wall(root, 0)[0])
    revealed = [9, *range(83, 136)]
    np.testing.assert_array_equal(first[revealed], before[revealed])
    assert sorted(first) == sorted(second) == list(range(136))
    assert first.tolist() != second.tolist()


def test_bad_native_view_rejected(data):
    b = Batch(Recorded(data, 0))
    b.reset([0], lambda _: False)
    b.frame["remaining"] = [0]
    with pytest.raises(ValueError, match="remaining"):
        b.check(0, b.tables[0])


def test_wt_native_config_separate_from_running_experiment():
    def cfg(backend):
        cmd = recipe.command(
            "public_players_forecast_critic",
            "train",
            experiment="WT",
            jax_tables=backend,
        )
        return ppo.training_config(ppo.parse_args(cmd[4:])[1])

    original, native = cfg(None), cfg("gpu")
    assert "jax_tables" not in original
    assert native["out"] == original["out"] + "-jax-gpu"
    assert native["jax_tables"] == "gpu" and "rollout_workers" not in native
    assert not ppo.compatible_resume(original, native)
    assert native["normal_only_predictors"] and native["q_weight"] == 0.1
    assert native["updates"] == original["updates"] == 388


def test_duels_count_real_hanchans_and_wait_for_published_snapshot(tmp_path):
    rows = [
        {"iteration": 1, "kind": "self_play", "matches": 88},
        {"iteration": 2, "kind": "self_play", "matches": 0, "practice_rounds": 48},
        {"iteration": 3, "kind": "self_play", "matches": 8},
    ]
    (tmp_path / "metrics.jsonl").write_text(
        "".join(json.dumps(r) + "\n" for r in rows) + "{"
    )
    w = tmp_path / "step-0003.pt"
    w.with_suffix(".tmp").touch()
    assert not duels.available(tmp_path)
    w.touch()
    assert duels.available(tmp_path) == {96: w}
    report = {}
    jobs = duels.jobs({96: w, 192: w, 1024: w}, report)
    key, _, seed, pairs = next(jobs)
    assert key == "probe-0096" and pairs == 10
    report[key] = {"rank_delta": -0.2}
    key, _, check, pairs = next(jobs)
    assert key == "full-0096" and check != seed and pairs == 50
    report["probe-0192"] = {"rank_delta": 0.15}
    assert [job[0] for job in jobs] == ["full-1024"]
