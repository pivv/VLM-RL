"""WG keeps the normal, final and defense comparisons when mining tactical choices."""

from collections import Counter
from types import SimpleNamespace as Row

import numpy as np
import pytest

from experiments import mahjong_counterfactual as cf
from experiments import mahjong_ppo as train
from experiments import mahjong_recipe as recipe
from experiments.mahjong_parallel import infer
from experiments.mahjong_tactics import TacticsReview, record_result, width_pair

from .test_riichi_kan import READY, deal
from .test_t_inputs import policy


@pytest.fixture(scope="module")
def model():
    return policy("WG")


def collect(model, reach, *, gave=None, won=False, changed=False, scores=None):
    t = deal(READY, [33])
    obs = model.encode(t.observation)
    idx = next(i for i, c in enumerate(obs.choices) if c[1] == (1 if reach else -1))
    review = TacticsReview(3, 2)
    review.observe(t, obs, idx)
    before, _, actions, waits = review.pending[0]
    a, b = (before.choices[i] for i in actions)
    assert a.tiles == b.tiles and {a.kind, b.kind} == {"discard", "riichi"}
    if reach:
        assert waits == {20}
    t.play(idx)
    events = list(t.log)
    if gave is not None:
        events.append({"seat": 1, "kind": "discard", "tiles": [gave * 4]})
    if changed:
        events.append({"seat": 0, "kind": "discard", "tsumogiri": False})
    finish = Row(
        log=events,
        result={"wins": [{"seat": 0}] if won else []},
        scores=lambda: scores or [26000, 24000, 25000, 25000],
    )
    review.settle(finish)
    assert not review.pending
    counts = Counter()
    (root,) = review.extra(set(), counts)
    assert root.obs_id == id(obs) and root.table.log == []
    assert not review.extra({id(obs)}, counts)
    return root


@pytest.mark.parametrize(
    "gave,won,quiet",
    [(1, False, True), (20, False, False), (None, False, False), (1, True, False)],
)
def test_no_release_requires_live_ron_and_opportunity(model, gave, won, quiet):
    root = collect(model, True, gave=gave, won=won)
    assert root.kind == ("tactics_riichi_quiet" if quiet else "tactics_riichi")


def test_dama_requires_unchanged_hand_win_and_rank(model):
    assert collect(model, False, won=True).kind == "tactics_dama_flat"
    assert collect(model, False).kind == "tactics_dama"
    assert collect(model, False, won=True, changed=True).kind == "tactics_dama"
    assert (
        collect(model, False, won=True, scores=[24000, 30000, 23000, 23000]).kind
        == "tactics_dama"
    )


def test_legal_paired_replay_is_reproducible(model):
    root = collect(model, True, gave=3)
    assert root.nonce == collect(model, True, gave=3).nonce
    labels, counts = {}, Counter()
    cf.evaluate([root], 2, lambda *_: model, infer, labels, counts, paired_walls=True)
    pair = labels["branch", root.obs_id]
    assert len(set(pair.wall_seeds)) == 2 and len(pair.trial_gaps) == 2
    assert counts["branch_pairs"] == 1 and counts["branch_wall_trials"] == 2
    assert root.table.log == []


def test_width_is_visible_same_shanten_and_distinct_masked_discards():
    table = Row(choices=[Row(kind="discard", tiles=[x]) for x in (4, 8, 12, 16, 5)])
    obs = Row(
        choices=np.array([[1, 0, 1], [1, 0, 2], [1, 0, 3], [0, 0, 0], [1, 0, 5]]),
        shape=np.array(
            [
                [1, 0, 0, 0.1, 0.125],
                [1, 0, 0, 0.3, 0.25],
                [2, 1, 0, 0.4, 0.5],
                [0, 0, 0, 0, 0],
                [1, 0, 0, 0.5, 0.75],
            ]
        ),
    )
    assert width_pair(table, obs, 0) == (1, "narrow")
    obs.choices[4, 0] = 0
    assert width_pair(table, obs, 1) == (0, "wide")
    obs.shape[1, 3] = 0.1
    assert width_pair(table, obs, 0) is None
    obs.shape[1, 3] = 0.3
    obs.shape[1, 4] = 0.125
    assert width_pair(table, obs, 0) is None


@pytest.mark.parametrize(
    "tag,gaps,winner,consistent",
    [
        ("dama_flat", (10, 20), "riichi", True),
        ("riichi_quiet", (-1, 2), "dama", False),
        ("wide", (1, -1), "tie", False),
        ("narrow", (-2, -1), "narrow", True),
    ],
)
def test_selection_outcome_is_not_the_training_label(tag, gaps, winner, consistent):
    counts = Counter()
    record_result(
        Row(kind="tactics_" + tag),
        cf.Comparison(1, 2, sum(gaps) / 2, trial_gaps=gaps),
        counts,
    )
    assert counts[f"tactics.outcome.{tag}.{winner}"] == 1
    assert counts[f"tactics.consistent.{tag}.{winner}"] == int(consistent)


def test_only_future_wg_normal_updates():
    cmd = recipe.command("public_players_forecast_critic", "train", experiment="WG")
    cfg = train.training_config(train.parse_args(cmd[4:])[1])
    old = cfg.copy()
    assert old.pop("tactics_prism_from") == 25
    assert cfg["defense_prism_from"] == 78 and cfg["branches_per_match"] == 2
    assert train.compatible_resume(old, cfg, completed=8)
    assert not train.compatible_resume(old, cfg, completed=25)
    assert train.WC_SCHEDULE.index("normal", 24) + 1 == 30
