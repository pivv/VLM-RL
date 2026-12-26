"""Extra WC defense comparisons and predictor-only hard examples."""

from collections import Counter
from types import SimpleNamespace as Row

import numpy as np
import pytest

from experiments import mahjong_counterfactual as cf
from experiments import mahjong_ppo as train
from experiments import mahjong_recipe as recipe
from experiments.mahjong_aux_replay import AuxiliaryReplay
from experiments.mahjong_defense import DefenseReview
from experiments.mahjong_parallel import infer, keys
from play.mahjong.table import Table
from vlm_rl.envs.mahjong import opponents

from .test_t_inputs import policy


def decision(played=0, *, actor=0, critic=0, threat=True, risk_errors=False):
    review = DefenseReview(10, 2, risk_errors=risk_errors)
    counts = Counter()
    table = Row(
        turn=0,
        choices=[Row(kind="discard", tiles=[t]) for t in (4, 8, 12)],
        scores=lambda: [30000, 27000, 23000, 20000],
        log=[{"kind": "discard", "seat": 0}],
    )
    obs = Row(
        choices=np.array([[1, 0, 1], [1, 0, 2], [0, 0, 3]]),
        shape=np.array([[0, 0, 1, 0, 1], [1, 1, 0, 0, 0], [0, 0, 1, 0, 2]]),
    )
    labels = np.full(opponents.TARGET_SHAPE, -1, dtype=np.int16)
    labels[0, 0] = int(threat)
    labels[0, 1 + opponents.FACES : 3 + opponents.FACES] = [0, 1]
    supervision = {id(obs): labels}
    review.observe(
        table,
        obs,
        played,
        (np.array([0.3, 0.1] + [0.0] * 12), actor, critic),
        supervision,
        counts,
    )
    return review, table, obs, supervision, counts


@pytest.mark.parametrize(
    ("win", "after", "played", "kind"),
    [
        ({"seat": 1, "from": 0}, [22000, 35000, 23000, 20000], 0, "drop"),
        ({"seat": 1, "from": 0}, [29000, 28000, 23000, 20000], 0, "ron"),
        ({"seat": 0}, [36000, 25000, 21000, 18000], 0, "push"),
        ({"seat": 1}, [28000, 33000, 21000, 18000], 1, "fold"),
    ],
)
def test_third_slot_never_displaces_existing_comparisons(win, after, played, kind):
    review, t, o, sup, counts = decision(played)
    t.result = {"wins": [win]}
    t.scores = lambda: after
    review.settle(t)
    selector = cf.Selector(10, 2, prism=True)
    selector.saved = [(1, Row(obs_id=100)), (2, Row(obs_id=101))]
    selector.finals = [Row(obs_id=102)]
    (root,) = review.extra(selector, counts)
    assert [r.obs_id for _, r in selector.saved] == [100, 101]
    assert selector.finals[0].obs_id == 102
    assert root.kind == "defense_" + kind and root.actions == (played, 1 - played)
    assert root.table.scores()[0] == 30000 and root.obs_id == id(o)
    assert ("branch", id(o)) not in sup
    assert counts["defense.added"] == 1
    selector.saved[0] = (1, Row(obs_id=id(o)))
    assert review.extra(selector, Counter()) == []


@pytest.mark.parametrize(
    "mode", ["chankan", "forced", "no_threat", "next_round", "expired"]
)
def test_no_misattributed_discard(mode):
    review, t, o, _, counts = decision(threat=mode != "no_threat")
    t.result = {"wins": [{"seat": 1, "from": 0}]}
    if mode == "chankan":
        t.log.append({"kind": "chakan", "seat": 0})
    if mode in ("forced", "expired"):
        t.choices = t.choices[:1]
        for _ in range(3 if mode == "expired" else 1):
            review.observe(t, o, 0, None, {}, counts)
        if mode == "expired":
            t.result = {"wins": [{"seat": 0}]}
    if mode == "next_round":
        t.result = {"wins": []}
        review.settle(t)
        t.result = {"wins": [{"seat": 0}]}
    review.settle(t)
    assert review.extra(cf.Selector(10, 2), counts) == []
    assert counts["defense.skipped"] == 1


def test_risk_error_compares_only_inverted_legal_discards_once():
    r, _, o, sup, counts = decision(risk_errors=True)
    selector = cf.Selector(10, 2)
    (root,) = r.extra(selector, counts)
    assert root.kind == "defense_ron_error" and root.actions == (1, 0)
    assert sup["risk_error", id(o)] and ("branch", id(o)) not in sup
    selector.finals = [root]
    assert not r.extra(selector, Counter())
    assert not decision(risk_errors=True, threat=False)[0].pools


def test_actor_q_disagreement_and_error_are_independent():
    r, t, o, sup, counts = decision(critic=1)
    t.result = {"wins": []}
    r.settle(t)
    (root,) = r.extra(cf.Selector(10, 2), counts)
    assert root.kind == "defense_q" and root.actions == (0, 1)
    assert sup["risk_error", id(o)] and ("risk_error", id(o)) in keys(o)
    r, t, o, sup, counts = decision()
    assert sup["risk_error", id(o)]
    assert not r.extra(cf.Selector(10, 2), counts)


@pytest.mark.parametrize("compact", [True, False])
def test_auxiliary_error_sampling_survives_checkpoint(compact):
    from vlm_rl.envs.mahjong.policy import encode

    o = encode(Table((), 314).observation)
    replay = AuxiliaryReplay(1, 5, compact=compact)
    labels = np.zeros(opponents.TARGET_SHAPE, dtype=np.int8)
    paths = [Row(steps=[Row(obs=o)])]
    replay.collect(paths, {id(o): labels, ("risk_error", id(o)): True})
    restored = AuxiliaryReplay.restore(replay.state_dict())
    assert restored.strata[0] == "ron_error"
    restored.collect(paths, {id(o): labels})
    assert restored.strata[0] == "other" and "ron_error" not in restored.state_dict()


def test_defense_inference_keeps_ppo_and_uses_legal_actions():
    p = policy("WC")
    obs = [p.encode(Table((), i).observation) for i in (7, 14)]
    base = infer(p, obs, [0.35, 0.87], True)
    new = infer(p, obs, [0.35, 0.87], "defense")
    for o, b, n in zip(obs, base, new, strict=True):
        assert b[:3] == n[:3]
        risk, actor, critic = n[-1][1]
        assert o.choices[actor, 0] and o.choices[critic, 0]
        assert risk.shape == (14,) and np.isfinite(risk).all()


def test_only_future_matches_gain_the_extra_slot():
    cmd = recipe.command("public_players_forecast_critic", "train", experiment="WC")
    cfg = train.training_config(train.parse_args(cmd[4:])[1])
    old = cfg.copy()
    assert old.pop("defense_prism_from") == 78
    assert cfg["branches_per_match"] == 2
    assert train.compatible_resume(old, cfg, completed=72)
    assert not train.compatible_resume(old, cfg, completed=78)
    assert (
        train.WC_SCHEDULE[77] == "normal" and "normal" not in train.WC_SCHEDULE[72:77]
    )


def test_progress_excludes_matches_before_defense_activation(tmp_path):
    import json

    cmd = recipe.command("public_players_forecast_critic", "train", experiment="WC")
    cfg = train.training_config(train.parse_args(cmd[4:])[1])
    (tmp_path / "config.json").write_text(json.dumps(cfg))
    base = {
        "kind": "self_play",
        "matches": 8,
        "start": "normal",
        "placement_source": "demo",
        "seconds": 15,
    }
    rows = [
        {**base, "iteration": 72, "normal_matches_seen": 96},
        {
            **base,
            "iteration": 78,
            "normal_matches_seen": 104,
            "defense.matches": 8,
            "defense.added": 7,
            "defense.skipped": 1,
        },
    ]
    (tmp_path / "metrics.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    stage = recipe.progress(tmp_path)["stages"]["normal"]
    assert stage["matches"] == 16
    assert stage["defense.coverage"] == 7 / 8
    assert stage["defense.extra_rollouts"] == 28
