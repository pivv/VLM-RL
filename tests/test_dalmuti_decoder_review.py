import json
from collections import Counter
from copy import deepcopy
from random import Random
from types import SimpleNamespace

import pytest
import torch

from experiments.dalmuti_decoder_review import (
    collect,
    confirm,
    describe,
    extensions,
    matched_controls,
    missed,
    remix,
    select,
)
from experiments.dalmuti_decoder_review_report import include_checks, render, shortlist
from experiments.dalmuti_dual import SampledHandPolicy
from experiments.dalmuti_prompt import body, name, review
from vlm_rl.envs.dalmuti import DECLARE, DECLINE, JESTER, PASS, Action, DalmutiGame


def test_missed_requires_a_later_decision_and_counts_offers_separately():
    four, five = Action("play", (12,) * 4), Action("play", (12,) * 5)
    other = Action("play", (3,))
    obs = SimpleNamespace(choices=(four, five, other))
    after = SimpleNamespace(choices=(other, PASS))
    assert missed(obs, 0, None, []) == []
    assert missed(obs, 0, after, []) == [{"index": 1, "offered": 0, "used": 0}]
    neighbors = [(obs.choices, four), (obs.choices, five), (after.choices, PASS)]
    assert missed(obs, 0, after, neighbors) == [{"index": 1, "offered": 2, "used": 1}]


def test_extension_needs_physical_containment_and_low_probability():
    obs = SimpleNamespace(
        choices=(
            Action("play", (7, 7)),
            Action("play", (7, 7, 7)),
            Action("play", (7, 7, JESTER)),
            Action("play", (8, 8, 8)),
            PASS,
        )
    )
    lost = [{"index": i, "offered": 1, "used": 0} for i in (1, 2, 3)]
    probs = [0.99, 0.003, 0.005, 0.002, 0.0]
    assert extensions(obs, 0, lost, probs) == [1, 2]
    assert extensions(obs, 4, lost, probs) == []
    assert extensions(obs, 0, lost, [0.88, 0.06, 0.06, 0.0, 0.0]) == []
    lost[0]["offered"] = 2
    lost[1]["used"] = 1
    assert extensions(obs, 0, lost, probs) == []
    rows = [{"deal": i, "extensions": [1] if i else []} for i in range(4)]
    selected = select(rows, 2, 15, extension_only=True)
    assert len(selected) == 2 and all(
        r["deal"] and r["groups"] == ["extension"] for r in selected
    )


def test_remix_matches_public_state_and_preserves_tax_and_earlier_plays():
    rng = Random(87)
    different = 0
    for seed in range(16):
        game = DalmutiGame(6, seed=seed)
        while game.choices[0].kind not in ("play", "pass"):
            game.play(rng.randrange(len(game.choices)))
        start = deepcopy(game)
        for _ in range(14):
            game.play(rng.randrange(len(game.choices)))
        before = deepcopy(game)
        trial = remix(game, rng)
        assert game.hands == before.hands
        assert trial.observe(trial.turn) == game.observe(game.turn)
        assert trial.given == game.given
        different += trial.hands != game.hands
        # Reconstruct the start of play and run every public event again.
        replay = deepcopy(start)
        for seat in game.order:
            held = list(trial.hands[seat])
            for event in game.history:
                if event.player == seat and event.action.kind == "play":
                    held.extend(event.action.cards)
            replay.hands[seat] = tuple(sorted(held))
            for c in trial.received[seat]:
                held.remove(c)
            if seat in trial.order[-2:] and trial.given[seat]:
                assert min(held) >= max(trial.given[seat])
            assert replay.hands[seat].count(JESTER) == start.hands[seat].count(JESTER)
        assert Counter(sum(replay.hands, ())) == Counter(game.deck)
        replay._lead(start.turn)
        for event in game.history[len(start.history) :]:
            assert event.player == replay.turn
            replay.play(replay.choices.index(event.action))
        assert replay.hands == trial.hands
    assert different > 0


def test_selection_and_matching_have_no_rank_inputs():
    rows = [
        {
            "deal": i // 2,
            "turn": i % 2,
            "plateaus": {2: 0.6},
            "radius": 0.1 * i,
            "lost": [{"index": 1, "offered": i, "used": 0}],
            "ties": 1,
            "gate_entropy": 0.9,
            "entropy": 0.1,
            "neighbors": 64,
            "actions": ["pass", "play 3"],
            "table": [5],
            "hand": [3, 6],
        }
        for i in range(40)
    ]
    selected = select(rows, 2, 34)
    expected = deepcopy(selected)
    for r in rows:
        r["gain"] = 1000 * r["deal"]
    for a, b in zip(select(rows, 2, 34), expected, strict=True):
        assert a["groups"] == b["groups"]
    assert "rare_closed" in rows[0]["groups"] and "neglected" not in rows[0]["groups"]
    for g in {g for r in selected for g in r["groups"]}:
        assert len({r["deal"] for r in selected if g in r["groups"]}) == 2
    matches = list(matched_controls(rows, 34))
    assert len({r["deal"] for r in matches}) == len(matches) == 6
    assert all(r["deal"] != r["match"][0] for r in matches)


@torch.inference_mode()
def test_replay_features_control_and_public_plan_do_not_mix():
    torch.manual_seed(41)
    model = SampledHandPolicy(width=16, layers=1, decoder_layers=2).eval()
    refs = collect(model, 174, 12)
    games = collect(model, 201, 6)
    rows, _, n = describe(model, refs, games)
    assert 0 < len(rows) <= n
    assert all(
        0 <= r["gate_entropy"] <= 1.00001 and abs(sum(r["p"]) - 1) < 1e-5 for r in rows
    )
    game = next(g for g in games if len(g) > 2)
    root = game[1]
    probs = [float(i == root.action) for i in range(len(root.obs.choices))]
    same = confirm(model, [root.game] * 3, probs, root.action, 81)
    assert all(a == b for a, b in same["ranks"])
    window, view = review(game, 1)
    assert window.stop == 2
    payload = body("window", [view])
    observed = json.loads(payload["input"])["cases"][0]["trajectory"]
    assert observed[-1]["legal_actions"] == [name(a) for a in root.obs.choices]
    assert observed[-1]["hand"] == [c if c != JESTER else "J" for c in root.obs.hand]
    assert not set(observed[-1]) & {
        "hands",
        "gain",
        "ranks",
        "best",
        "p",
        "value",
        "plateaus",
        "gate_entropy",
        "seed",
    }
    assert all(x.obs.choices[0] not in (DECLARE, DECLINE) for x in game)


def test_queue_rejects_hidden_deal_artifacts_and_duplicates():
    row = {
        "groups": ["rare_closed"],
        "lost": [{"index": 1}],
        "best": 1,
        "p": [0.95, 0.05],
        "played": 0,
        "ranks": [(3, 2)] * 8,
        "view": {},
        "gain": 1.0,
        "deal": 4,
        "replica": 1,
    }
    row["remixed"] = {"layouts": 10, "gain": 1.0, "ranks": [(3, 2)] * 10}
    failed = dict(
        row, deal=3, remixed={"layouts": 10, "gain": 0, "ranks": [(1, 1)] * 10}
    )
    assert shortlist([failed, row, deepcopy(row)], 3) == [row]
    check = dict(row["remixed"], probs=[0.9, 0.1])
    row["checks"] = {27000: check}
    assert shortlist([row], 3) == [row]
    check["probs"] = [0.1, 0.9]
    assert not shortlist([row], 3)
    check.update(probs=[0.9, 0.1], gain=0.0, ranks=[(1, 1)] * 10)
    assert not shortlist([row], 3)


def test_later_checks_match_locked_decision_and_do_not_leak(tmp_path):
    r = {"replica": "2", "deal": 107, "turn": 1}
    check = {**r, "alternative": "play 9", "gain": -1.5}
    (tmp_path / "refresh-00002700.json").write_text(json.dumps([check]))
    public = {"trajectory": [{"played": "pass"}]}
    row = {**r, "best": 1, "actions": ["pass", "play 9"], "view": deepcopy(public)}
    include_checks(tmp_path, [row], [2700])
    assert row["view"] == public and row["checks"][27000] == check
    render(tmp_path / "index.html", [row])
    assert "REVIEW_DATA" not in (tmp_path / "index.html").read_text()
    for field, value in (("turn", 2), ("best", 0), ("deal", 18)):
        with pytest.raises(ValueError, match="different queue"):
            include_checks(tmp_path, [{**row, field: value}], [2700])
