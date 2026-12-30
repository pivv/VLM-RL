"""Frozen reviews, public arena decisions and paired riichi continuations."""

import json
import weakref
from collections import Counter, defaultdict

import numpy as np
import pytest
import torch

from experiments import mahjong_arena_batch as arena
from experiments import mahjong_counterfactual as cf
from experiments import mahjong_wu_audit as audit
from experiments import mahjong_wu_defense as defense
from experiments import mahjong_wu_rank_audit as rank
from experiments import mahjong_wu_scores as scores
from play.mahjong.table import Table
from vlm_rl.envs.mahjong import opponents, wt_batch, wu_table, wu_wall
from vlm_rl.envs.mahjong import wu_rollout as w
from vlm_rl.rollout import PolicyStep, Rollout

from .test_riichi_kan import READY, deal
from .test_t_inputs import policy


def test_review_release_does_not_pin_a_rollout_or_its_rollin():
    def sample():
        bank = w.Bank(torch.ones(1), None, None, [])
        bank.rollin = w.Bank(torch.ones(1), None, None, [])
        bank.review = (np.array([0]), np.zeros((1, 1, 5)))
        return PolicyStep(w.Row(bank, 0), 0, 0.0, -1.0, 0.0), None

    rows = [sample() for _ in range(8)]
    tensors = [
        weakref.ref(b.data)
        for step, _ in rows
        for b in (step.obs.bank, step.obs.bank.rollin)
    ]
    w.release_review_scores(rows + rows[:1])
    assert all(step.obs.bank.review is None for step, _ in rows)
    assert all(ref() is not None for ref in tensors)
    del rows
    assert all(ref() is None for ref in tensors)


def test_review_uses_only_selected_live_rows_in_training_order(monkeypatch):
    model = policy("WU").eval()
    obs = [model.encode(deal(READY, [n]).observation) for n in (33, 32, 31, 30)]
    c = w.Capture(check=True, review=True)
    for k, (batch, lanes) in enumerate(((obs[:3], [0, 2]), (obs[3:], [0]))):
        x = model._inputs(batch)
        logits = torch.full(x[2].shape[:2], -torch.inf)
        logits[:, 0] = 0
        logits[:, 1] = torch.arange(len(batch)) + k
        vectors = torch.zeros(*logits.shape, 4)
        vectors[:, 1, 0] = logits[:, 1] / 4
        vectors[:, 1, 3] = -logits[:, 1]
        ids = torch.tensor(lanes)
        c.append(
            batch,
            x,
            lanes,
            (ids, ids, torch.zeros(len(ids), 3)),
            review=(logits, vectors),
        )
        vectors.zero_()
        logits.zero_()

    def path(batch):
        return Rollout(
            tuple(PolicyStep(o, 0, 0.0, -1.0, 0.0) for o in batch), 0.0, True, False
        )

    pair = cf.Comparison(0, 1, 1000, "chi", (1000, 1000), 10)
    old = {("branch", id(o)): pair for o in obs[2:]}
    bank = c.finish([path([obs[3], obs[0], obs[2]])], supervision=old)
    assert bank.review[0].tolist() == [0, 2]
    a, b, d = (w.Row(bank, i) for i in range(3))
    assert w.review_scores([a, b], torch.empty(2, 2)) is None
    logits, q = w.review_scores([d, a], torch.empty(2, 44))
    assert logits[:, 1].tolist() == [2, 1] and logits[:, 2:].isneginf().all()
    assert q[:, 1, 3].tolist() == [-2, -1]

    class Frozen:
        central = decision_tokens = True
        _inputs = model._inputs

    sup = {("branch", id(o)): pair for o in (a, d)}
    stats = {}
    audit_batches = []
    before = cf.review_before(
        Frozen(),
        [path([a, b, d])],
        sup,
        tempo_gain=0.5,
        scale=8000,
        metrics=stats,
        audit_batches=audit_batches,
    )
    assert stats["prism_review_reused"] == 2 and before[3] == [2, 2]
    w.release_review_scores(before[0])
    assert bank.review is None
    assert [sup["branch", id(o)].q_target_gap for o in (a, d)] == [1500, 2500]
    assert audit_batches[0].actions[:, 1, 4].tolist() == [-1, -2]
    called = []

    def fresh(rows):
        called.append(len(rows))
        return torch.tensor([[2.0, 1.0]] * len(rows))

    monkeypatch.setattr(model, "action_logits", fresh)
    cf.review_after(model, before)
    assert called == [2]
    # The cap cannot silently substitute another step's predictions.
    tiny = w.ReviewCapture(limit=1)
    tiny.add(1, 0, logits, q, torch.tensor([0]))
    assert not tiny.batches


@pytest.mark.parametrize("personal", (False, True))
@torch.inference_mode()
def test_native_arena_decision_round_trip_and_digest(tmp_path, personal):
    from .test_wu_responses import build_policy

    m = build_policy() if personal else policy("WU").eval()
    with wt_batch.feature_backend("cpu"):
        tables = [arena.EventLane(i, 169) for i in (1222, 1223)]
        wu_wall.deal(tables)
        walls = wu_wall.WallPool()
        walls.reset(tables)
        wu_table.Engine(tables, walls).deal(tables)
        plain = arena.decisions(m, tables)
        recorded = {}
        actions = arena.decisions(m, tables, record=recorded)
        assert actions == plain
        game = tmp_path / "game.json"
        idx = next(i for i, t in enumerate(tables) if t in recorded)
        t, k = tables[idx], actions[idx]
        row = {
            "index": k,
            "forced": False,
            "action": ["discard", int(t.choices[k].tiles[0])],
        }
        data = {"moves": [row]}
        game.write_text(json.dumps(data))
        scores.save(game, "abc", [(0, recorded[t])])
        loaded = scores.load(game, data, "abc")
        assert loaded[id(row)].logits.shape == (len(t.choices),)
        assert loaded[id(row)].prob.shape == (3, 49)
        np.testing.assert_array_equal(loaded[id(row)].shanten, recorded[t].shanten)
        if personal:
            raw = m._inputs([Table((), 1222 + idx, 169).observation])
            _, _, profile = m(raw, actor_only=True, wait_predictions=True)
            expected = profile.matchup_logits[0, :, :2, :][..., [0, 1, 22]].sigmoid()
            np.testing.assert_allclose(
                loaded[id(row)].personal, expected.numpy(), atol=1e-6
            )
        else:
            assert loaded[id(row)].personal is None
        table = Table((), 1222 + idx, 169)
        v = table.observation
        _, [offline] = scores.score_batch(m, wt_batch.encode_batch(m, [v]), [v])
        np.testing.assert_allclose(offline.prob, recorded[t].prob, atol=1e-6)
        if personal:
            np.testing.assert_allclose(
                offline.personal, recorded[t].personal, atol=1e-6
            )
        label = opponents.discard_targets(table.board, v)
        stats = defaultdict(Counter)
        defense.probe(
            None, [(row, v, label, set(), None, [])], stats, lambda s: "bot", loaded
        )
        assert stats["sources"]["saved"] == 1
        assert scores.load(game, data, "other") == {}
        game.write_text(json.dumps(data) + " ")
        assert scores.load(game, data, "abc") == {}


def test_existing_audit_supplies_only_matching_actor_and_q(tmp_path):
    game = tmp_path / "mahjax" / "7-ppo.json"
    game.parent.mkdir()
    game.write_text("{}")
    dest = tmp_path / "audit.npz"
    meta = {
        "version": audit.VERSION,
        "model": "abc",
        "opponent": "mahjax",
        "seed": 7,
        "side": "ppo",
        "oracle": True,
        "game_sha256": scores.review.digest(game),
    }
    positions = [{"move": k, "wu": not k, "voluntary": True} for k in range(2)]
    audit.pack(
        dest,
        meta=audit.encoded(meta),
        positions=audit.encoded(positions),
        actor=np.ones((2, 3)),
        q=np.ones((2, 3, 4)),
        greedy=np.array([2, 1]),
        opponents=np.zeros((2, 3, 49)),
        shanten=np.zeros((2, 14)),
    )
    found = scores.archived(dest, game, "abc")
    assert list(found) == [0] and np.all(found[0].prob == 0.5)
    frozen = scores.archived(dest, game, "abc", oracle=True)
    assert list(frozen) == [0] and frozen[0][2] == 2
    assert frozen[0][1].shape == (3, 4)


def test_pairing_discards_the_same_tile_and_conditions_on_both_passing():
    t = deal(READY, [31])
    d = next(i for i, m in enumerate(t.choices) if m.kind == "riichi")
    h = next(
        i
        for i, m in enumerate(t.choices)
        if m.kind == "discard" and m.tiles == t.choices[d].tiles
    )
    info = {
        "actions": [{"index": d}, {"index": h}],
        "seed": 3,
        "nonce": 37,
        "seat": 0,
        "threat": "closed",
        "opponent": "test",
        "round": 7,
        "rank": 1,
    }
    rank.visibility([(t, info)], policy("WU").eval())
    a, b = info["actions"]
    assert a["waits"] and a["waits"].keys() == b["waits"].keys()
    assert len(a["fixed_ron_overtake"]) == 3
    assert a["fixed_ron_waits"] and all(
        x["points"] > 0 and len(x["overtakes"]) == 3 for x in a["fixed_ron_waits"]
    )
    assert all(v["pending"] is not None for v in a["waits"].values())
    assert all(v["pending"] is None for v in b["waits"].values())
    forks = list(rank.branches([(t, info)], 2))
    for i in (0, 2):
        x, y = (item[0] for item in forks[i : i + 2])
        assert x.log[-1]["tiles"] == y.log[-1]["tiles"]
        np.testing.assert_array_equal(
            x._state.game.mahjong_tiles, y._state.game.mahjong_tiles
        )
    for action in info["actions"]:
        action["later_by_seat"] = [[0.1, 0.2]] * 3
        action["loss_if_hit"] = [4100, 5200, 6300]
        action["overtake_if_ron"] = [0.5, 0.6, 0.7]
        action["overtaken_if_hit"] = [0.2, 0.3, 0.4]
    for j, (table, _, _) in enumerate(forks):
        table.phase = "end" if j == 0 else "round"
        if j >= 2:
            table.log.append({"kind": "discard", "seat": 0})
        table.result = {
            "wins": []
            if j == 1
            else [{"seat": 0, "from": 3}]
            if j == 3
            else [{"seat": 2, "from": 0, "pot": 1000, "payments": [5500, 0, 0, 0]}],
            "delta": [0] * 4,
        }
    rank.finish(forks, None, None)
    out = rank.riichi_outcomes(json.loads(json.dumps([info])))["test 전체"]
    assert out["walls"] == 2 and out["passed"] == 1
    assert out["declare_direct"] == out["declare_later"] == out["declare_only"] == 1
    assert not out["hold_later"]
    assert out["declare_paid"] == 5500 and out["declare_hit_error"] == 300
    assert out["hold_ron"] == 1
    assert out["declare_overtaken_if_hit_n"] == 1
    assert out["hold_overtake_if_ron_n"] == 0  # already ahead
    assert out["declare_overtaken_if_hit_p"] == 0.3
    info["was_ahead"][2] = False
    a["fixed_ron_overtake"][2] = 0.5
    b["fixed_ron_overtake"][2] = None
    out = rank.riichi_outcomes([info])["test 전체"]
    assert out["fixed_n"] == out["reach_only"] == out["unlock"] == 1
    assert out["declare_partial"] == 1 and not out["hold_partial"]
    assert out["hold_overtake_if_ron_n"] == out["hold_overtake_if_ron_y"] == 1
    assert out["hold_overtake_if_ron_p"] == 0.7
    np.testing.assert_allclose(out["declare_expected"], 1560)
    # Same percentage on different legal waits, across two paired walls.
    a["fixed_ron_overtake"][2] = b["fixed_ron_overtake"][2] = 1
    b["fixed_ron_waits"] = [{"unseen": 1, "overtakes": [False, False, True]}]
    a["fixed_ron_waits"] = b["fixed_ron_waits"] + [
        {"unseen": 3, "overtakes": [False, False, True]}
    ]
    out = rank.riichi_outcomes([info])["test 전체"]
    assert (
        out["hold_full"]
        == out["declare_full"]
        == out["held_copy_n"]
        == out["expanded"]
        == 1
    )
    del b["fixed_ron_waits"]
    out = rank.riichi_outcomes([info])["test 전체"]
    assert out["hold_full"] == 1 and "held_copy_n" not in out


def test_riichi_sample_includes_only_holds_on_the_actual_declarable_tile(monkeypatch):
    t = deal(READY, [33])
    d = next(i for i, c in enumerate(t.choices) if c.kind == "riichi")
    h = next(
        i
        for i, c in enumerate(t.choices)
        if c.kind == "discard" and c.tiles == t.choices[d].tiles
    )
    unavailable = next(
        i
        for i, c in enumerate(t.choices)
        if c.kind == "discard"
        and not any(r.kind == "riichi" and r.tiles == c.tiles for r in t.choices)
    )
    moves = [
        {
            "action": [t.choices[i].kind],
            "index": i,
            "seat": 0,
            "forced": False,
            "deal": 0,
        }
        for i in (h, unavailable, d)
    ]
    data = {"moves": moves, "match": {"scores": t.scores()}}
    monkeypatch.setattr(rank, "read_game", lambda job: (data, [True] * 4))

    def replay(*args, inspect_move):
        for row in moves:
            inspect_move(t, row)
        return data["match"]

    monkeypatch.setattr(rank, "play_match", replay)
    jobs = [(None, None, {"opponent": "test", "side": "ppo", "seed": 5}, {})]
    assert len(rank.declarations(jobs, 5, 1)) == 1
    samples = rank.declarations(jobs, 5, 1, include_holds=True)
    assert [r["recorded"] for _, r in samples] == [h, d]
    assert all(r["actions"] == [{"index": d}, {"index": h}] for _, r in samples)
    assert len(rank.declarations(jobs, 1, 1, include_holds=True)) == 1
    all_offers = rank.declarations(jobs, 5, 1, all_offers=True)
    assert [r["recorded"] for _, r in all_offers] == [h, unavailable, d]
    assert all("actions" not in r for _, r in all_offers)


def test_riichi_gap_uses_only_paired_passes_and_clusters_on_arena_seed():
    # Each trial and action share the same seat order. A double ron has
    # two winners, while an immediate hit censors both counterfactuals.
    reach = {"index": 2, "later_by_seat": [[0.4, 0.2]] * 3}
    hold = {"index": 1, "later_by_seat": [[0.2, 0.3]] * 3}
    hit = {"direct": False, "later_to": [0, 2], "ron_from": []}
    win = {"direct": False, "later_to": [], "ron_from": [1]}
    direct = {"direct": True}
    a = {
        "seed": 7,
        "actions": [reach, hold],
        "trials": [[hit, win], [direct, win], [hit, direct]],
    }
    b = {"seed": 8, "actions": [hold, reach], "recorded": 2, "trials": [[win, hit]]}
    old = {"seed": 9, "actions": [{}, {}], "trials": [[hit, win]]}
    assert rank.riichi_gaps([old]) == {}
    a["threat"], b["threat"] = "reach", "open"
    result = rank.riichi_gaps([a, a, b, old])
    assert result["any_hit_all"]["declare"] == 2
    assert result["any_hit_all"]["hold"] == 1
    assert result["any_hit_reach"]["observed_pp"] == 100
    assert result["any_hit_reach"]["observed_ci_pp"] is None
    assert result["any_hit_quiet"]["observed_pp"] == -100
    assert result["any_hit_all"]["observed_ci_pp"] == [-100, 100]
    np.testing.assert_allclose(result["hit_reach"]["observed_pp"], 200 / 3)
    assert result["hit"]["walls"] == 3 and result["hit"]["seeds"] == 2
    assert result["hit_declared"]["walls"] == 2 and result["hit_held"]["walls"] == 1
    assert result["hit_declared"]["gain_ci_pp2"] is None
    np.testing.assert_allclose(result["hit_higher"]["predicted_pp"], 20)
    np.testing.assert_allclose(result["hit_lower"]["observed_pp"], -200 / 3)
    np.testing.assert_allclose(result["hit"]["error_ci_pp"], [-140 / 3, 140 / 3])
    np.testing.assert_allclose(result["ron"]["observed_pp"], -100 / 9)
    assert result["hit"]["gain_pp2"] > 0 and result["ron"]["gain_pp2"] > 0
    a["trials"] = [[win, hit]]
    assert rank.riichi_gaps([a])["hit"]["gain_pp2"] < 0
    a["trials"] = [[win, direct]]
    assert rank.riichi_gaps([a]) == {}

    reach.update(self_draw=0.3, rival_draw_by_seat=[0.2, 0.1, 0.1])
    hold.update(self_draw=0.1, rival_draw_by_seat=[0.3, 0.1, 0.1])
    draw = {
        "direct": False,
        "later_to": [],
        "ron_from": [],
        "won": True,
        "rival_draw": False,
    }
    a["trials"] = [[draw, draw | {"won": False, "rival_draw": True}]]
    result = rank.riichi_gaps([a])
    np.testing.assert_allclose(result["self_draw"]["predicted_pp"], 20)
    np.testing.assert_allclose(result["self_draw"]["observed_pp"], 100)
    np.testing.assert_allclose(result["rival_draw"]["predicted_pp"], -10 / 3)
    np.testing.assert_allclose(result["rival_draw"]["observed_pp"], -100 / 3)
    assert result["hit"]["observed_pp"] == result["ron"]["observed_pp"] == 0
