"""Late-game sampling, retained branches and placement diagnostics."""

from collections import Counter
from random import Random
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from experiments import mahjong_wu_prism as prism
from experiments.mahjong_counterfactual import Root
from experiments.mahjong_wu_special import Specialty
from experiments.mahjong_wu_standings import Standing
from play.mahjong.table import Table
from vlm_rl.envs.mahjong import wt_batch

from .test_wu_tables import imported


@pytest.mark.parametrize("enabled", [False, True])
def test_native_declaration_review(enabled, capsys):
    from experiments.mahjong_wu_standings import cases

    from .test_riichi_kan import READY, deal

    with wt_batch.feature_backend("cpu"):
        n = 8
        tables = imported([deal(READY, [33]) for _ in range(n)])
        pool = tables[0].pool
        slots = 2 * torch.arange(n)
        state = pool.states[::2]
        state[:, 38] = 17
        state[0, 0] = 7
        state[0, 4:8] = torch.tensor([400, 200, 200, 200])
        # South has declared, West has called and North is silently ready.
        state[0, 57 + 28] |= 4
        state[3, 57 + 28] |= 4
        state[:2, 59 + 56] = 1
        state[:2, 60 + 56] = 6
        # A concealed kan remains closed. West round is not South 4.
        state[5, 59 + 56] = 1
        state[5, 60 + 56] = 8
        state[5, 0] = 8
        sampler = {i: SimpleNamespace(rng=Random(i)) for i in range(n)}
        flow = SimpleNamespace(
            keys=[(i, 0) for i in range(n)], slots=slots, edges=torch.arange(n)
        )
        bank = Specialty(
            SimpleNamespace(pool=pool, budget=2),
            flow,
            sampler,
            sampler,
            {},
            {},
            True,
            None,
            (),
            prediction=False,
            standings=enabled,
        )
        specs = np.zeros((n, 21), np.int32)
        specs[:, 0] = slots.numpy()
        review = np.zeros((n, 32), np.int32)
        review[:, 6:13] = -1
        choices = np.zeros((n, len(tables[0].choices), 11), np.int64)
        for i, c in enumerate(tables[0].choices):
            choices[:, i, 0] = 1
            choices[:, i, 2] = tables[0].observation.hand.index(c.tiles[0]) + 1
        hold, declare = len(tables[0].choices) - 2, len(tables[0].choices) - 1
        assert tables[0].choices[declare].kind == "riichi"
        choices[:, hold, 1] = -1
        choices[:, declare, 1] = 1
        risk = np.full((n, 14), 0.1, np.float32)
        risk[:, choices[0, 2, 2] - 1] = 0.01
        labels = np.zeros((n, 926), np.int16)
        labels[0, [0, 205, 410]] = 1
        labels[5, 205] = 1
        actions = np.full(n, declare, np.int64)
        actions[3] = hold
        picks = np.zeros((n, 8), np.int32)
        picks[6, 0] = 8  # reserved final
        picks[7, :4] = (1, 0, -1, 0)  # ordinary slot already took this observation
        quotes = np.zeros((n, 4, 232), np.int64)
        quotes[1:3, :, 0] = [declare + 1, declare + 1, hold + 1, hold + 1]
        quotes[1:3, :, 2] = [1, 4, 1, 4]
        quotes[1:3, :, 3] = 1
        quotes[1:3, :, 22] = [2, 3, 2, 3]
        quotes[1:3, :, 23] = [58, 58, 39, 39]
        quotes[2, [1, 2, 3], 22] = 0
        keep = bank.step(
            specs,
            review,
            picks,
            choices,
            quotes,
            np.zeros((n, 14, 6), np.float32),
            labels,
            np.full((n, 2), declare, np.int64),
            None,
            None,
            risk=risk,
            actions=actions,
        )
        assert all(keep)
        # Settlement is retrospective. Changing West's meld now must not
        # change its classification at the declaration.
        state[:, 59 + 56] = 0
        state[:, 533] += 1
        state[1, 533] += 4
        state[:3, 22:24] = torch.tensor([1, 8])
        state[:2, 258:260] = torch.tensor([2, 0])
        state[0, 22] = 2
        state[0, 274:276] = torch.tensor([3, 0])
        state[2, 258:260] = torch.tensor([0, 0])
        _, report = bank.close(flow, None, [], tables)
        counts = Counter()
        decisions = []
        for i, row in enumerate(report):
            bank.references[i][17] = (123, tables[i])
            groups = bank.bind(i, SimpleNamespace(saved=[], finals=[]), row, counts)
            assert not any(groups[j] for j in (0, 1, 2, 4))
            if i >= 6:
                assert not groups[3]
                continue
            (decision,) = groups[3]
            assert decision.actions == ((hold, declare) if i == 3 else (declare, hold))
            decisions.append(decision)
        assert not bank.placements  # never repeat a declaration in the rank slot
        if not enabled:
            assert all(d.commitment is None for d in decisions)
            assert not counts["commitment.all.offered"]
            return
        assert [set(cases(d.commitment.tags)) for d in decisions] == [
            {"direct", "leader", "reach", "open", "open_ready", "silent", "s4_1"},
            {"later", "open", "wide", "first_value", "gain_small"},
            {"won", "thin", "unlock"},
            {"held", "held_end", "held_reach"},
            {"ordinary"},
            {"silent"},
        ]
        for r in decisions:
            tag = r.commitment
            hint = [65535, 0, 0, 0, 0, 0, 0, -1, 3, 4, 5, 1, -1, -1, 0, 0]
            tag.include(r, hint)
            assert len(r.actions) == 6 and r.actions[2:] == (2, 3, 4, 5)
            tag.account(
                r,
                [
                    SimpleNamespace(alternative=i, gap=g)
                    for i, g in zip(r.actions[1:], (1, 2, 0, 0, 0), strict=True)
                ],
                counts,
            )
        assert counts["commitment.all.dama"] == 5
        assert counts["commitment.held.riichi"] == 1
        assert counts["commitment.direct.better"] == 1
        assert counts["commitment.open.paid"] == 2
        assert (
            counts["commitment.open_ready.paid"]
            == counts["commitment.silent.paid"]
            == 1
        )
        assert not counts["commitment.reach.paid"]
        row = dict(
            start="normal",
            iteration=3,
            learner_session={"rank_prism_version": 3},
            **counts,
        )
        prism.show(
            [dict(row, iteration=2, learner_session={"rank_prism_version": 2}), row], 10
        )
        log = capsys.readouterr().out
        assert "3~3회" in log and "순위 PRISM v3" in log and "리치 PRISM" in log
        assert "남4국 선두" in log and "해당 상대에게 방총 2건" in log


@pytest.mark.parametrize(
    "enabled,late_lead,west",
    [
        (True, False, False),
        (True, True, False),
        (False, False, False),
        (True, False, True),
        (False, False, True),
    ],
)
def test_native_standings(enabled, late_lead, west, capsys):
    with wt_batch.feature_backend("cpu"):
        n = 8
        tables = imported([Table((), 710, 169) for _ in range(n)])
        pool = tables[0].pool
        slots = torch.arange(n) * 2
        state = pool.states[::2]
        state[:, 38] = 17
        state[:, 0] = torch.tensor([5, 6, 7, 6, 7, 6, 7, 7])
        if west:
            state[:, 0] = torch.tensor([5, 8, 9, 10, 11, 8, 11, 11])
        if late_lead:
            state[5, 0] = 7
        state[:, 1] = state[:, 0] % 4
        seat = tables[0].turn
        for i, score in enumerate((100, 100, 100, 140, 200, 350, 100, 140)):
            state[i, 4:8] = torch.tensor([score, 300, 180, 135]).roll(seat)
        flow = SimpleNamespace(
            keys=[(i, 0) for i in range(n)], slots=slots, edges=torch.arange(n)
        )
        bank = Specialty(
            SimpleNamespace(pool=pool, budget=2),
            flow,
            {i: SimpleNamespace(rng=Random(i)) for i in range(n)},
            {},
            {},
            {},
            True,
            None,
            (),
            prediction=False,
            standings=enabled,
        )
        specs = np.zeros((n, 21), np.int32)
        specs[:, 0] = slots.numpy()
        review = np.zeros((n, 32), np.int32)
        review[:, 6:13] = -1
        choices = np.zeros((n, len(tables[0].choices), 11), np.int64)
        cuts = {}
        for i, c in enumerate(tables[0].choices):
            if c.kind == "discard":
                cuts.setdefault(c.tiles[0] // 4, i)
        a, b, twin, attack, trap = list(cuts.values())[:5]
        for i in (a, b, attack, trap):
            choices[:, i, 0] = 1
            choices[:, i, 2] = (
                tables[0].observation.hand.index(tables[0].choices[i].tiles[0]) + 1
            )
        outcomes = np.zeros((n, 2, 232), np.int64)
        outcomes[1, 0, [0, 2, 3, 22, 23]] = (b + 1, 1, 1, 1, 40)
        outcomes[2, 0, [0, 2, 3, 22, 23]] = (a + 1, 2, 1, 1, 10)
        outcomes[2, 1, [0, 2, 3, 22, 23]] = (b + 1, 3, 1, 1, 10)
        # A third-place retreat can also raise a rank via a different cut.
        outcomes[3, 0, [0, 2, 3, 22, 23]] = (attack + 1, 1, 1, 1, 40)
        risk = np.zeros((n, 14), np.float32)
        risk[:, choices[0, attack, 2] - 1] = 0.1
        risk[:, choices[0, trap, 2] - 1] = 0.05
        # Same hand slot, opposite declaration flags, cheaper retreat elsewhere.
        choices[7, a, 1] = 1
        choices[7, twin, :3] = [1, -1, choices[7, a, 2]]
        labels = np.zeros((n, 926), np.int16)
        labels[7, 0] = 1
        # Seed 6 draws the oracle check. The lowest public risk would deal in.
        labels[6, 0] = labels[6, 35 + choices[6, trap, 2] - 1] = 1
        shape = np.zeros((n, 14, 6), np.float32)
        if late_lead:
            state[5, 4 + seat] = 335
            shape[5, :, 0] = 1 / 3
            # Losing 1000 to a nondealer would retain the lead.
            j = next(j for j in range(3) if (seat + j + 1) % 4 != state[5, 1])
            pos = choices[5, a, 2] - 1
            labels[5, 205 * j + np.array([0, 35 + pos, 49 + pos])] = [1, 1, 10]
        risk[:, choices[0, a, 2] - 1] = 0.2
        keep = bank.step(
            specs,
            review,
            np.zeros((n, 8), np.int32),
            choices,
            outcomes,
            shape,
            labels,
            np.full((n, 2), a, np.int64),
            None,
            None,
            risk=risk,
            actions=np.full(n, a, np.int64),
        )
        state[3:6, 4 + seat] = 95
        _, report = bank.close(flow, None, [], tables)
        counts = Counter()
        for i, row in enumerate(report):
            bank.references[i][17] = (123, tables[i])
            bank.bind(i, SimpleNamespace(saved=[], finals=[]), row, counts)
        if not enabled:
            assert not bank.placements and not counts["standing.matches"]
            return
        assert counts["standing.matches"] == 8 and counts["standing.nominated"] == 7
        assert all(keep[1:])
        assert [bank.placements[i].kind for i in range(1, 7)] == [
            "comeback_value",
            "comeback_wait",
            "escape_third",
            "challenge_first",
            "protect_first",
            "comeback_fourth",
        ]
        expected = (
            [20, 21, 18, 15, 8, 23]
            if west
            else [
                6,
                7,
                4,
                3,
                int(late_lead),
                7,
            ]
        )
        assert [bank.placements[i].standing.bucket for i in range(1, 7)] == expected
        from experiments.mahjong_wu_effect import tags

        leader = tags(bank.placements[5])
        assert "lead_retreat" in leader
        if west:
            assert set(leader) == {"rank_w1_1", "lead_ready", "lead_retreat"}
            for i, stage in enumerate(("w1", "w2", "w3", "w4", "w1", "w4"), 1):
                root = bank.placements[i]
                rank = [4, 4, 3, 2, 1, 4][i - 1]
                assert tags(root)[0] == f"rank_{stage}_{rank}"
                root.standing.account(
                    root, [SimpleNamespace(alternative=b, gap=1)], counts
                )
                assert counts[f"standing.{stage}.{rank}.n"] == 1
                assert counts[f"standing.{stage}.{rank}.dropped"] == int(i in (3, 4, 5))
            assert not any(k.startswith("standing.s") for k in counts)
            prism.show(
                [
                    dict(
                        counts,
                        start="normal",
                        iteration=1,
                        learner_session={"rank_prism_version": 6},
                    )
                ],
                1,
            )
            log = capsys.readouterr().out
            assert "서1국 2" in log and "서4국 2" in log and "실행 6 " in log
            assert "서4국 2위" in log and "서3국 3위" in log
        elif late_lead:
            assert {"rank_s4_1", "lead_one", "lead_close", "lead_cheap"} <= set(leader)
        else:
            assert set(leader) == {"rank_s3_1", "lead_ready", "lead_retreat"}
        assert bank.placements[1].standing.flags & 2
        assert bank.placements[1].standing.support == trap
        assert bank.placements[3].standing.support == attack
        assert bank.placements[3].standing.flags & 1024
        assert bank.placements[6].standing.support == attack
        assert bank.placements[6].standing.flags & 512
        for i, r in bank.placements.items():
            assert r.actions == (a, twin if i == 7 else b)
            assert bool(r.standing.flags & 4) == (i in (3, 4, 5))
        assert bank.placements[3].standing.gap == 5
        pair = bank.placements[7]
        assert pair.kind == "escape_third" and pair.standing.retreat == b
        assert pair.standing.support == b
        assert pair.standing.flags & (8 | 16 | 64 | 256) == 8 | 16 | 64 | 256
        pair.standing.include(pair, [(1 << 27) - 1, *([0] * 15)])
        assert pair.actions == (a, twin, b)
        pair.standing.account(
            pair,
            [
                SimpleNamespace(alternative=twin, gap=2),
                SimpleNamespace(alternative=b, gap=3),
            ],
            counts,
        )
        assert (
            counts["standing.pair.third.dama"] == counts["standing.retreat_better"] == 1
        )


def test_seven_standing_keeps_both_rules_top_three_and_exploration(capsys):
    choices = [SimpleNamespace(kind="discard", tiles=[4 * i]) for i in range(10)]
    choices[1] = SimpleNamespace(kind="riichi", tiles=[0])
    choices[8] = SimpleNamespace(kind="discard", tiles=[4 * 5 + 1])
    table = SimpleNamespace(choices=choices)
    tag = Standing(5, 9, 3, 30, 8, 2, 2)
    hint = [511, 0, *([-1] * 6), 0, -1, 3, 4, 5, 1, -1, -1, 0, 0]
    counts = Counter()
    for _ in range(2):
        root = Root(5, 10, "escape_third", (0, 1), table, 45, standing=tag)
        tag.include(root, hint)
        assert root.actions[:6] == (0, 1, 2, 3, 4, 5)
        assert root.actions[6] in (6, 7)
        assert root.standing.exploration == root.actions[6]
        root.standing.account(
            root,
            [SimpleNamespace(alternative=i, gap=int(i == 2)) for i in root.actions[1:]],
            counts,
        )
    assert counts["standing.rule2"] == counts["standing.seventh"] == 2
    assert counts["standing.random_added"] == counts["standing.s4.3.unpaired"] == 2
    assert counts["standing.rules_better"] == counts["standing.rules_outside"] == 2
    assert (
        not counts["standing.random_better"] and counts["standing.random_outside"] == 2
    )
    assert not counts["standing.s4.3.tie"]
    from experiments.mahjong_wu_standings import show

    show(counts, 0)
    assert "규칙 2개 2/2" in capsys.readouterr().out
    # Q overlaps the original pair, and there is no unseen legal face.
    tag = Standing(5, 2, 3, 30, 0, support=2)
    root = Root(5, 10, "escape_third", (0, 1), table, 45, standing=tag)
    hint[0], hint[-8:-5] = 15, [0, 2, 3]
    tag.include(root, hint)
    assert root.actions == (0, 1, 2, 3) and root.standing.exploration == -1


def test_standing_keeps_rule_when_favorites_agree_and_separates_settings(capsys):
    tag = Standing(5, 2, 3, 52, 4)
    root = Root(5, 102, "escape_third", (0, 1), None, 0, standing=tag)
    hint = [127, 0, 0, 0, 0, 0, 2, -1, 3, 4, 5, 1, -1, -1, 0, 0]
    tag.include(root, hint)
    assert root.actions == (0, 1, 2, 3, 4, 5)
    with pytest.raises(ValueError, match="invalid"):
        tag.include(root, [3, *hint[1:]])
    counts = Counter()
    tag.account(
        root,
        [
            SimpleNamespace(alternative=i, gap=g)
            for i, g in enumerate([8, 1, 4, -2, 0], 1)
        ],
        counts,
    )
    assert counts["standing.s4.3.q"] == counts["standing.s4.3.other"] == 1
    assert counts["standing.s4.3.medium"] == counts["standing.s4.3.dropped"] == 1
    row = dict(
        start="normal",
        iteration=2,
        branch_steps=1000,
        learner_session={"rank_prism": True},
        **{
            "standing.matches": 1,
            "branch_kind.escape_third": 1,
            "prism_kind.escape_third.steps": 125,
        },
        **counts,
    )
    prism.show([dict(row, iteration=1, learner_session={}), row], 10)
    log = capsys.readouterr().out
    assert "남4국 3위" in log and "대상 1반장" in log and "2~2회" in log
    assert "분기 스텝 125 (12.5%)" in log
    latest = dict(
        row,
        iteration=3,
        matches=2,
        learner_session={"rank_prism": True, "rank_prism_version": 2},
    )
    prism.show([row, latest], 10)
    log = capsys.readouterr().out
    assert "3~3회" in log and "순위 0.50" in log and "순위 PRISM v2" in log
    assert not prism.retain(([root], []), prism.parse_keep("escape_third=0"), counts)[0]


def test_south_entry_renchan_and_repeated_drop():
    from experiments import mahjong_wu_rank_audit as audit

    base = [34000, 26000, 20000, 20000]
    lost = [34000, 26000, 19000, 21000]
    game = {
        "ranks": [1, 2, 4, 3],
        "rounds": [
            {"round": 5, "scores": base},
            {"round": 6, "scores": lost, "wins": []},
            {"round": 6, "scores": base},
            {"round": 7, "scores": base},
            {
                "round": 8,
                "scores": lost,
                "wins": [{"seat": 3, "from": 2}],
                "actions": [{"kind": "riichi", "seat": 3}],
            },
        ],
    }
    c = Counter()
    audit.entries(game, [False, False, True, True], c)
    for r in (6, 7):
        assert c[True, r, 3, 4] == c[True, r, 4, 3] == 1
        assert c[True, r, "riichi"] == 1
        assert not c[True, r, "draw"]
        assert (
            sum(
                c[owner, r, i, j]
                for owner in (True, False)
                for i in range(1, 5)
                for j in range(1, 5)
            )
            == 4
        )
    assert audit.drop_cause(game["rounds"][-1], 0) == "other"
    assert audit.drop_cause({"wins": [{"seat": 2}]}, 0) == "tsumo"


@pytest.mark.parametrize(
    ("kind", "declared", "forced", "source"),
    [
        ("riichi", False, False, "declare"),
        ("discard", True, True, "locked"),
        ("discard", False, False, "choice"),
        ("discard", False, True, "forced"),
        ("chakan", False, False, "kan"),
    ],
)
def test_drop_separates_winner_style_and_payer_action(
    tmp_path, capsys, kind, declared, forced, source
):
    import json

    from experiments import mahjong_wu_rank_audit as audit

    def move(seat, action, deal=1):
        return {"seat": seat, "action": [action], "deal": deal, "forced": forced}

    # A declaration on an earlier hand must not affect this one. Seat 3's
    # open ron can be against a declaration, a locked discard or a free choice.
    moves = [move(2, "riichi", 0), move(3, "pon")]
    if declared:
        moves.append(move(2, "riichi"))
    moves.extend([move(2, kind), move(0, "pass"), move(3, "ron")])
    match = {
        "seed": 42,
        "focal": 2,
        "ranks": [1, 2, 4, 3],
        "rounds": [
            {"round": 6, "scores": [32000, 28000, 21000, 19000]},
            {
                "round": 7,
                "scores": [32000, 28000, 17000, 23000],
                "wins": [{"seat": 3, "from": 2}],
                "actions": [{"kind": "pon", "seat": 3}],
            },
        ],
    }
    path = tmp_path / "42-ppo.json"
    path.write_text(json.dumps({"moves": moves, "match": match}))
    identity = {"seed": 42, "focal": 2, "side": "ppo", "opponent": "mahjax"}
    rows = audit.actual([(path, None, identity, None)])
    for row in rows:
        if row["wu"]:
            assert row["last_drop_by_rank"] == [
                {"entry_rank": 3, "cause": "open", "source": source, "count": 1}
            ]
        else:
            assert not row["last_drop_by_rank"]
    assert (
        "남4국 WU  3위 출발  추락 1/1 (100.0%)  본인 방총 1" in capsys.readouterr().out
    )


def test_terminal_paired_trials_and_q_coverage():
    from experiments import mahjong_wu_rank_audit as audit

    from .test_wu_scale import build, cli, options, policy_from_config, ppo

    model = policy_from_config(
        ppo.training_config(
            build(options.settings(cli("--critic-mode", "vrpo", "--reader-passage"), 2))
        )
    ).eval()
    t = Table((), 710, 169, defer_deal=True)
    t.board.current_round = 7
    t.board.oya = 3
    t.board.player_scores[:] = [340, 260, 210, 190]
    t.deal()
    while t.observation.remaining > 0 or t.choices[0].kind != "discard":
        t.play(0)
    wall = t._state.game.mahjong_tiles.copy()
    info = {"seed": 710, "nonce": 43, "seat": t.turn, "rank": t.turn + 1}
    rows = audit.evaluate([(t, info)], model, None, 2, 12)
    assert len(info["actor_top"]) == 3
    assert all(t.choices[j].kind == "discard" for j in info["actor_top"])
    assert t.phase == "play" and np.array_equal(t._state.game.mahjong_tiles, wall)
    assert len(info["trials"]) == 2 and len(info["top"]) == 3
    for trial in info["trials"]:
        # The arena lists physical copies. The policy masks equivalent copies.
        assert {t.choices[a["action"]].tiles[0] // 4 for a in trial} == {
            c.tiles[0] // 4 for c in t.choices
        }
        assert len(trial) == len({a["action"] for a in trial}) == len(info["actions"])
        assert all(1 <= x["rank"] <= 4 and "grp" not in x for x in trial)
    c = audit.outcomes(rows)[info["rank"]]
    assert c["walls"] == 2 and c["roots"] == 1

    # One wall has an escape only outside the top three. On the other no
    # action can save the player, so that trial is not in the denominator.
    row = {
        "rank": 4,
        "actor": 3,
        "q": 0,
        "top": [0, 1, 2],
        "trials": [
            [{"action": i, "rank": r} for i, r in enumerate(ranks)]
            for ranks in ((4, 4, 4, 3), (4, 4, 4, 4))
        ],
    }
    c = audit.outcomes([row])[4]
    assert c["pivotal"] == c["worse"] == 1 and not c["exit"]


def test_rank_audit_reuses_walls_and_excludes_terminal_arms(
    tmp_path, monkeypatch, capsys
):
    import json
    import sys

    from experiments import mahjong_wu_rank_audit as audit

    actions = [
        {"index": i, "tile": tile, "kind": "riichi" if i == 5 else "discard"}
        for i, tile in enumerate((0, 4, 8, 12, 13, 12))
    ]
    # Three of four faces selected. Only one of the two copies of the
    # fourth face escapes. The riichi arm is excluded from the baseline.
    ranks = [4, 4, 4, 3, 4, 3]
    assert audit.uniform_coverage(actions, ranks) == pytest.approx(3 / 8)

    def wall(scores):
        result = []
        for j, (rank, score) in enumerate(zip(ranks, scores, strict=True)):
            a = {"action": j, "rank": rank, "utility": -rank}
            if score is not None:
                a["grp"] = score
            result.append(a)
        return result

    row = {
        "rank": 3,
        "actor": 0,
        "q": 0,
        "top": [0, 1, 3],
        "actor_top": [0, 1, 2],
        "actions": actions,
        "trials": [
            wall([0, 2, 3, 2, 0, None]),
            wall([2, None, None, 0, None, None]),
            wall([1, 2, 3, None, 1, None]),
        ],
    }
    c = audit.outcomes([row])[3]
    assert c["pivotal"] == c["q_missed_in_top"] == 3
    assert not c["actor_covered"] and not c["paired"]
    assert c["grp_walls"] == 2
    assert c["grp_correct"] == 0.5 and c["grp_tied"] == 0.25
    del row["actor_top"]
    path = tmp_path / "old.json"
    path.write_text(json.dumps({"step": 150, "grp": "grp-0314.pt", "branches": [row]}))
    monkeypatch.setattr(sys, "argv", ["rank-audit", "--from-report", str(path)])
    audit.main()
    log = capsys.readouterr().out
    assert "Actor 기록 없음" in log and "균등 추출 기대 37.5%" in log
    assert "회피 수 우세 25.0%  추정 동률 12.5%  4위 수 우세 62.5%" in log


def test_resume_rank_prism_is_a_session_change(tmp_path, monkeypatch):
    import json
    import sys

    from experiments import mahjong_wu as wu

    out = tmp_path / "wu"
    monkeypatch.setattr(wu, "watch", lambda *args: 0)
    monkeypatch.setattr(
        wu,
        "preflight",
        lambda *args: {
            "profile": "large",
            "device": "cuda",
            "critic_mode": "vrpo",
            "gpus": list(range(8)),
            "schedule": ["normal"] * 3,
            "started": "prior",
            "revision": "sample",
        },
    )
    for name in (
        "WU_PRISM_ACTIONS",
        "WU_NATIVE_PRISM",
        "WU_SPECIAL_PRISM",
        "WU_PRISM_KEEP",
        "WU_PREDICTION_PRISM_RATE",
        "WU_PREDICTION_PRISM",
    ):
        monkeypatch.delenv(name, raising=False)

    def run(*flags):
        monkeypatch.setattr(
            sys,
            "argv",
            [
                "wu",
                "train",
                "--out",
                str(out),
                "--skip-checks",
                "--critic-mode",
                "vrpo",
                "--ftt-model",
                *flags,
            ],
        )
        wu.main()
        return json.loads((out / "run.json").read_bytes())

    old = run("--no-rank-prism")
    assert not old["sessions"][-1]["rank_prism"]
    assert old["sessions"][-1]["prism_layout"] == "q2"
    del old["sessions"][-1]["rank_prism"]
    (out / "run.json").write_text(json.dumps(old))
    updated = run("--rank-prism")
    assert updated["sessions"][-1]["rank_prism"]
    assert updated["sessions"][-1]["rank_prism_version"] == 6
    assert (
        updated["schedule"] == old["schedule"]
        and updated["sessions"][0] == old["sessions"][0]
    )
    assert run()["sessions"][-1]["rank_prism"]
    monkeypatch.setenv("WU_PRISM_ACTIONS", "six")
    assert run()["sessions"][-1]["rank_prism_version"] == 6
    assert not run("--no-rank-prism")["sessions"][-1]["rank_prism"]
    assert not run()["sessions"][-1]["rank_prism"]
    assert run("--prism-preset", "classic")["sessions"][-1]["prism_layout"] == "classic"
    assert run()["sessions"][-1]["prediction_prism_rate"] == 0.5
    session = run("--prism-preset", "q2", "--prediction-prism-rate", "0.3")["sessions"][
        -1
    ]
    assert session["prism_layout"] == "q2" and session["prism_keep"]["wait_switch"] == 1
    assert run()["sessions"][-1]["prediction_prism_rate"] == 0.3


def test_grp_boundaries_and_preferences(tmp_path):
    import json

    from experiments import mahjong_wu_rank_audit as audit

    (tmp_path / "metrics.jsonl").write_text(
        '{"iteration":1,"placement_source":"progress"}\n'
        '{"iteration":2,"placement_source":null}\n'
        '{"iteration":3,"placement_source":{"file":"absent"}}\n'
    )
    assert audit.evaluator(tmp_path, 2)[0] == audit.grp.PROGRESS
    assert audit.evaluator(tmp_path, 3)[0] is None
    scores = [31000, 28000, 21000, 19000]
    boards = []
    game = {
        "ranks": [1, 2, 4, 3],
        "rounds": [
            {"round": 5, "honba": 1, "scores": scores},
            {"round": 6, "honba": 0, "scores": scores},
            {"round": 6, "honba": 1, "scores": scores},
            {
                "round": 7,
                "honba": 2,
                "scores": [31000, 28000, 18000, 22000],
                "wins": [],
            },
        ],
    }
    audit.entries(game, [False, False, True, True], Counter(), boards=boards)
    assert [b[0] for b in boards] == [[8, 6, 0, *scores], [8, 7, 2, *scores]]

    def judge(x):
        return SimpleNamespace(ranks=torch.full((len(x), 4, 4), 0.25))

    rows = audit.calibration({"test": boards}, judge)
    third = [row for row in rows if row["rank"] == 3]
    assert len(third) == 2 and all(r["wu"] and r["brier"] == 0.5625 for r in third)
    assert audit.calibration({"test": boards}, audit.grp.PROGRESS) == []
    assert json.dumps(rows, allow_nan=False)
    arms = [
        {"action": 0, "rank": 3, "grp": -1, "utility": -2},
        {"action": 1, "rank": 4, "grp": -8, "utility": -6},
    ]
    c = audit.outcomes(
        [
            {
                "rank": 3,
                "actor": 1,
                "q": 0,
                "top": [0, 1],
                "trials": [
                    arms,
                    [arms[0], dict(arms[1], grp=-1)],
                    [arms[0], {"action": 1, "rank": 4}],
                    [arms[0], dict(arms[1], rank=3)],
                    [arms[0], dict(arms[1], grp=1)],
                ],
            }
        ]
    )[3]
    assert (
        c["paired"],
        c["estimate_tie"],
        c["final_tie"],
        c["comparable"],
        c["agreement"],
    ) == (4, 1, 1, 2, 1)


def test_rank_audit_fills_missing_fourth_only_after_trying_requested_rank(monkeypatch):
    from experiments import mahjong_wu_rank_audit as audit

    def read(job):
        seed = job[2]["seed"]
        return {"match": {"scores": [seed], "ranks": [seed]}, "moves": []}, [True] * 4

    def play(t, seed, *args, inspect_move):
        inspect_move(t, {"forced": False, "deal": 0, "index": 1})
        return {"scores": [seed], "ranks": [seed]}

    def table(_, seed, game):
        return SimpleNamespace(
            turn=0,
            round=7,
            log=[],
            choices=[SimpleNamespace(kind="discard", tiles=[i]) for i in (0, 4)],
            observation=SimpleNamespace(seats=[SimpleNamespace(reached=False)]),
            scores=lambda: [100 if seed == 3 else 50, 300, 200, 80],
        )

    monkeypatch.setattr(audit, "read_game", read)
    monkeypatch.setattr(audit, "play_match", play)
    monkeypatch.setattr(audit, "Table", table)
    monkeypatch.setattr(audit.cf, "fork_table", lambda t: t)
    jobs = [
        (None, None, {"seed": seed, "opponent": "other", "side": "ppo"})
        for seed in (3, 4)
    ]
    assert audit.sample(jobs[:1], 1, 0)[0][1]["rank"] == 3
    assert audit.sample(jobs, 1, 0)[0][1]["rank"] == 4
