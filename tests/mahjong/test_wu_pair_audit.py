"""The paired audit changes only one seat and keeps rollout effects separate."""

from collections import Counter
from types import SimpleNamespace

import pytest
import torch

from experiments import mahjong_wu_pair_audit as audit
from experiments.mahjong_riichi_drills import wait_table
from vlm_rl.envs.mahjong import wt_batch, wu_table, wu_wall
from vlm_rl.envs.mahjong.env import Choice

from .test_wu_ftt import build, mixed, ppo, setup


def test_same_view_changes_include_calls_and_distinguish_riichi_and_red(monkeypatch):
    info = dict(
        tiles=[1, 1, 1, 39, 5],
        winners=[[], [], [], [2, 3], []],
        mixed=True,
        threat="reach",
        offer=True,
    )
    monkeypatch.setattr(audit, "label", lambda *args: info)
    t = SimpleNamespace(
        board=None,
        observation=None,
        choices=[
            Choice("discard", (0,)),
            Choice("discard", (1,)),
            Choice("riichi", (1,)),
            Choice("discard", (16,)),
            Choice("discard", (17,)),
        ],
    )
    c = Counter()
    for a, b in [(0, 1), (1, 2), (3, 4), (4, 3)]:
        audit.observe(c, t, a, b, [0, 0, 0, 1, 2])
    assert c["mixed_changed"] == 2 and c["changed"] == 3 and c["declaration_only"] == 1
    assert c["on_avoid"] == c["off_avoid"] == c["push_fold"] == c["fold_push"] == 1
    assert c["start_declare"] == 1 and c["stop_declare"] == 0
    t.choices = [Choice("pass"), Choice("chi", (1, 5, 9))]
    audit.observe(c, t, 0, 1, [])
    assert c["call_changed"] == c["off_call"] == 1
    assert c["cuts"] == 4 and c["decisions"] == 5 and c["changed"] == 4


@torch.inference_mode()
def test_both_policies_reencode_previews_and_restore_the_shared_rival(monkeypatch):
    model = mixed.policy_from_config(
        ppo.training_config(build(setup("--ftt-model")))
    ).eval()
    audit.check_model(model)
    tables = [
        wu_table.Lane.from_table(wait_table(74950 + i, 169, 74950, i)[0])
        for i in (2, 4)
    ]
    jobs = [(0, "wu"), (1, "wu")]
    with (
        wt_batch.feature_backend("cpu"),
        audit.rival("self", model, 1) as (policies, _, _),
    ):
        walls = wu_wall.WallPool()
        walls.reset(tables)
        wu_table.Engine(tables, walls)
        clean = audit.batch.decisions(policies["self"], tables)
        original = audit.batch.encode
        hooks = []

        def capture(p, ts):
            hooks.append(bool(p.actor_matchup._forward_pre_hooks))
            return original(p, ts)

        monkeypatch.setattr(audit.batch, "encode", capture)
        probe = audit.Probe()
        assert probe.normal(model, tables, jobs) == clean
        probe.masked(model, tables, jobs)
        assert audit.batch.decisions(policies["self"], tables) == clean
        assert hooks == [False, True, True, False]
        assert all(probe.counts[j]["offers"] == 1 for j in jobs)
        assert not any(m._forward_pre_hooks for m in model.modules())


def row(i, start=100):
    game = dict(
        rank=1,
        last=0,
        score=5000,
        hands=10,
        win=1,
        deal_in=1,
        riichi=1,
        open=1,
        passed=1,
        later=0,
    )
    other = dict(
        game, rank=3, hands=20 if i else 10, score=-5000, deal_in=3 if i else 1
    )
    return dict(
        seed=start + i,
        seat=i % 4,
        prefix_ok=True,
        on=game,
        off=other,
        actions=dict(
            decisions=5,
            changed=1,
            mixed=1 if not i else 3,
            on_ron=0,
            off_ron=int(bool(i)),
        ),
    )


def test_seed_bootstrap_uses_focal_rank_and_pooled_denominators():
    stats = audit.summarize([row(0), row(1)])
    assert stats["rank"]["delta"] == 2 and stats["rank"]["ci"] == [2, 2]
    assert stats["score"]["delta"] == -10000 and stats["on_better"] == 2
    assert stats["deal_in"]["delta"] == pytest.approx(100 * 4 / 30 - 10)
    assert stats["deal_in"]["ci"] == pytest.approx([0, 5])
    assert stats["mixed"]["delta"] == 25 and stats["mixed"]["samples"] == [4, 4]
    assert audit.summarize([row(0)])["rank"]["ci"] is None
    with pytest.raises(ValueError):
        audit.summarize([row(0), row(0)])


def test_reuse_only_complete_pairs_and_extend_with_rotating_seats(
    tmp_path, monkeypatch, capsys
):
    args = SimpleNamespace(
        out=tmp_path, device="cpu", pairs=4, start=100, workers=1, tables=2
    )
    calls = []

    def play(args, name, players, jobs):
        calls.append(jobs)
        return [row(i) for i, _ in jobs]

    monkeypatch.setattr(audit, "play_block", play)
    for n in (4, 4, 5):
        args.pairs = n
        audit.evaluate(args, 155, "abc", None, "self")
    assert calls == [[(0, "wu"), (1, "wu")], [(2, "wu"), (3, "wu")], [(4, "wu")]]
    report = audit.review.read(next(tmp_path.rglob("*.json")))
    assert report["summary"]["pairs"] == 5
    assert [r["seat"] for r in report["rows"]] == [0, 1, 2, 3, 0]
    assert "사용 쪽 순위 우세/동률/열세 5/0/0" in capsys.readouterr().out


def test_first_difference_has_to_be_the_predicted_nonforced_wu_choice():
    a = [
        dict(index=0, wall="wall", seat=s, forced=f)
        for s, f in [(1, True), (2, False), (1, False), (1, False)]
    ]
    assert audit.prefix_matches(a, a, 1, None)
    assert not audit.prefix_matches(a, a, 1, (1, 2))
    b = [*a[:-1], dict(a[-1], index=2)]
    assert audit.prefix_matches(a, b, 1, (1, 2))
    assert not audit.prefix_matches(a, b, 1, (1, 3))
    b[1] = dict(b[1], index=4)
    assert not audit.prefix_matches(a, b, 1, (1, 2))


def test_native_audit_pairs_one_focal_seat_and_verifies_results(monkeypatch):
    args = SimpleNamespace(device="cpu", start=1752, tables=2, workers=1)
    calls = Counter()

    def scripted(self, model, tables, jobs):
        for job, t in zip(jobs, tables, strict=True):
            assert t.turn == job[0] % 4
            calls[job] += 1
            self.counts[job]["decisions"] += 1
        return [0] * len(tables)

    monkeypatch.setattr(audit.Probe, "normal", scripted)
    monkeypatch.setattr(audit.Probe, "masked", scripted)

    def opponent(model, tables):
        assert model == "rival"
        return [0] * len(tables)

    monkeypatch.setattr(audit.batch, "decisions", opponent)
    players = ({"wu": "focal", "self": "rival"}, {}, False)
    rows = audit.play_block(args, "self", players, [(0, "wu"), (1, "wu")])
    assert len(calls) == 2 and len(rows) == 2
    assert all(r["prefix_ok"] and r["on"] == r["off"] for r in rows)
    assert audit.summarize(rows)["rank"]["delta"] == 0
