"""The WC curriculum counts independent settlements and measured alternatives."""

from collections import Counter
from copy import deepcopy
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from experiments import mahjong_counterfactual as cf
from experiments import mahjong_grp
from experiments import mahjong_ppo as train
from experiments import mahjong_recipe as recipe
from experiments.mahjong_curriculum import WC_ENDS, WC_PHASES, endgame_table
from experiments.mahjong_decision_drills import decision_table
from experiments.mahjong_learning import call_cases
from experiments.mahjong_parallel import merge
from vlm_rl.envs.mahjong import open_yaku
from vlm_rl.envs.mahjong import yaku_distance as yd
from vlm_rl.envs.mahjong.policy import encode

from .test_t_inputs import policy


def args(name):
    cmd = recipe.command("public_players_forecast_critic", "train", experiment=name)
    return train.parse_args(cmd[4:])[1]


def test_wc_budget_and_reproducible_call_coverage():
    wc, wr = args("WC"), args("WR")
    assert wc.prism_selection and wc.generated_calls and wc.drill_batch == 32
    assert not wr.prism_selection and not wr.generated_calls and not wr.drill_batch
    assert wc.expanded_drills and not wr.expanded_drills
    assert wc.updates == 388 and wr.updates == 128
    assert WC_ENDS == (72, 144, 216, 272, 328, 388)
    for stage, phase in enumerate(WC_PHASES):
        assert phase.count("normal") == (12, 12, 12, 16, 16, 60)[stage]
        pilot = Counter(
            train.scheduled_start(wr, i)[0]
            for i in range(stage * 16 + 1, stage * 16 + 17)
        )
        del pilot["normal"]
        assert Counter(t for t in phase if t != "normal") == Counter(
            {k: n * 5 for k, n in pilot.items()}
        )
    starts = Counter()
    seen = set()
    offered = Counter()
    for i in range(1, wc.updates + 1):
        start, offset = train.scheduled_start(wc, i)
        assert train.scheduled_start(wc, i) == (start, offset)
        n = wc.batch if start == "normal" else wc.drill_batch
        block = wc.seed + (i - 1) * max(wc.batch, wc.drill_batch)
        seeds = range(block, block + n)
        assert seen.isdisjoint(seeds)
        seen.update(seeds)
        if start == "call_drill":
            assert offset == starts[start]
            for seed in seeds:
                t, name, pair = decision_table(
                    seed, 169, start, block, call_offset=offset
                )
                o = t.observation
                assert sorted(t._state.game.mahjong_tiles) == list(range(136))
                assert pair == (0, 1) and t.choices[0].kind == "pass"
                kind = t.choices[1].kind
                assert name.startswith(kind + "_")
                assert kind != "chi" or t.turn == 1
                e = encode(o, yaku_features=True)
                assert np.flatnonzero(e.choices[:, 0]).tolist() == list(pair)
                good = "no_yaku" not in name
                assert open_yaku.targets(t.board, o, e)[1].tolist() == [1, int(good)]
                pre = e.outcomes[e.outcomes[:, yd.PARENT] == 1]
                post = e.outcomes[e.outcomes[:, yd.PARENT] == 2]
                ready = "one_away" not in name
                assert ready == (kind == "daiminkan" or (offset // 96) % 2 == 1)
                assert pre[0, yd.SHANTEN] == int(not ready)
                assert (yd.TSUMO in pre[:, yd.MODE]) == ready
                assert (yd.RON in post[:, yd.MODE]) == good
                if good and kind != "daiminkan":
                    width = Counter()
                    for row in post:
                        if row[yd.MODE] == yd.RON:
                            width[row[yd.FOLLOWUP]] += row[yd.UNSEEN]
                    assert (
                        max(width.values())
                        > pre[pre[:, yd.MODE] == yd.RON, yd.UNSEEN].sum()
                    )
                if not good:
                    assert yd.TSUMO not in post[:, yd.MODE]
                offered[kind, good] += 1
                for a in pair:
                    deepcopy(t).play(a)
                if seed == block:
                    other = decision_table(seed, 169, start, block, call_offset=offset)[
                        0
                    ]
                    assert other.observation == o
                    np.testing.assert_array_equal(
                        other._state.game.mahjong_tiles, t._state.game.mahjong_tiles
                    )
        starts[start] += n
    assert offered == {(k, g): 160 for k in open_yaku.CALLS for g in (True, False)}
    assert starts.pop("normal") == 1024
    assert sum(starts.values()) == 8320
    assert recipe.planned_budget(train.training_config(wc), wc.updates, 0) == (
        1024,
        8320,
    )
    assert starts["yaku"] == 1600
    assert len(list(call_cases(range(900, 906)))) == 6


def test_rank_only_config_settles_single_hand_in_points_without_rank_labels(
    monkeypatch,
):
    p = policy("WC")
    labels = {}

    def no_rank(*args, **kwargs):
        pytest.fail("no placement lookup in synthetic starts")

    monkeypatch.setattr(mahjong_grp, "placement", no_rank)

    # Accept ron at the exercise root. The class is not an action target.
    def accept(model, obs, draws, forecast, *, actor_only=False):
        return [(1,) if actor_only else (1, 0.0, 0.0, None) for o in obs]

    starts = [112, 113, 114, 115]
    paths, stats = train.play(
        p,
        starts,
        game_type=169,
        start="endgame",
        single_round=True,
        rank_only=True,
        record_grp=True,
        round_rewards=True,
        grp_checkpoint=mahjong_grp.PROGRESS,
        supervision=labels,
        predict=accept,
    )
    assert stats["matches"] == 0 and stats["practice_rounds"] == stats["rounds"] == len(
        starts
    )
    assert "grp" not in stats and not any(
        isinstance(k, tuple) and k[0] == "rank" for k in labels
    )
    assert all(
        len(p.steps) == 1 and p.steps[0].reward == pytest.approx(1300 / 50000)
        for p in paths
    )
    assert len(paths) == len(starts)
    assert merge([stats, stats])["tie_rate"] is None
    with pytest.raises(ValueError, match="one-hand"):
        train.play(p, starts, start="normal", single_round=True, round_rewards=True)


def test_prism_protects_every_final_win_and_the_first_practice_decision():
    t, _ = endgame_table(123, 169, False, 0)
    obs = encode(t.observation)
    s = cf.Selector(123, 1, prism=True)
    for a in [0, 1, 1]:
        s.observe(t, obs, a)
    assert not s.saved and [r.actions for r in s.finals] == [(0, 1), (1, 0), (1, 0)]
    drill = cf.Selector(123, 1)
    drill.observe(t, obs, 1, practice=True)
    drill.observe(t, obs, 0, practice=True)
    assert drill.required and drill.saved[0][1].actions == (1, 0)


def test_review_uses_actual_action_and_excludes_untested_choices():
    steps = [SimpleNamespace(action=a, obs=object()) for a in (1, 0, 2)]
    comparisons = {
        ("branch", id(s.obs)): cf.Comparison(0, 1, -3000, "chi") for s in steps
    }
    model = SimpleNamespace(action_logits=lambda obs: torch.eye(3)[[1, 0, 2]])
    before = cf.review_before(model, [SimpleNamespace(steps=steps)], comparisons)
    model.action_logits = lambda obs: torch.eye(3)[[0, 0, 1]]
    stats = cf.review_after(model, before)
    assert stats["review.chi.compared"] == 3 and stats["review.chi.argmax_changed"] == 2
    assert (
        stats["review.chi.sample_compared"] == 2
        and stats["review.chi.sample_outperformed"] == 1
    )
    assert stats["review.chi.decisive"] == 2 and stats["review.chi.misses"] == 1
    assert (
        stats["review.chi.miss_gap"] == 3000
        and stats["review.chi.switched_to_winner"] == 1
    )


def test_review_requires_consistent_margin_and_unchanged_top_action():
    steps = [SimpleNamespace(action=0, obs=object()) for _ in range(4)]
    trials = [(2000, 4000), (0, 6000), (-100, 6100), (1000, 5000)]
    pairs = {
        ("branch", id(step.obs)): cf.Comparison(0, 1, 3000, "pon", v, i)
        for i, (step, v) in enumerate(zip(steps, trials, strict=True))
    }
    model = SimpleNamespace(
        action_logits=lambda obs: torch.tensor([[0.0, 0.0, -torch.inf]] * 4)
    )
    before = cf.review_before(model, [SimpleNamespace(steps=steps)], pairs)
    model.action_logits = lambda obs: torch.eye(2)[[0, 0, 0, 1]]
    stats = cf.review_after(model, before)
    assert stats["review.pon.persistent"] == 1
    rows = stats["branch_reviews"]
    assert [r["seed"] for r in rows if r["review"]] == [0]
    assert all(r["entropy"] == pytest.approx(1) and r["legal"] == 2 for r in rows)


def test_expanded_run_uses_own_endpoints_and_frozen_l(tmp_path, monkeypatch):
    from experiments import mahjong_lmn as runner
    from experiments import mahjong_lq as lq

    monkeypatch.chdir(tmp_path)
    plan = lq.plan("WC")
    assert plan["targets"] == {"L": 128, "WC": 388}
    assert plan["practice_rounds"] == 8320
    assert plan["pairs_by_match_count"] == {"288": 10, "544": 10, "1024": 50}
    assert [lq.matches_at(i, "WC") for i in WC_ENDS] == [96, 192, 288, 416, 544, 1024]
    assert runner.checkpoint("WC").name == "step-0388.pt"
    assert runner.checkpoint("L").name == "step-0128.pt"
    assert recipe.run_plan(runner.folder("WC")) == (388, 0)
    assert recipe.command(runner.ARCH, "probe", experiment="WC")[5].endswith(
        "step-0388.pt"
    )


def test_paired_stage_verdict_with_clustered_seeds():
    from experiments.mahjong_stage_eval import summarize

    def rows(delta):
        return [
            {
                "index": i,
                "before": {"points": 0, "win": 0, "deal_in": 0},
                "after": {"points": delta, "win": 0, "deal_in": 0, "first_tenpai": 0},
            }
            for i in range(48)
        ]

    assert summarize("tenpai", rows(0))["reason"] == "first_tenpai"
    assert summarize("yaku", rows(0))["verdict"] == "more_evaluation"
    assert summarize("yaku", rows(-100))["verdict"] == "extra_practice"
    assert summarize("yaku", rows(100))["verdict"] == "improved"
    grouped = summarize("dora_drill", rows(100))
    assert grouped["paired"]["points"]["blocks"] == 6
    assert grouped["verdict"] == "more_evaluation"


def test_stage_uses_only_first_settlement_and_frozen_seats():
    from experiments.mahjong_stage_eval import evaluate

    class TakeWins:
        def encode(self, obs):
            return obs

        def action_logits(self, batch):
            assert all(obs.choices[1].kind == "ron" for obs in batch)
            return torch.tensor([[0.0, 1.0]] * len(batch))

    p = TakeWins()
    rows = evaluate("endgame", {"before": p, "after": p}, p, 4)
    for r in rows:
        assert r["before"] == r["after"]
        assert r["after"]["points"] == 1300
        assert r["after"]["win"] == r["after"]["take_ron"] == 1
