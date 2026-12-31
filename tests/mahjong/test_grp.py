from collections import Counter
from types import SimpleNamespace

import pytest
import torch

from experiments import mahjong_counterfactual as cf
from experiments import mahjong_ppo as ppo
from experiments.mahjong_grp import BONUS, GlobalReward, examples, train
from experiments.mahjong_parallel import merge
from play.mahjong.table import Table
from vlm_rl.rollout import PolicyStep


def match(seed):
    return {
        "seed": seed,
        "length": 8,
        "boundaries": [
            [3, 1, 25000, 25000, 25000, 24000],
            [5, 0, 22000, 26000, 25000, 27000],
        ],
        "ranks": [2, 3, 1, 4],
        "points": [6.0, -16.0, 38.0, -28.0],
    }


def test_boundary_excludes_future_and_accounts_for_deposits_and_placement_once():
    g = match(7)
    x, order, change, _, weights = examples([g])
    alt = examples([dict(g, ranks=[1, 2, 3, 4], points=[35, 5, -15, -25])])
    assert torch.equal(alt[0], x) and not torch.equal(alt[1], order)
    assert weights.tolist() == [0.5, 0.5]
    assert change.sum(1).tolist() == [1000, 0]
    placement = torch.tensor(BONUS)[torch.tensor(g["ranks"]) - 1]
    total = x[:, 3:] - 25000 + change + placement
    torch.testing.assert_close(total, 1000 * torch.tensor([g["points"]] * 2))
    pred = GlobalReward()(x)
    assert pred.order_logits.shape == (2, 24)
    for axis in (1, 2):
        torch.testing.assert_close(pred.ranks.sum(axis), torch.ones(2, 4))
    torch.testing.assert_close(
        pred.score_change.sum(1), change.sum(1), atol=0.01, rtol=0
    )
    torch.testing.assert_close(
        pred.remaining_return.sum(1), change.sum(1), atol=0.01, rtol=0
    )


def test_split_groups_same_wall_and_merges_shards_without_adding_labels_to_metrics():
    with pytest.raises(ValueError, match="two distinct"):
        train([match(1)] * 4, 1, 17)
    games = [match(i) for i in range(5)]
    stats = merge([{"grp": games[1::2]}, {"grp": games[::2]}])
    assert stats["grp"] == games
    model, metrics = train(games * 2, 1, 17)
    assert metrics["test_seeds"] == 1 and metrics["train_seeds"] == 4
    assert metrics["test_boards"] == 4 and metrics["nll"] > 0
    assert model.read[-1].weight.grad.abs().sum() > 0


class EqualLossTable:
    """Two equal losses to different non-dealers. Keep the real settlement rules."""

    turn = 0
    scores_before_receipt = (220, 400, 200, 100)

    def __init__(self, terminal):
        self.board = Table((), 0, 169).board
        self.terminal = terminal

    def play(self, action):
        scores = list(self.scores_before_receipt)
        scores[action + 1] += 80
        self.board.player_scores[:] = scores
        self.phase = "end" if self.terminal else "round"
        self.result = {
            "delta": [-8000, 0, 0, 0],
            "next_round": 4,
            "next_honba": 0,
            "points": None,
        }
        if self.terminal:
            self.board.current_round = 7
            self.board.oya = 3
            self.board.process_owari()
            self.result["points"] = self.board.owari_points.tolist()

    def scores(self):
        return (self.board.player_scores * 100).tolist()


@pytest.mark.parametrize("terminal", [True, False])
def test_equal_deal_ins_distinguish_recipient_without_double_counting(terminal):
    root = cf.Root(0, 7, "defense", (0, 1), EqualLossTable(terminal), 1)
    labels, counts = {}, Counter()
    cf.evaluate([root], 2, None, None, labels, Counter())
    assert labels["branch", 7].gap == 0

    class Forecast:
        bonus = torch.tensor(BONUS).float()

        def __call__(self, x):
            assert not terminal
            assert (
                x.tolist()
                == [
                    [8, 4, 0, 22000, 48000, 20000, 10000],
                    [8, 4, 0, 22000, 40000, 28000, 10000],
                ]
                * 2
            )
            # Fixed probability mixture to test a fractional expected bonus.
            rank = (-x[:, 3:]).argsort().argsort()
            return SimpleNamespace(
                ranks=0.5 * torch.nn.functional.one_hot(rank, 4) + 0.125
            )

    cf.evaluate([root], 2, None, None, labels, counts, grp=Forecast())
    assert counts["branch_grp_terminal"] == (4 if terminal else 0)
    assert counts["branch_grp_predicted"] == (0 if terminal else 4)
    assert counts["branch_grp_ties_broken"] == 1
    # Losing to third drops us from second to third, a 20,000 placement gap.
    assert labels["branch", 7].gap == (-20000 if terminal else -10000)


def test_advances_telescope_and_final_payment_uses_only_actual_settlement():
    steps = []
    for delta, bonus in [(-8000, -6000), (3000, 1000)]:
        steps.append(PolicyStep(None, 0, 0.0, 0.0, 0.0))
        ppo.credit_round(steps, delta, None, bonus_delta=bonus)
    assert [s.reward for s in steps] == pytest.approx([-0.28, 0.08])
    steps.append(PolicyStep(None, 0, 0.0, 0.0, 0.0))
    ppo.credit_round(steps, 5000, -15, bonus_delta=999999)
    assert sum(s.reward for s in steps) == pytest.approx(-15 / 50)


def test_self_grp_uses_past_natural_matches_and_can_resume(tmp_path):
    from experiments import mahjong_grp as grp

    cfg = dict(grp.SELF_GRP, window=8, interval=8, held=2)
    online = grp.SelfGRP(tmp_path, cfg)
    online.observe({"start": "endgame", "grp": [match(-1)]})
    online.observe({"start": "normal", "grp": [match(i) for i in range(7)]})
    assert online.refresh(1) is None and online.source() == grp.PROGRESS
    online.observe({"start": "normal", "grp": [match(7)]})
    rng = torch.get_rng_state()
    report = online.refresh(2)
    assert torch.equal(rng, torch.get_rng_state())
    assert report["train_matches"] == 6 and report["held_boards"] == 4
    assert report["accepted"]
    assert online.refresh(3) is None
    torch.save(online.state, tmp_path / "resume.pt")
    restored = grp.SelfGRP(
        tmp_path, cfg, torch.load(tmp_path / "resume.pt", weights_only=True)
    )
    assert restored.source() == online.source()
    assert not any(p.requires_grad for p in grp.frozen(*restored.source()).parameters())
    # The very same data distribution + seed should tie the incumbent.
    restored.observe({"start": "normal", "grp": [match(i) for i in range(8, 16)]})
    assert not restored.refresh(4)["accepted"]
    assert restored.source() == online.source()
    assert [g["seed"] for g in restored.state["games"]] == list(range(8, 16))
    assert restored.state["seen"] == 16
    grp.frozen.cache_clear()
    (tmp_path / restored.state["active"]["file"]).write_bytes(b"changed")
    with pytest.raises(ValueError, match="changed"):
        grp.SelfGRP(tmp_path, cfg, restored.state)


def test_split_collection_keeps_both_accepted_grp_files(tmp_path):
    from experiments import mahjong_grp as grp

    cfg = dict(grp.SELF_GRP, window=8, interval=8, held=2)
    online = grp.SelfGRP(tmp_path, cfg)
    online.observe({"start": "normal", "grp": [match(i) for i in range(8)]})
    assert online.refresh(304)["accepted"]
    first = online.source()
    # Second half of the same schedule step, after an arena boundary.
    games = [
        dict(match(i), ranks=[2, 3, 4, 1], points=[6.0, -16.0, -28.0, 38.0])
        for i in range(8, 16)
    ]
    online.observe({"start": "normal", "grp": games})
    assert online.refresh(304)["accepted"]
    second = online.source()
    assert first[0] != second[0]
    grp.frozen.cache_clear()
    for source in (first, second):
        assert isinstance(grp.frozen(*source), grp.GlobalReward)


def test_progress_rank_potential_is_centered_and_tie_averaged():
    from experiments import mahjong_grp as grp

    result = grp.placement(
        grp.PROGRESS,
        [
            [8, 0, 0, 25000, 25000, 25000, 25000],
            [8, 4, 0, 26000, 26000, 25000, 23000],
            [8, 9, 0, 28000, 26000, 25000, 21000],
        ],
    )
    assert not result[0].any()
    assert result[1].tolist() == [10000, 10000, -7500, -12500]
    assert result[2].tolist() == list(grp.BONUS)
    assert not result.sum(1).any()


def test_s_starts_without_policy_or_external_grp_and_mixes_normal_games(
    tmp_path, monkeypatch
):
    from experiments import mahjong_curriculum as curriculum
    from experiments import mahjong_recipe as recipe
    from experiments.mahjong_lmn import ARCH

    monkeypatch.chdir(tmp_path)
    args = ppo.parse_args(recipe.command(ARCH, "train", experiment="S")[4:])[1]
    assert (
        args.self_grp
        and not args.grp_checkpoint
        and args.grp_branches
        and args.rank_only
    )
    with pytest.raises(ValueError, match="grp-checkpoint"):
        recipe.command(ARCH, "train", experiment="S", grp_checkpoint="grp-L.pt")
    stages = [
        curriculum.training_stage(
            i, args.updates, "v3", decision_drills=True, endgame=True
        )
        for i in range(1, 129)
    ]
    assert Counter(stages) == {
        "normal": 76,
        "defense": 4,
        "call_drill": 6,
        "wait_drill": 6,
        "pressure_drill": 6,
        "mixed": 4,
        "yaku": 10,
        "tenpai": 6,
        "one_away": 4,
        "endgame": 6,
    }
    assert [i for i, s in enumerate(stages[:48], 1) if s == "normal"] == list(
        range(4, 49, 4)
    )
    assert stages[48:80:2].count("normal") == 0
    assert set(stages[49:80:2]) == set(stages[80:]) == {"normal"}
    assert stages[:32].count("normal") * args.batch == 64


def test_recorded_s_recipe_matches_trainer():
    import json
    from pathlib import Path

    from experiments import mahjong_curriculum as curriculum
    from experiments import mahjong_recipe as recipe
    from experiments.mahjong_lmn import ARCH

    saved = json.loads(
        (Path(__file__).resolve().parents[2] / "docs/mahjong-s-recipe.json").read_text()
    )
    cmd = recipe.command(ARCH, "train", experiment="S", workers=2)
    args = ppo.parse_args(cmd[4:])[1]
    assert saved["ppo_arguments"] == cmd[4:]
    assert saved["config"] == ppo.training_config(args)
    assert saved["batches"] == [
        curriculum.training_stage(
            i,
            args.updates,
            args.curriculum_version,
            endgame=args.endgame_drills,
            decision_drills=args.decision_drills,
        )
        for i in range(1, args.updates + 1)
    ]


@pytest.mark.parametrize("terminal", [True, False])
def test_s_branch_gap_charges_full_or_progress_weighted_fourth(terminal):
    from experiments.mahjong_grp import PROGRESS
    from experiments.mahjong_recipe import S_UTILITY

    table = EqualLossTable(terminal)
    table.scores_before_receipt = (180, 330, 170, 240)
    root = cf.Root(0, 7, "defense", (0, 1), table, 1)
    labels = {}
    cf.evaluate(
        [root],
        2,
        None,
        None,
        labels,
        Counter(),
        grp=PROGRESS,
        rank_only=True,
        rank_utility=S_UTILITY,
    )
    assert labels["branch", 7].gap == (-25000 if terminal else -12500)
