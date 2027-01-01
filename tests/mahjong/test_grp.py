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


def test_wu_grp_score_gaps_dealer_schedule_and_smooth_ties():
    from experiments import mahjong_grp as grp

    legacy = GlobalReward()
    model = GlobalReward("gaps")
    grp._warm_start(model, legacy)
    torch.testing.assert_close(
        model.project.weight[:, :7], legacy.project.weight[:, :7]
    )
    torch.testing.assert_close(
        model.project.weight[:, -4:], legacy.project.weight[:, -4:]
    )
    assert not model.project.weight[:, 7:12].count_nonzero()
    torch.testing.assert_close(model.read[1].weight, legacy.read[1].weight)
    x = torch.tensor(
        [
            [8, 1, 0, 24000, 26000, 23000, 27000],
            [8, 6, 0, 25000, 25000, 25000, 25000],
            [8, 8, 0, 25000, 25000, 25000, 25000],
            [8, 6, 0, 25001, 24999, 25000, 25000],
            [8, 6, 0, 24999, 25001, 25000, 25000],
        ]
    )
    inputs = []
    model.project.register_forward_pre_hook(lambda _, args: inputs.append(args[0]))
    pred = model(x)
    (features,) = inputs
    torch.testing.assert_close(features[0, 0, 7:10], torch.tensor([-0.2, 0.1, -0.3]))
    torch.testing.assert_close(features[0, 3, 7:10], torch.tensor([0.3, 0.1, 0.4]))
    assert (features[:3, :, 10] * 2).tolist() == [
        [1, 2, 2, 2],
        [0, 0, 1, 1],
        [1, 0, 0, 0],
    ]
    assert (features[1, :, 11] * 3).tolist() == [2, 3, 0, 1]
    torch.testing.assert_close(features[1], (features[3] + features[4]) / 2)
    torch.testing.assert_close(pred.ranks.sum(1), torch.ones(len(x), 4))


def test_wu_grp_global_context_and_seat_only_readout():
    model = GlobalReward("global")
    x = torch.tensor(
        [
            [8, 6, 1, 24000, 26000, 23000, 25000],
            [8, 8, 2, 24000, 26000, 23000, 25000],
        ]
    )
    inputs = {}

    def capture(key):
        def hook(_, args):
            inputs[key] = args[0].detach()

        return hook

    for name in ("context", "project", "seats", "read"):
        getattr(model, name).register_forward_pre_hook(capture(name))
    pred = model(x)
    assert len(model.seats) == 2
    assert model.seats[0].self_attn.num_heads == 4
    assert model.seats[0].linear1.out_features == 128
    assert inputs["seats"].shape == (2, 5, 64)
    assert inputs["read"].shape == (2, 4, 64)
    torch.testing.assert_close(
        inputs["context"],
        torch.tensor(
            [
                [1.0, 0.75, 0.25, 0.2, 0.5],
                [1.0, 1.0, 0.0, 0.4, 0.5],
            ]
        ),
    )
    seats = inputs["project"]
    assert seats.shape == (2, 4, 11)
    torch.testing.assert_close(
        seats[0, 0],
        torch.tensor([-0.1, 0.0, -0.2, 0.1, -0.1, 0.0, 2 / 3, 0.0, 0.0, 1.0, 0.0]),
    )
    assert (seats[:, :, 5] * 2).tolist() == [[0, 0, 1, 1], [1, 0, 0, 0]]
    assert pred.order_logits.shape == (2, 24)
    out = model.read(inputs["read"])
    expected = torch.einsum("bsr,ksr->bk", out[..., :4], model.orders)
    torch.testing.assert_close(pred.order_logits, expected)
    for axis in (1, 2):
        torch.testing.assert_close(pred.ranks.sum(axis), torch.ones(2, 4))
    torch.testing.assert_close(
        pred.score_change.sum(1), torch.full((2,), 2000.0), atol=0.01, rtol=0
    )
    pred.ranks[0, 0, 0].backward()
    for module in (model.context, model.project, *model.seats):
        assert all(
            p.grad is not None and p.grad.abs().sum() > 0 for p in module.parameters()
        )
    # Same East 4 scoreboard, different scheduled end and remaining dealers.
    model(torch.tensor([[n, 3, 0, 25000, 25000, 25000, 25000] for n in (4, 8)]))
    assert inputs["context"][:, 0].tolist() == [0.5, 1.0]
    assert (inputs["project"][:, :, 5] * 2).tolist() == [[0, 0, 0, 1], [1, 1, 1, 2]]


def test_wu_grp_prequential_full_batch_persistence_and_promotion(tmp_path, monkeypatch):
    from experiments import mahjong_grp as grp
    from experiments import mahjong_recovery as recovery
    from experiments.mahjong_wu_scale import WU_UTILITY

    online = grp.SelfGRP(tmp_path, grp.WU_SELF_GRP, utility=WU_UTILITY)

    def add(judge, first, n):
        judge.observe(
            {"start": "normal", "grp": [match(i) for i in range(first, first + n)]}
        )

    def assert_same_learner(a, b):
        left, right = dict(a.state["learner"]), dict(b.state["learner"])
        assert left.pop("inputs") == right.pop("inputs") == "global"
        torch.testing.assert_close(left, right, rtol=0, atol=0)

    rng = torch.get_rng_state()
    add(online, 0, 8192)
    first = online.refresh(1)
    assert first["candidate_rmse"] is None and not first["accepted"]
    assert first["train_matches"] == first["held_matches"] == 8192
    assert first["held_boards"] == 16384
    assert int(online.state["learner"]["optimizer"]["state"][0]["step"]) == 64
    add(online, 8192, 64)
    recovery.commit(
        tmp_path,
        {"iteration": 1, "config": {"device": "cpu"}, "self_grp": online.state},
        False,
    )
    restored = grp.SelfGRP(
        tmp_path,
        grp.WU_SELF_GRP,
        recovery.recover(tmp_path)["self_grp"],
        utility=WU_UTILITY,
    )
    before = {k: v.clone() for k, v in online.model.state_dict().items()}
    # Repeated identical outcomes encourage a nonmonotone seat shortcut.
    # Check the veto separately, then drive a known-good promotion and resume.
    rejected = grp.SelfGRP(
        tmp_path,
        grp.WU_SELF_GRP,
        recovery.recover(tmp_path)["self_grp"],
        utility=WU_UTILITY,
    )
    bad = rejected.refresh(2)
    assert bad["candidate_rmse"] < bad["previous_rmse"]
    assert bad["decision"] == "monotonicity" and not bad["accepted"]
    assert rejected.source() == grp.PROGRESS
    original = grp.placement

    def calibrated(model, x, utility):
        if model == grp.PROGRESS:
            return original(model, x, utility)
        return torch.tensor([15000.0, 0.0, 30000.0, -45000.0]) + x[:, 3:] - 25000

    with monkeypatch.context() as patch:
        patch.setattr(grp, "placement", calibrated)
        second = online.refresh(2)
        assert restored.refresh(2) == second
    assert second["candidate_trained"] == 8192
    assert second["held_matches"] == second["train_matches"] == 64
    assert second["accepted"]
    frozen = grp.frozen(*online.source())
    assert frozen.inputs == "global"
    torch.testing.assert_close(frozen.state_dict(), before, rtol=0, atol=0)
    assert not torch.equal(frozen.project[0].weight, online.model.project[0].weight)
    assert second["candidate_probe"]["rate"] == 0
    assert int(online.state["active_optimizer"]["state"][0]["step"]) == 64
    assert_same_learner(online, restored)
    assert torch.equal(torch.get_rng_state(), rng)
    assert restored.refresh(2) is None
    assert int(restored.state["learner"]["optimizer"]["state"][0]["step"]) == 65
    # Force a tie with the active model. The unpromoted learner must still advance.
    restored.model.load_state_dict(frozen.state_dict())
    source = restored.source()
    add(restored, 8256, 64)
    third = restored.refresh(3)
    assert not third["accepted"] and third["candidate_rmse"] == third["previous_rmse"]
    assert restored.source() == source
    assert third["rejected"] == 1
    assert restored.state["learner"]["matches"] == 8320
    assert int(restored.state["learner"]["optimizer"]["state"][0]["step"]) == 66
    assert not torch.equal(restored.model.project[0].weight, frozen.project[0].weight)
    recovery.commit(
        tmp_path,
        {"iteration": 3, "config": {"device": "cpu"}, "self_grp": restored.state},
        False,
    )
    next_run = grp.SelfGRP(
        tmp_path,
        grp.WU_SELF_GRP,
        recovery.recover(tmp_path)["self_grp"],
        utility=WU_UTILITY,
    )
    for judge in (restored, next_run):
        add(judge, 8320, 64)
        judge.refresh(4)
    assert_same_learner(next_run, restored)


@pytest.mark.parametrize("inputs", ["gaps", "global"])
def test_wu_grp_old_active_kept_while_converting_pending_data(tmp_path, inputs):
    from experiments import mahjong_grp as grp

    old = grp.SelfGRP(tmp_path, dict(grp.SELF_GRP, interval=8, window=8, held=2))
    old.observe({"start": "normal", "grp": [match(i) for i in range(8)]})
    assert old.refresh(1)["accepted"]
    source = old.source()
    assert grp.frozen(*source).inputs == "rank"
    old.observe({"start": "normal", "grp": [match(i) for i in range(8, 72)]})
    cfg = grp.WU_SELF_GRP if inputs == "global" else grp.WU_GAPS_GRP
    judge = grp.SelfGRP(tmp_path, cfg, old.state)
    report = judge.refresh(2)
    assert report["initial"] == ("new" if inputs == "global" else "rank")
    assert report["previous_inputs"] == "rank" and report["unavailable_matches"] == 56
    assert report["train_matches"] == 8 and report["candidate_rmse"] is None
    assert judge.source() == source and judge.model.inputs == inputs
    assert judge.state["learner"]["matches"] == 8
    assert not torch.equal(
        grp.frozen(*source).read[1].weight, judge.model.read[1].weight
    )


def test_wu_global_upgrade_keeps_incumbent_and_trains_until_promotion(
    tmp_path, monkeypatch
):
    from copy import deepcopy

    from experiments import mahjong_grp as grp
    from experiments import mahjong_recovery as recovery

    def add(judge, step):
        games = [match(step * 64 + i) for i in range(64)]
        judge.observe({"start": "normal", "grp": games})

    def resume(judge, step):
        recovery.commit(
            tmp_path,
            {"iteration": step, "config": {"device": "cpu"}, "self_grp": judge.state},
            False,
        )
        return grp.SelfGRP(
            tmp_path, grp.WU_SELF_GRP, recovery.recover(tmp_path)["self_grp"]
        )

    old = grp.SelfGRP(tmp_path, grp.WU_GAPS_GRP)
    add(old, 1)
    old.refresh(1)
    old._publish(old.model, {"iteration": 1})
    old.state["active_optimizer"] = deepcopy(old.opt.state_dict())
    old.state["learner"].pop("inputs")  # Untagged 32-wide recovery file.
    old.state["learner"]["worse_streak"] = 2
    add(old, 2)
    source = old.source()
    new = resume(old, 2)
    first = new.refresh(3)
    assert first["candidate_rmse"] is None and first["initial"] == "new"
    assert first["previous_inputs"] == "gaps" and first["candidate_inputs"] == "global"
    assert first["candidate_trained"] == 0 and first["train_matches"] == 64
    assert new.source() == source
    for step in range(4, 8):
        add(new, step)
        if step == 5:
            new = resume(new, step)
        with monkeypatch.context() as patch:
            patch.setattr(grp, "_decision", lambda *_: "worse")
            r = new.refresh(step)
        assert new.source() == source and not r["rollback"]
        assert r["candidate_trained"] == 64 * (step - 3)
        assert int(new.opt.state_dict()["state"][0]["step"]) == step - 2
    add(new, 8)
    with monkeypatch.context() as patch:
        patch.setattr(grp, "_decision", lambda *_: "accept")
        assert new.refresh(8)["accepted"]
    assert new.source() != source
    assert grp.frozen(*new.source()).inputs == "global"
    assert grp.frozen(*source).inputs == "gaps"
    assert int(new.state["active_optimizer"]["state"][0]["step"]) == 5


@pytest.mark.parametrize("points", [1000, 4000, 12000])
def test_wu_grp_score_transfers_match_arena(points):
    from experiments import mahjong_grp as grp
    from experiments import mahjong_wu_grp_audit as audit
    from experiments.mahjong_wu_scale import WU_UTILITY

    x = torch.tensor(
        [
            [8, 4, 0, 20600, 24400, 31400, 21600],
            [8, 2, 1, 25000, 25000, 25000, 25000],
            [8, 8, 1, 29800, 29700, 29000, 11500],
            [8, 7, 0, 500, 24000, 24500, 51000],
        ]
    )
    model = GlobalReward("gaps").eval()
    with torch.no_grad():
        pred = model(x).ranks.numpy()
        summary = audit._monotonicity(
            model,
            x.numpy(),
            torch.ones(len(x), 4, dtype=torch.bool).numpy(),
            pred,
            points,
        )["groups"]
    row, seat, payer, boards, climbs = grp._transfers(x, points)
    assert (seat != payer).all() and (boards[:, 3:] >= 0).all()
    assert (boards[:, 3:].sum(1) == x[row, 3:].sum(1)).all()
    assert (boards[boards[:, 1] >= 8, 3:] < 30000).all()
    assert int(climbs.sum()) == summary["본인 순위 상승"]["n"]
    test = grp._probe(model, x, grp.placement(model, x, WU_UTILITY), WU_UTILITY)
    stats = test["by_points"][str(points)]
    for key in ("n", "drops", "rises"):
        assert stats[key] == summary["전체"][key]
    assert stats["climb_drops"] == summary["본인 순위 상승"]["drops"]


def test_continual_grp_weights_each_match_equally_and_only_compares_incumbent(
    tmp_path, monkeypatch
):
    from experiments import mahjong_grp as grp
    from experiments.mahjong_wu_scale import WU_UTILITY

    online = grp.SelfGRP(tmp_path, grp.WU_SELF_GRP, utility=WU_UTILITY)
    online.observe({"start": "normal", "grp": [match(i) for i in range(64)]})
    online.refresh(1)
    online._publish(online.model, {"iteration": 1})
    original = grp.frozen(*online.source(), device=torch.device("cpu"))
    truth = torch.tensor([15000.0, 0.0, 30000.0, -45000.0])

    def predict(model, x, utility):
        # The shorter matches contribute as much as the longer ones.
        if model == grp.PROGRESS:
            return truth.expand(len(x), 4)
        if model is original:
            return (truth + 800).expand(len(x), 4)
        return truth + 1000 * (x[:, 1, None] == 3)

    monkeypatch.setattr(grp, "placement", predict)
    games = [match(i) for i in range(64, 128)]
    for g in games[:32]:
        g["boundaries"] = g["boundaries"][:1]
    for g in games[32:]:
        g["boundaries"] = g["boundaries"][1:] * 3
    online.observe({"start": "normal", "grp": games})
    r = online.refresh(2)
    assert r["progress_rmse"] == 0 and r["previous_rmse"] == 800
    assert r["candidate_rmse"] == pytest.approx(1000 / 2**0.5)
    assert r["paired_mse_delta"] == pytest.approx(-0.14)
    assert r["paired_mse_se"] == pytest.approx(0.5 / 63**0.5)
    assert r["accepted"]


def test_wu_grp_selection_has_one_pooled_guard_and_paired_threshold():
    from experiments.mahjong_grp import _decision

    assert _decision(None, None, None, 0.005) == "first"
    assert _decision(-1, None, 0.0, 0.005) == "hold"
    assert _decision(0, 0, 0, 0.005) == "hold"
    assert _decision(-2, 1, 0, 0.005) == "hold"
    assert _decision(2, 1, 0.5, 0.005) == "hold"
    assert _decision(2.01, 1, 0, 0.005) == "worse"
    assert _decision(-2.01, 1, 0.005, 0.005) == "accept"
    assert _decision(-2.01, 1, 0.0051, 0.005) == "monotonicity"
    assert _decision(-2.01, 1, 0.02, 0.06) == "accept"


@pytest.mark.parametrize("legacy", [False, True])
def test_wu_grp_worse_streak_rolls_back_before_learning_latest_batch(
    tmp_path, monkeypatch, legacy
):
    from copy import deepcopy

    from experiments import mahjong_grp as grp
    from experiments import mahjong_recovery as recovery
    from experiments.mahjong_wu_scale import WU_UTILITY

    online = grp.SelfGRP(tmp_path, grp.WU_SELF_GRP, utility=WU_UTILITY)

    def run(step):
        online.observe(
            {"start": "normal", "grp": [match(step * 64 + i) for i in range(64)]}
        )
        return online.refresh(step)

    run(1)
    truth = torch.tensor([15000.0, 0.0, 30000.0, -45000.0])
    error = 0

    def predict(model, x, utility):
        offset = (
            1000 if model == grp.PROGRESS else error if model is online.model else 0
        )
        return (truth + offset).expand(len(x), 4)

    monkeypatch.setattr(grp, "placement", predict)
    snapshot = deepcopy(online.opt.state_dict())
    assert run(2)["accepted"]
    src = online.source()
    active = grp.frozen(*src)
    if legacy:
        del online.state["active_optimizer"]
    error = 200
    assert run(3)["worse_streak"] == 1
    error = 0
    assert run(4)["worse_streak"] == 0
    error = 200
    assert run(5)["worse_streak"] == 1
    assert run(6)["worse_streak"] == 2
    recovery.commit(
        tmp_path,
        {"iteration": 6, "config": {"device": "cpu"}, "self_grp": online.state},
        False,
    )
    online = grp.SelfGRP(
        tmp_path,
        grp.WU_SELF_GRP,
        recovery.recover(tmp_path)["self_grp"],
        utility=WU_UTILITY,
    )

    update = grp._update

    def check_restore(model, opt, *args):
        torch.testing.assert_close(
            model.state_dict(), active.state_dict(), rtol=0, atol=0
        )
        if legacy:
            assert not opt.state
        else:
            torch.testing.assert_close(opt.state_dict(), snapshot, rtol=0, atol=0)
        return update(model, opt, *args)

    with monkeypatch.context() as check:
        check.setattr(grp, "_update", check_restore)
        report = run(7)
    assert not report["accepted"] and online.source() == src
    assert report["worse_streak"] == 3 and report["rollbacks"] == 1
    assert report["rollback"] == ("weights" if legacy else "adamw")
    assert report["lr"] == 0.0002
    assert int(online.opt.state_dict()["state"][0]["step"]) == (1 if legacy else 2)
    assert run(8)["worse_streak"] == 1
    assert run(9)["worse_streak"] == 2
    second = run(10)
    assert second["rollbacks"] == 2 and second["lr"] == 0.0002
    assert online.source() == src
    if not legacy:
        torch.testing.assert_close(
            online.state["active_optimizer"], snapshot, rtol=0, atol=0
        )
