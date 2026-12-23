import sys

import pytest
import torch

from experiments.dalmuti_attention import TableAttention
from experiments.dalmuti_compare import collect, scores
from experiments.dalmuti_goal_eval import Sampler, effect, evaluate, load_league
from experiments.dalmuti_goals import GoalLeagueEnv, Manager, deals, main, update
from experiments.dalmuti_league import League
from vlm_rl import ppo
from vlm_rl.envs.dalmuti import DalmutiGame

CONFIG = {
    "architecture": "split",
    "width": 16,
    "layers": 2,
    "play_features": True,
    "seat_features": True,
}


@pytest.fixture(scope="module", autouse=True)
def threads():
    count = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(count)


def test_goal_per_deal_and_returns_and_legal_actions():
    torch.manual_seed(120)
    model = Manager(CONFIG, 8).eval()
    high, low = deals(model, 45, 10)
    assert len(high) == len(low) == 10
    for i, (manager, worker) in enumerate(zip(high, low, strict=True)):
        assert manager.terminated and worker.terminated
        assert len(manager.steps) == 1
        plan = manager.steps[0]
        assert plan.obs == worker.steps[0].obs[0]
        assert len(plan.obs.order) == 4 + i % 5
        assert plan.reward == sum(s.reward for s in worker.steps)
        assert all(g == plan.action for (_, g) in (s.obs for s in worker.steps))
        assert all(0 <= s.action < len(s.obs[0].choices) for s in worker.steps)
        assert ppo.gae(manager, ppo.PPO(gamma=1)) == [plan.reward - plan.value]
    assert scores(high)["score"] >= 0
    for net, paths in ((model, high), (model.worker, low)):
        steps = [s for path in paths for s in path.steps]
        lp, v, _ = net.evaluate([s.obs for s in steps], [s.action for s in steps])
        torch.testing.assert_close(lp, torch.tensor([s.log_prob for s in steps]))
        torch.testing.assert_close(v, torch.tensor([s.value for s in steps]))


def test_both_levels_update_and_fixed_goals_are_excluded_from_manager_training():
    torch.manual_seed(7)
    model = Manager(CONFIG, 4).eval()
    opt = torch.optim.Adam(model.parameters(), lr=3e-4)
    high, low = deals(model, 8, 5)
    logp = [s.log_prob for p in high + low for s in p.steps]
    params = [
        model.actor.weight,
        model.critic.weight,
        model.worker.goal.weight,
        model.worker.actor[-1].weight,
    ]
    old = [p.detach().clone() for p in params]
    update(model, opt, high, low, 3)
    assert all(not torch.equal(a, b) for a, b in zip(old, params, strict=True))
    assert logp == [s.log_prob for p in high + low for s in p.steps]
    high, low = deals(model, 8, 5, force=1)
    assert not high and all(s.obs[1] == 1 for r in low for s in r.steps)
    with pytest.raises(ValueError, match="sampled strategy"):
        update(model, opt, high, low, 2)


def test_worker_hand_pool_reaches_both_heads_with_goal_conditioning():
    torch.manual_seed(405)
    model = Manager(dict(CONFIG, hand_pool="both"), 4).eval()
    managers, workers = deals(model, 53, 3)
    opt = torch.optim.Adam(model.parameters(), lr=3e-4)
    update(model, opt, managers, workers, 3, epochs=1)
    assert model.worker.goal.weight.grad.norm() > 0
    assert model.worker.actor_hand.weight.grad.norm() > 0
    assert model.worker.critic_hand.weight.grad.norm() > 0


def test_same_initial_backbone_and_identical_deals():
    torch.manual_seed(77)
    base = TableAttention(**CONFIG).eval()
    torch.manual_seed(77)
    model = Manager(CONFIG, 4).eval()
    for k, v in base.state_dict().items():
        torch.testing.assert_close(v, model.worker.state_dict()[k], rtol=0, atol=0)
    standard = collect(base, 1297, 5, skip_passes=True)
    high, _ = deals(model, 1297, 5)
    assert [r.steps[0].obs for r in high] == [r.steps[0].obs for r in standard]


@pytest.mark.parametrize(
    "goals,opponents,groups",
    [
        (0, "league", False),
        (4, "league", False),
        (4, "random", False),
        (0, "league", True),
    ],
)
def test_resume_matches_uninterrupted_run(
    tmp_path, monkeypatch, goals, opponents, groups
):
    def run(directory, steps, mode=opponents, interval=1):
        args = [
            "goals",
            "--width",
            "16",
            "--goals",
            str(goals),
            "--opponents",
            mode,
            "--snapshot-every",
            str(interval),
            "--pool-size",
            "2",
            "--episodes",
            "5",
            "--evaluate",
            "5",
            "--interval",
            "1",
            "--threads",
            "1",
            "--out",
            str(directory),
            "--updates",
            str(steps),
        ]
        if groups:
            args.extend(["--group-attention", "--hand-pool", "both"])
        monkeypatch.setattr(sys, "argv", args)
        main()
        return directory / f"update-{steps:08d}.pt"

    run(tmp_path / "resume", 1)
    a = torch.load(run(tmp_path / "resume", 2), weights_only=True)
    b = torch.load(run(tmp_path / "full", 2), weights_only=True)
    for key in ("model", "league", "rng", "optimizer"):
        torch.testing.assert_close(a[key], b[key], rtol=0, atol=0)
    if opponents == "league":
        assert list(a["league"]["models"]) == [1, 2]
        assert a["metrics"]["eval_pool"] == [1, 2]
        with pytest.raises(SystemExit):
            run(tmp_path / "resume", 3, interval=2)
    else:
        assert a["league"] is None
        with pytest.raises(SystemExit):
            run(tmp_path / "resume", 3, mode="league")


def test_frozen_managers_use_separate_goals_and_restore_them():
    torch.manual_seed(18)
    league = League()
    model = Manager(CONFIG, 8).eval()
    league.publish(0, model)
    env = GoalLeagueEnv(league, players=6)
    rng = torch.get_rng_state()
    env.reset(81)
    while len(env.opponent_goals) < 5:
        assert not env.step(0).terminated
    assert set(env.opponent_goals) == {(1, i) for i in range(1, 6)}
    before = env.opponent_goals.copy()
    snapshot = env.snapshot()
    expected = env.step(0)
    assert before == env.opponent_goals
    env.reset(999)
    env.restore(snapshot)
    assert before == env.opponent_goals
    assert env.step(0) == expected
    assert torch.equal(rng, torch.get_rng_state())
    assert not any(p.requires_grad for p in league.models[0].parameters())
    for generation in range(1, 10):
        league.publish(generation, model)
    env.reset(81)
    assert max(g for g in env.lineup if g is not None) == 9
    assert len(set(env.lineup)) == 6
    with pytest.raises(ValueError, match="expired"):
        env.restore(snapshot)


def test_eval_tracks_per_table_and_goal_sensitivity():
    torch.manual_seed(12)
    model = Manager(CONFIG, 4).eval()
    game = DalmutiGame(4, seed=31)
    o = game.observe(game.turn)
    sample = Sampler(model, "policy", range(3))
    sample([0, 1, 2], [o, o, o])
    first = sample.selected.copy()
    sample([2, 0], [o, o])
    assert sample.selected == first
    assert (
        evaluate(model, None, "policy", 10, batch=4)["outcomes"]
        == evaluate(model, None, "policy", 10, batch=10)["outcomes"]
    )
    with torch.no_grad():
        model.worker.goal.weight.zero_()
    metrics = effect(model, [o])
    assert metrics["mean_tv"] < 1e-6 and not metrics["argmax_changes"]


def test_heldout_league_renews_goals_and_pairs_whole_series(tmp_path):
    torch.manual_seed(27)
    model = Manager(CONFIG, 4).eval()
    league = League(3)
    for i in range(3):
        league.publish(i, Manager(CONFIG, 4).eval())
    path = tmp_path / "league.pt"
    torch.save(
        {
            "attention": CONFIG,
            "goals": 4,
            "model": model.state_dict(),
            "league": league.state(1),
        },
        path,
    )
    pool = load_league(path)
    assert list(pool.models) == [0, 1, 2]
    with torch.no_grad():
        for i in pool.models:
            torch.testing.assert_close(
                pool.models[i].state_dict(), league.models[i].state_dict()
            )
    a = evaluate(model, pool, "policy", 4, batch=1, hands=3)
    b = evaluate(model, pool, "policy", 4, batch=4, hands=3)
    assert a["outcomes"] == b["outcomes"]
    assert len(a["outcomes"]) == 4
    assert a["summary"]["selection_effect"]["deals"] == 12
    for index, metric in enumerate(("score", "first")):
        assert a["summary"][metric] == pytest.approx(
            sum(row[index] for row in a["outcomes"]) / 4
        )


def test_fresh_epsilon_film_resume_and_evaluation(tmp_path, monkeypatch):
    args = [
        "ppo",
        "--dual-context",
        "sample",
        "--decoder-layers",
        "1",
        "--width",
        "16",
        "--goals",
        "0",
        "--strategy-film",
        "--episodes",
        "2",
        "--evaluate",
        "1",
        "--interval",
        "1",
        "--threads",
        "1",
        "--opponents",
        "random",
        "--out",
        str(tmp_path),
    ]
    monkeypatch.setattr(
        sys, "argv", args + ["--updates", "1", "--exploration-epsilon", "0.05"]
    )
    main()
    initial = torch.load(tmp_path / "update-00000000.pt", weights_only=True)
    after = torch.load(tmp_path / "update-00000001.pt", weights_only=True)
    assert initial["exploration_epsilon"] == 0.05 and "film_from" not in initial
    assert initial["attention"]["strategy_film"]
    assert not initial["model"]["decoder.film.affine.weight"].any()
    assert after["model"]["decoder.film.affine.weight"].norm() > 0
    monkeypatch.setattr(sys, "argv", args + ["--updates", "2"])
    with pytest.raises(SystemExit):
        main()
    monkeypatch.setattr(
        sys, "argv", args + ["--updates", "2", "--exploration-epsilon", "0.05"]
    )
    main()
    resumed = torch.load(tmp_path / "update-00000002.pt", weights_only=True)
    assert resumed["decisions"] > after["decisions"]
