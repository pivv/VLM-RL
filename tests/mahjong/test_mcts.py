"""Offline search, paired wall matching and replay. No web server required."""

import json
import signal
from time import perf_counter

import numpy as np
import pytest

from experiments.mahjong_mcts import SearchDeadline, TimedSearch, puct
from experiments.mahjong_pair_report import pair_results, report
from experiments.mahjong_pairs import play_match, read_moves, wall_id
from play.mahjong.model import CHECKPOINTS, load_models, model_dir
from play.mahjong.table import Table


def test_search_backs_up_completed_rollouts_only():
    seen = []
    previous = signal.getsignal(signal.SIGALRM)

    def evaluate(a):
        seen.append(a)
        if len(seen) == 3:
            raise SearchDeadline
        return [-0.9, 0.4][a]

    n, q = puct([0.6, 0.3, 0.1], evaluate, perf_counter() + 5, width=2)
    assert seen == [0, 1, 1]
    assert n.tolist() == [1, 1, 0]
    assert q.tolist() == [-0.9, 0.4, 0.0]
    assert signal.getsignal(signal.SIGALRM) == previous
    assert signal.getitimer(signal.ITIMER_REAL) == (0, 0)


def test_alarm_at_timer_cancellation_preserves_completed_visits(monkeypatch):
    previous = signal.getsignal(signal.SIGALRM)

    def setitimer(which, seconds):
        assert which == signal.ITIMER_REAL
        if seconds == 0:
            raise SearchDeadline

    monkeypatch.setattr(signal, "setitimer", setitimer)
    visits, q = puct([0.7, 0.3], lambda _: 0.2, perf_counter() + 5, simulations=1)
    assert visits.tolist() == [1, 0]
    assert q.tolist() == [0.2, 0]
    assert signal.getsignal(signal.SIGALRM) == previous


def test_search_visits_and_fixed_deadline():
    for prior, deadline in (([1, 0], perf_counter() + 5), ([0.6, 0.4], 0)):
        n, _ = puct(prior, lambda _: pytest.fail("unexpected rollout"), deadline)
        assert not n.any()
    n, q = puct([0.6, 0.4, 0], lambda a: a - 0.5, perf_counter() + 5, simulations=10)
    assert sum(n) == 10 and n[1] > n[0] > n[2] == 0
    assert q.tolist() == [-0.5, 0.5, 0]
    with pytest.raises(ValueError):
        puct([0, 0], lambda a: 0, perf_counter() + 5)


def test_interrupted_pair_replay(tmp_path):
    config = {
        "start": 33,
        "pairs": 2,
        "game_type": 169,
        "rules": "tenhou",
        "seconds": 5,
    }
    (tmp_path / "config.json").write_text(json.dumps(config))
    for parity in (0, 1):
        path = tmp_path / f"33-{parity}.jsonl"
        moves = []
        result = play_match(
            Table((), 33, 169), 33, parity, [], lambda *_: (0, []), moves.append
        )
        lines = [json.dumps(move, default=int) + "\n" for move in moves]
        path.write_text("".join(lines[:10]) + lines[10][:32])
        saved = read_moves(path)
        assert path.read_text() == "".join(lines[:10])
        assert len(saved) == 10
        rest = []
        resumed = play_match(
            Table((), 33, 169), 33, parity, saved, lambda *_: (0, []), rest.append
        )
        assert len(rest) == len(moves) - 10
        assert result == resumed
        path.write_text("".join(lines))
        path.with_suffix(".json").write_text(json.dumps(result, default=int))
        summary = report(tmp_path, verify=True)
        assert summary["pairs"] == parity
        assert summary["verified_games"] == 2 * parity
    assert summary["sweeps"] == {"mcts": 0, "split": 1, "greedy": 0}
    assert summary["matched_walls"] == len(result["rounds"])
    assert summary["mcts"]["avg_rank"] == 2.5
    assert summary["mcts"]["first_per_table"] == 0.5
    saved[0]["wall"] = "wrong"
    with pytest.raises(ValueError, match="resume mismatch"):
        play_match(Table((), 33, 169), 33, 1, saved, None, None)


def test_paired_statistics_use_seed_as_unit():
    def pair(seed, sweep):
        hand = {
            "wall": "abc",
            "round": 0,
            "honba": 0,
            "actions": [],
            "wins": [{"seat": 0, "from": 1}, {"seat": 2, "from": 1}],
        }
        a = {
            "seed": seed,
            "mcts": [0, 2],
            "scores": [40000, 30000, 20000, 10000],
            "points": [60, 10, -20, -50],
            "ranks": [1, 2, 3, 4],
            "rounds": [hand],
        }
        b = a | {"mcts": [1, 3], "rounds": [hand | {"honba": 1}]}
        if sweep:
            b.update(ranks=[2, 1, 3, 4], scores=[30000, 40000, 20000, 10000])
        return a, b

    pairs = [pair(0, True), pair(1, True), pair(2, False)]
    results = pair_results(pairs)
    assert results["sweeps"] == {"mcts": 2, "split": 1, "greedy": 0}
    assert results["sign_test_p"] == 0.5
    assert results["mcts"]["first_per_table"] == 5 / 6
    assert results["mcts"]["first_per_seat"] == 5 / 12
    assert results["mcts"]["deal_in"] == 3
    assert results["matched_walls"] == 3 and results["matched_round_and_honba"] == 0
    assert results["pair_bootstrap_95"]["mcts_first_per_table"] == [0.5, 1]
    pairs[0][0]["rounds"][0]["wall"] = "def"
    with pytest.raises(ValueError, match="wall mismatch"):
        pair_results(pairs)


@pytest.mark.skipif(
    not all((model_dir() / name).exists() for name in CHECKPOINTS),
    reason="local Mahjong weights required",
)
def test_search_uses_hidden_state_independent_simulations():
    import torch

    threads = torch.get_num_threads()
    rng = np.random.get_state()
    try:
        torch.set_num_threads(1)
        bot = TimedSearch(load_models(check_rank=True), seconds=30, simulations=2)
        t = Table((), 1000040000, 169)
        before = (wall_id(t), t.scores(), [p.hand[:] for p in t.board.players])
        local_rng = t._state.game.rng.get_state()
        np.random.seed(7)
        index, searches = bot.decide(t)
        assert t.valid_action(index) and sum(searches[0]["visits"]) == 2
        assert before == (wall_id(t), t.scores(), [p.hand for p in t.board.players])
        np.testing.assert_equal(local_rng, t._state.game.rng.get_state())
        # Permute concealed hands and the undrawn part of the real wall.
        p, q = t.board.players[1:3]
        p.hand, q.hand = q.hand, p.hand
        wall = t._state.game.mahjong_tiles
        wall[60:95] = wall[60:95][::-1]
        np.random.seed(7)
        assert bot.decide(t) == (index, searches)
    finally:
        np.random.set_state(rng)
        torch.set_num_threads(threads)
