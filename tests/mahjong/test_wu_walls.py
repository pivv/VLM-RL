"""Reproducibility of private decks, speculative events and conditional forecasts."""

from copy import deepcopy
from random import Random

import numpy as np
import pytest
import torch

from experiments.mahjong_wu_compat import _compare, paired_turns
from experiments.mahjong_yaku_drills import CATALOGUE, exercise
from play.mahjong.table import Table
from vlm_rl.envs.mahjong import latency, wt_batch, wu_turn, wu_wall

from .test_t_inputs import policy


@pytest.fixture(
    params=[
        "cpu",
        pytest.param(
            "cuda",
            marks=pytest.mark.skipif(
                not torch.cuda.is_available(), reason="CUDA unavailable"
            ),
        ),
    ]
)
def device(request):
    return request.param


def test_wall_resume_and_random_state_rollover(device):
    original = [Table((), k, 169) for k in (0, 7, 1222)]
    resumed = deepcopy(original)
    with wt_batch.feature_backend(device, True):
        for n in range(9):
            if n == 5:
                resumed = deepcopy(resumed)
            for a, b in zip(original, resumed, strict=True):
                # More than one full MT19937 block, including intervening
                # draws by a curriculum that consumes the board RNG.
                for t in (a, b):
                    t._state.game.rng.random_sample(n + 1)
                    t._state.game._reset()
                    t.board = t._state.board = t._state.game.get_init_board()
                a.deal()
            wu_wall.deal(resumed)
            for a, b in zip(original, resumed, strict=True):
                _compare(a, b, n)
                assert (
                    b._state.game.rng.random_sample()
                    == a._state.game.rng.random_sample()
                )


def test_prism_rng_and_protected_draws(device):
    tiles = np.arange(136)
    specs = [
        (tiles, start, stop, k)
        for start, stop in ((0, 136), (53, 130), (99, 100), (136, 136))
        for k in (0, 1, (1 << 32) - 1, 1 << 32, (1 << 53) - 1, 1 << 63, 2**64 - 1)
    ]
    with wt_batch.feature_backend(device, True):
        walls = wu_wall.pairs(specs)
    assert np.array_equal(tiles, np.arange(136))
    for wall, (src, start, stop, k) in zip(walls, specs, strict=True):
        ref = src.copy()
        Random(k).shuffle(ref[start:stop])
        assert np.array_equal(wall, ref)
    with latency.collect() as timer:
        timer.start("compat")
        paired_turns(device)
        assert timer.native["fork_rows"] == 2


def test_native_events_without_check_and_independent_cursors(device):
    a = [Table((), seed, 169) for seed in range(977, 981)]
    b = deepcopy(a)
    pool = wu_wall.WallPool()
    rng = Random(294)
    with wt_batch.feature_backend(device):
        pool.reset(b)
        for step in range(128):
            fresh = []
            todo = []
            for x, y in zip(a, b, strict=True):
                if x.phase == "end":
                    continue
                if x.phase == "round":
                    x.deal()
                    fresh.append(y)
                i = next(
                    (
                        k
                        for k, c in enumerate(x.choices)
                        if c.kind in ("ron", "tsumo", "riichi", "ankan", "chakan")
                    ),
                    rng.randrange(len(x.choices)),
                )
                x.play(i)
                todo.append((y, i))
            wu_wall.deal(fresh)
            pool.refresh(fresh)
            wu_turn.play_batch(todo, walls=pool)
            for x, y in zip(a, b, strict=True):
                _compare(x, y, step)


def test_native_scoring_catalogue_without_scalar_fallback(device, monkeypatch):
    m = policy("WU").eval().to(device)

    def no_scalar(*args, **kwargs):
        pytest.fail("WU score path fell back to the scalar encoder")

    with torch.inference_mode(), latency.collect() as timer:
        timer.start("compat")
        for start in range(0, len(CATALOGUE), 12):
            obs = [
                exercise(8600 + k, 169, k)[0].observation
                for k in CATALOGUE[start : start + 12]
            ]
            with wt_batch.feature_backend(device, True):
                wt_batch.encode_batch(m, obs)
        assert timer.native["priced"] >= len(CATALOGUE)
        monkeypatch.setattr(m, "encode", no_scalar)
        with wt_batch.feature_backend(device):
            wt_batch.encode_batch(m, obs)


def test_four_winds_and_declaration_order(device):
    from .test_riichi_kan import READY, deal

    for declare in (False, True):
        a = deal(READY, [30] * 4)
        b = deepcopy(a)
        with wt_batch.feature_backend(device):
            for seat in range(4):
                while a.choices[0].kind == "pass":
                    a.play(0)
                    wu_turn.play_batch([(b, 0)])
                assert a.turn == seat
                kind = "riichi" if declare and seat == 0 else "discard"
                i = next(
                    i
                    for i, c in enumerate(a.choices)
                    if c.kind == kind and c.tiles == (a.board.players[seat].hand[-1],)
                )
                a.play(i)
                wu_turn.play_batch([(b, i)])
                _compare(a, b, seat)
        assert a.result["draw"] == "kaze4"


def test_all_ron_offers_precede_declined_wait_flags(device):
    from .test_riichi_kan import deal

    hands = [
        f
        for start in (0, 6, 12)
        for f in [*(v for v in range(start, start + 6) for _ in range(2)), 31]
    ]
    a = deal([0, 2, 3, 5, 6, 7, 9, 11, 13, 15, 17, 21, 23], [31], hands)
    b = deepcopy(a)
    with wt_batch.feature_backend(device):
        i = next(
            i
            for i, c in enumerate(a.choices)
            if c.kind == "discard" and c.tiles == (a.board.players[0].hand[-1],)
        )
        for seat in range(4):
            assert a.turn == seat
            if seat:
                assert a.choices[1].kind == "ron"
                i = int(seat != 2)
            a.play(i)
            wu_turn.play_batch([(b, i)])
            _compare(a, b, seat)
    assert len(b.result["wins"]) == 2
