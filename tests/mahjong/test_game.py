import functools
import operator
from collections import Counter
from copy import deepcopy
from random import Random

import numpy as np
import pytest

from vlm_rl.envs.mahjong import MahjongGame


@pytest.fixture(autouse=True)
def preserve_global_rng():
    state = np.random.get_state()
    yield
    np.random.set_state(state)


def equivalent(left, right):
    if isinstance(left, np.ndarray):
        return left.dtype == right.dtype and np.array_equal(left, right)
    if isinstance(left, dict):
        return left.keys() == right.keys() and all(
            equivalent(v, right[k]) for k, v in left.items()
        )
    if isinstance(left, (tuple, list)):
        return (
            type(left) is type(right)
            and len(left) == len(right)
            and all(equivalent(x, y) for x, y in zip(left, right, strict=True))
        )
    return left == right


def check_board(ref, board):
    assert board.rules.name == "tenhou"
    assert vars(ref).keys() == vars(board).keys() - {"rng", "rules"}
    for name, value in vars(ref).items():
        if name != "players":
            assert equivalent(value, getattr(board, name)), name
    for old, new in zip(ref.players, board.players, strict=True):
        for name, x in vars(old).items():
            assert equivalent(x, getattr(new, name)), name


def choose(seat, board, event, rng, calls):
    if event[0] == "reach" and event[2] == 1:
        return []
    if seat < 0 or event[0] == "agari":
        return [event]
    if event[0] == "defg":
        player = board.players[seat]
        hand = player.hand
        if player.is_reached:
            tile = hand[-1]
        else:
            available = [v for v in hand if v not in event[2]]
            tile = rng.choice(available)
        discard = ("defg", seat, tile, None)
        if player.is_reach_available and board.compute_hand_is_tenpai(
            [t for t in hand if t != tile]
        ):
            return [("reach", seat, 1), discard]
        return [discard]
    if event[0] == "n":
        if not calls or rng.random() < 0.2:
            return []
        return [("n", event[1], seat, rng.choice(event[3]))]
    assert event[:2] == ("ryuukyoku", "yao9")
    return [event[:2]]


@pytest.mark.parametrize(
    "game_type,seed,calls",
    [
        (161, 0, True),
        (163, 7, False),
        (167, 12, True),
        (169, 24, True),
        (171, 56, False),
        (175, 75, True),
        (9, 31, True),
        (233, 51, False),
    ],
)
def test_whole_match(legacy, game_type, seed, calls):
    rng = Random(seed)
    np.random.seed(seed)
    ref = legacy.MahjongGame(game_type, "self_play")
    game = MahjongGame(game_type, seed=seed)
    old, board = ref.get_init_board(), game.get_init_board()
    batch = [("init",)]
    trace = Counter()
    for _ in range(6000):
        trace.update(e[0] if e[0] != "n" else e[1] for e in batch)
        expected, _, offer = ref.get_next_state(old, deepcopy(batch))
        seat, _, actual = game.get_next_state(board, deepcopy(batch))
        assert expected == seat and equivalent(offer, actual)
        assert equivalent(ref.events, game.events)
        assert equivalent(ref.event_agaris, game.event_agaris)
        assert ref.tile_index == game.tile_index
        assert np.array_equal(ref.mahjong_tiles, game.mahjong_tiles)
        check_board(old, board)
        if seat == -2:
            break
        batch = choose(expected, old, offer, rng, calls)
    assert game.get_game_ended(board, 0)
    assert board.owari_points.sum() == pytest.approx(0)
    assert trace["defg"] > 0 and trace["init"] > 0
    if calls:
        assert trace["pon"] > 0 and trace["chi"] > 0
    print(game_type, seed, trace)


@pytest.mark.parametrize(
    "mode", ["blind_play", "log_self_play", "log_play", "log_debug_play"]
)
def test_initialization_from_record(legacy, mode):
    ref = legacy.MahjongGame(169, mode)
    game = MahjongGame(169, mode, seed=54)
    old, board = ref.get_init_board(), game.get_init_board()
    if mode == "blind_play":
        old.blind_board(0)
        board.blind_board(0)
    np.random.seed(54)
    hands = np.random.RandomState(45).permutation(136)[:52].reshape(4, 13).tolist()
    indicator = next(
        i for i in range(136) if i not in functools.reduce(operator.iadd, hands, [])
    )
    init = ("init", False, [indicator], hands, None, None, 0, 0, 0, 0, [250] * 4)
    a = ref.get_next_state(old, [deepcopy(init)])
    b = game.get_next_state(board, [deepcopy(init)])
    assert a[0] == b[0] and equivalent(a[2], b[2])
    check_board(old, board)


def test_virtual_sampling(legacy):
    ref = legacy.MahjongGame(169, "virtual_play")
    game = MahjongGame(169, "virtual_play", seed=99)
    old, board = ref.get_init_board(), game.get_init_board()
    np.random.seed(99)
    for g in [ref, game]:
        g.set_virtual_params(2, np.full(34, 4), [0.1, 0.2, 0.4, 0.8], np.ones((4, 34)))
    for _ in range(50):
        assert ref.get_virtual_tile(old) == game.get_virtual_tile(board)
        assert ref.compute_virtual_tenpai_players(
            old
        ) == game.compute_virtual_tenpai_players(board)
