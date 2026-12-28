"""Batched WU deals and paired draws. Private wall data never enters policy inputs."""

import ctypes

import numpy as np

from . import latency, wt_kernels
from .wt_batch import backend_settings


def _shuffle(rows, device, *, private=False, pool=None, resident_only=False):
    n = len(rows)
    if device == "cpu":
        func = wt_kernels._module().wu_walls
        func.argtypes = [ctypes.c_void_p, ctypes.c_int]
        func.restype = None
        func(rows.ctypes.data, n)
        if pool is not None:
            pool.data = rows[:, :136].astype(np.int32)
        return rows
    if device != "cuda":
        raise ValueError(device)
    import torch

    _, launch = wt_kernels._launcher()
    walls = torch.from_numpy(rows.view(np.int32)).to(device, non_blocking=True)
    launch("wu_walls", (n + 31) // 32, walls, n)
    if private:
        walls = walls[:, :136].contiguous()
    if pool is not None:
        pool.data = walls
    return walls if resident_only else walls.cpu().numpy().view(np.uint32)


@latency.timed("wall")
def deal(tables):
    """Advance the shared game/board RNG, including curriculum transforms."""
    if not tables:
        return
    device, check = backend_settings()
    if not device:
        for t in tables:
            t.deal()
        return
    states = [t._state.game.rng.get_state() for t in tables]
    rows = np.zeros((len(tables), 766), np.uint32)
    for row, t, state in zip(rows, tables, states, strict=True):
        row[:136] = t._state.game.mahjong_tiles
        row[136:760] = state[1]
        row[760] = state[2]
    rows[:, 762] = 136
    walls = _shuffle(rows, device)
    for t, row, state in zip(tables, walls, states, strict=True):
        game = t._state.game
        if check:
            expected = game.mahjong_tiles.copy()
            game.rng.shuffle(expected)
            ref = game.rng.get_state()
            if not (
                np.array_equal(expected, row[:136])
                and np.array_equal(ref[1], row[136:760])
                and ref[2] == row[760]
            ):
                raise ValueError("WU shuffled wall or random state mismatch")
        game.rng.set_state((state[0], row[136:760], int(row[760]), *state[3:]))
        game._shuffled = row[:136]
        t.deal()
    timer = latency.current()
    if timer and timer.phase:
        timer.native["deals"] += len(tables)


@latency.timed("wall")
def pairs(specs, *, pool=None, resident_only=False):
    """Shuffle the unread range once per pair, retaining the immutable prefix."""
    from random import Random

    device, check = backend_settings()
    if not device or not specs:
        return None
    rows = np.zeros((len(specs), 766), np.uint32)
    for row, (wall, start, stop, seed) in zip(rows, specs, strict=True):
        if not 0 <= start <= stop <= 136 or len(wall) != 136:
            raise ValueError("invalid WU branch wall bounds")
        row[:136] = wall
        row[761:] = start, stop, 1, seed & 0xFFFFFFFF, seed >> 32
    result = _shuffle(
        rows, device, private=True, pool=pool, resident_only=resident_only and not check
    )[:, :136]
    if check:
        for row, (wall, start, stop, seed) in zip(result, specs, strict=True):
            expected = wall.copy()
            Random(seed).shuffle(expected[start:stop])
            if not np.array_equal(row, expected):
                raise ValueError("WU paired wall mismatch")
    timer = latency.current()
    if timer and timer.phase:
        timer.native["paired_walls"] += len(specs)
    return result


class WallPool:
    """Private wall rows live for one rollout or PRISM batch, outside snapshots.

    For a paired trial both arms use the same read-only row. Their cursors
    advance independently and no row is ever copied into policy observations.
    """

    def __init__(self):
        self.slot = {}
        self.data = None
        self.streams = None

    @property
    def bound(self):
        return bool(self.slot)

    @latency.timed("wall")
    def reset(self, tables, device=None):
        self.streams = None
        device = device or backend_settings()[0]
        if not device:
            return
        self.slot = {t._state.game: i for i, t in enumerate(tables)}
        if not self.slot:
            self.data = None
            return
        # Install after the optional synthetic opening or suit transform.
        data = np.asarray([g.mahjong_tiles for g in self.slot], np.int32)
        if device == "cuda":
            import torch

            data = torch.from_numpy(data).to(device, non_blocking=True)
        self.data = data

    def persist(self, mirrored):
        """Upload each self-play lane's MT19937 state only at match start."""
        import torch

        packed = np.zeros((len(self.slot), 766), np.uint32)
        for game, i in self.slot.items():
            _, keys, pos, _, _ = game.rng.get_state()
            packed[i, 136:760] = keys
            packed[i, 760] = pos
        packed[:, 762] = 136
        self.streams = torch.from_numpy(packed.view(np.int32))
        if not isinstance(self.data, np.ndarray):
            self.streams = self.streams.to(self.data.device, non_blocking=True)
        self.mirrored = torch.as_tensor(
            mirrored, device=self.streams.device, dtype=torch.bool
        )

    @latency.timed("wall")
    def advance(self, ids):
        """Draw from the preceding physical wall, including any suit swap."""
        import torch

        state = self.streams.index_select(0, ids)
        walls = torch.as_tensor(self.data)
        state[:, :136] = walls.index_select(0, ids)
        if state.is_cuda:
            _, launch = wt_kernels._launcher()
            launch("wu_walls", (len(ids) + 31) // 32, state, len(ids))
        else:
            _shuffle(state.numpy().view(np.uint32), "cpu")
        tiles = state[:, :136]
        # Same physical permutation as mahjong_curriculum.swap_suits.
        tiles.copy_(
            torch.where(
                self.mirrored[ids, None] & (tiles < 72), (tiles + 36) % 72, tiles
            )
        )
        self.streams.index_copy_(0, ids, state)
        walls.index_copy_(0, ids, tiles)
        return state

    @latency.timed("wall")
    def refresh(self, tables):
        if not self.slot or not tables:
            return
        games = [t._state.game for t in tables]
        slots = np.asarray([self.slot[g] for g in games], np.int64)
        data = np.asarray([g.mahjong_tiles for g in games], np.int32)
        if isinstance(self.data, np.ndarray):
            self.data[slots] = data
        else:
            import torch

            d = self.data.device
            self.data.index_copy_(
                0,
                torch.from_numpy(slots).to(d, non_blocking=True),
                torch.from_numpy(data).to(d, non_blocking=True),
            )


class Uniforms:
    """Action RNG separate from walls and PRISM selection. Seed once on the host."""

    def __init__(self, streams, device):
        import torch

        seeds = np.zeros((len(streams), 766), np.uint32)
        for i, source in enumerate(streams):
            seeds[i, 136:761] = source.getstate()[1]
        self.state = torch.from_numpy(seeds.view(np.int32)).to(
            device, non_blocking=True
        )

    def draw(self, positions):
        """One entry per table. Positive indices must be unique in a tick."""
        import torch

        if (
            positions.ndim != 1
            or positions.dtype != torch.long
            or positions.device != self.state.device
        ):
            raise ValueError("invalid WU random stream indices")
        positions = positions.contiguous()
        out = torch.empty_like(positions, dtype=torch.float64)
        n = len(out)
        if positions.is_cuda:
            _, launch = wt_kernels._launcher()
            launch("wu_uniforms", (n + 31) // 32, self.state, positions, out, n)
        else:
            fn = wt_kernels._module().wu_uniforms
            fn.argtypes = [ctypes.c_void_p] * 3 + [ctypes.c_int]
            fn.restype = None
            if torch.any(positions >= len(self.state)):
                raise IndexError("WU stream outside bank")
            fn(self.state.data_ptr(), positions.data_ptr(), out.data_ptr(), n)
        return out
