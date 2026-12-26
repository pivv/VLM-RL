"""The async path must choose the same paired trials as the serial collector."""

from random import Random
from threading import Event, current_thread
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from experiments import mahjong_counterfactual as cf
from experiments.mahjong_aux_replay import stage_replay
from vlm_rl.envs.mahjong import wu_resident, wu_review


def test_delay_does_not_replace_a_live_snapshot():
    pool = SimpleNamespace(cuda=False, states=np.zeros((2, 800), np.int32))
    table = SimpleNamespace(slot=0, pool=pool)
    snapshots = wu_review.Snapshots(pool, 1)
    retained = []
    for i in range(83):
        table.slot = i % 2
        pool.states[table.slot].fill(i)
        retained.extend(snapshots.capture([table]))
    assert len(snapshots.pages) == 3
    for j, ref in enumerate(retained):
        assert (ref.read() == j).all()
    retained.clear()
    for _ in range(100):
        snapshots.capture([table])
    assert len(snapshots.pages) == 3


def test_ordered_worker_drains_and_propagates_failures():
    start, release = Event(), Event()

    def first():
        start.set()
        assert release.wait(3)
        rows.append(1)

    rows = []
    with wu_review.Reviews(True) as reviews:
        reviews.submit(first)
        assert start.wait(3)
        reviews.submit(rows.append, 2)
        assert not rows
        release.set()
    assert rows == [1, 2]
    with pytest.raises(ArithmeticError), wu_review.Reviews(True) as reviews:
        reviews.submit(lambda: 1 / 0)


def test_replay_overlap_keeps_single_writer_and_joins():
    started, release = Event(), Event()
    records = []
    owner = current_thread()

    def collect(paths, labels):
        assert current_thread() is not owner
        started.set()
        assert release.wait(3)
        records.append((paths, labels))

    replay = SimpleNamespace(collect=collect)
    with stage_replay(replay, "paths", "labels") as timing:
        assert started.wait(3)
        assert not records
        release.set()
    assert records == [("paths", "labels")]
    assert timing["replay_collect_seconds"] >= 0 and timing["replay_wait_seconds"] >= 0
    replay.collect = lambda *_: 1 / 0
    with pytest.raises(ArithmeticError), stage_replay(replay, None, None):
        pass


@pytest.mark.parametrize(
    "device",
    [
        "cpu",
        pytest.param(
            "cuda",
            marks=pytest.mark.skipif(
                not torch.cuda.is_available(), reason="CUDA unavailable"
            ),
        ),
    ],
)
@pytest.mark.parametrize("budget,screen", [(1, False), (2, True), (5, False)])
def test_device_selection_matches_seeded_walls(device, budget, screen, monkeypatch):
    # Run past an MT twist, change bank and shrink/reorder the batch. Force
    # final wins, held wins, no contrast, and priority changes in either direction.
    monkeypatch.setattr(cf, "fork_table", lambda t: t)
    rng = Random(221)
    n = 5
    states = np.zeros((2 * n, 800), np.int32)
    pool = SimpleNamespace(cuda=device == "cuda", states=states)
    if pool.cuda:
        pool.states = torch.as_tensor(states, device=device)
    send = lambda x: wu_resident.upload(pool, x)
    tables = {(j, None): SimpleNamespace(slot=2 * j) for j in range(n)}

    def create():
        return {j: cf.Selector(j, budget, prism=screen) for j in range(n)}

    actual, expected = create(), create()
    stream = wu_resident.Reservoir(pool, tables, actual, risk=True)
    decisions = []
    for k in range(480):
        ids = rng.sample(range(n), rng.randrange(1, n + 1))
        b = len(ids)
        spec = np.zeros((b, 21), np.int32)
        spec[:, 0] = [j * 2 + k % 2 for j in ids]
        moves = np.zeros((b, 4, 11), np.int64)
        moves[:, :, 0] = 1
        moves[:, :, 2] = np.arange(1, 5)
        review = np.zeros((b, 32), np.int32)
        review[:, 3] = -1
        risk = np.zeros((b, 14), np.float32)
        actions = np.zeros(b, np.int64)
        logp = np.zeros(b, np.float64)
        rows = []
        for i, j in enumerate(ids):
            tag = rng.randint(0, 6)
            win = tag == 1
            last = win and rng.randrange(4) == 0
            offer = "ron" if j % 2 else "tsumo"
            kind = 4 if j % 2 else 3
            sz = 2 if win else 4
            choices = [
                SimpleNamespace(kind=kind)
                for kind in (("pass", offer) if win else ("discard",) * 4)
            ]
            table = SimpleNamespace(
                board=SimpleNamespace(num_round=8),
                choices=choices,
                observation=SimpleNamespace(
                    choices=choices, round_index=7 if last else 0
                ),
            )
            states[spec[i, 0], 0] = table.observation.round_index
            states[spec[i, 0], 18:20] = [kind if win else 1, sz]
            states[spec[i, 0], 25] = 169
            played = rng.randrange(sz)
            actions[i] = played
            logp[i] = rng.choice([-0.01, -0.23])
            mask = ((1 << sz) - 1) ^ (1 << played)
            review[i, :3] = tag, mask, win or rng.randrange(2)
            if not win and rng.randrange(4) == 0:
                review[i, 3] = (played + 1) % sz
                risk[i, played] = rng.random()
            obs = SimpleNamespace(choices=moves[i])
            expected[j].observe(
                table, obs, played, logp[i], risk=risk[i], proposal=review[i]
            )
            rows.append((j, table, obs, played))
        if pool.cuda:
            pool.states.copy_(torch.from_numpy(states))
        packed = stream.advance(*map(send, (spec, review, moves, risk, actions, logp)))
        if pool.cuda:
            packed = packed.cpu().numpy()
        for (j, t, obs, played), row in zip(rows, packed, strict=True):
            actual[j].apply_pick(t, obs, played, row[32:])
            decisions.append(int(row[32]))

            def roots(selector):
                return [
                    (r.kind, r.obs_id, r.actions, r.nonce)
                    for r in ([r for _, r in selector.saved] + selector.finals)
                ]

            assert roots(expected[j]) == roots(actual[j])
    assert 8 in decisions if screen else 8 not in decisions
    assert (7 in decisions) == (budget >= 2)
