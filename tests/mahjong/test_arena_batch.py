"""Native arena uses the same wall, player-relative events and greedy action rules."""

import argparse
import json
from pathlib import Path
from threading import Barrier

import pytest
import torch

from experiments import mahjong_arena as arena
from experiments import mahjong_arena_batch as batch
from experiments import mahjong_wu_compare as compare
from experiments.mahjong_external import ArenaTable
from vlm_rl.envs.mahjong import wt_batch, wu_table, wu_turn, wu_wall

from .test_t_inputs import policy


@pytest.mark.parametrize(
    "device",
    [
        "cpu",
        pytest.param(
            "cuda",
            marks=pytest.mark.skipif(
                not torch.cuda.is_available(), reason="CUDA required"
            ),
        ),
    ],
)
def test_independent_native_policies_and_private_events(device):
    with torch.inference_mode(), wt_batch.feature_backend(device):
        lanes = [batch.EventLane(1222 + i, 169) for i in range(4)]
        reference = [ArenaTable((), 1222 + i, 169) for i in range(4)]
        wu_wall.deal(lanes)
        walls = wu_wall.WallPool()
        walls.reset(lanes)
        wu_table.Engine(lanes, walls).deal(lanes)
        for family in ("WU", "WT", "WH"):
            model = policy(family).to(device)
            actions = batch.decisions(model, lanes)
            for a, t in zip(actions, reference, strict=True):
                logits = model.action_logits([t.observation])[0]
                assert a == batch.choose_greedy(t.choices, logits, model)
        calls = 0
        for _ in range(60):
            steps = []
            for t, r in zip(lanes, reference, strict=True):
                if t.phase != "play":
                    continue
                assert t.turn == r.turn
                assert list(t.private_events(t.turn)) == list(r.private_events(r.turn))
                assert t.choices == r.choices
                a = next(
                    (i for i, c in enumerate(r.choices) if c.kind in ("chi", "pon")), 0
                )
                calls += r.choices[a].kind in ("chi", "pon")
                r.play(a)
                steps.append((t, a))
            wu_turn.play_batch(steps)
        assert calls


def test_paired_match_is_replayable_with_external_seats():
    records = {}

    def publish(job, data):
        i, _ = job
        observed = data.pop("behavior")
        assert len(observed) == 4 and observed[0]["hands"] == len(
            data["match"]["rounds"]
        )
        row = json.loads(json.dumps(data, default=int))
        records[job] = arena.simulate((), 1222 + i, i % 4, row, None)["match"]

    stats = batch.play(
        [(0, "one"), (0, "two")],
        "one",
        "two",
        {},
        {"one": lambda t: 0, "two": lambda t: 0},
        start=1222,
        device="cpu",
        tables=2,
        workers=2,
        publish=publish,
        events=True,
    )
    assert stats["games"] == 2 and stats["counts"]["hands"] >= 16
    assert stats["steps_s"] > 0 and stats["estimated_256_seconds"] > 0
    assert arena.pair_row(records[0, "one"], records[0, "two"])["seed"] == 1222


@pytest.mark.parametrize("suite", ["all", "core"])
def test_concurrent_opponents_use_separate_gpu_slots(monkeypatch, suite):
    assert compare.adapter(Path("web")) == "web"
    parser = argparse.ArgumentParser()
    compare.options(parser)
    args = parser.parse_args(["web", suite, "--arena-gpus", "2"])
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 2)
    barrier = Barrier(2, timeout=10)
    completed = []

    def match(local, a, b, out):
        assert a == Path("web") and local.arena_tables == 256
        completed.append((local.gpu_index, b.name))
        barrier.wait()

    monkeypatch.setattr(compare, "match", match)
    compare.compare(args)
    assert {b for _, b in completed} == set(compare.SUITES[suite])
    assert {slot for slot, _ in completed} == {0, 1}
