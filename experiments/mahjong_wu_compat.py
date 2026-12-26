"""Standalone WU equivalence check. No training, opponents, or checkpoint writes."""

import argparse
import json
from collections import Counter
from random import Random
from types import SimpleNamespace

import torch

from experiments.mahjong_arena_speed import model_for
from experiments.mahjong_call_drills import call_table
from experiments.mahjong_decision_drills import DRILLS, decision_table
from experiments.mahjong_yaku_drills import exercise
from play.mahjong.table import Table
from vlm_rl.envs.mahjong import latency, wt_batch, wt_kernels, wu_turn


def _compare(a, b, where):
    if (a.phase, a.turn, a.result, a.scores(), a.log) != (
        b.phase,
        b.turn,
        b.result,
        b.scores(),
        b.log,
    ):
        raise ValueError(f"{where} settlement, log, turn or score mismatch")
    if a.phase == "play" and (a.observation != b.observation or a._events != b._events):
        raise ValueError(f"{where} observation or ordered legal action mismatch")
    if (
        a._state.game.tile_index != b._state.game.tile_index
        or a._state.game.events != b._state.game.events
    ):
        raise ValueError(f"{where} wall cursor or queue mismatch")
    for p, q in zip(a.board.players, b.board.players, strict=True):
        for name in (
            "hand",
            "waiting_type",
            "waiting_score",
            "waiting_limit",
            "is_furiten",
            "is_temp_furiten",
            "is_ippatsu",
            "is_reached",
            "tiles_cannot_be_thrown",
        ):
            if getattr(p, name) != getattr(q, name):
                raise ValueError(f"{where} private state mismatch in {name}")


def fixtures():
    for i in range(6):
        yield call_table(782 + i, 169, i)[0]
    for name in DRILLS:
        yield decision_table(8200, 169, name, 8200)[0]
    for k in (1, 7, 18, 39, 47):
        yield exercise(8600 + k, 169, k)[0]


def response_views():
    """A deterministic small sample with repeated physical meld choices."""
    rng = Random(1972)
    for i in range(2):
        table = Table((), 724 + i, 169, rules="majsoul" if i else "tenhou")
        for _ in range(100):
            if table.phase == "end":
                break
            if table.phase == "round":
                table.deal()
            if table.choices[0].kind == "pass":
                yield table.observation
            table.play(rng.randrange(len(table.choices)))


@torch.inference_mode()
def run(device, seed, tables, steps):
    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable. GPU compatibility has NOT been tested.")
    torch.manual_seed(seed)
    torch.set_num_threads(1)
    model = model_for(SimpleNamespace(experiment="WU", checkpoint=None)).to(device)
    print(
        f"WU {torch.cuda.get_device_name() if device == 'cuda' else 'CPU'}  seed {seed}, {tables} tables × {steps} turns",
        flush=True,
    )
    rng = Random(seed)
    counts = Counter()

    def inputs(views):
        # check=True compares each encoded field, including the greedy follow-up
        # discards. Compare the assembled inputs and all three heads as well.
        with wt_batch.feature_backend(device, check=True):
            actual = model._inputs(views)
        with wt_batch.feature_backend(None):
            reference = model._inputs(views, fused_upload=False)
        if len(actual) != 21 or len(reference) != len(actual):
            raise ValueError("unexpected WU input layout")
        for x, y in zip(actual, reference, strict=True):
            torch.testing.assert_close(x, y, rtol=0, atol=0)
        left = model(tuple(actual), action_values=True)
        right = model(tuple(reference), action_values=True)
        for x, y in zip(left, right, strict=True):
            if x.isnan().any():
                raise ValueError("NaN in WU outputs")
            torch.testing.assert_close(x, y, rtol=1e-5, atol=1e-6)
        counts["checked_inputs"] += len(views)

    def advance(pairs, actions, stage):
        with wt_batch.feature_backend(device, check=True):
            wu_turn.play_batch(
                [(b, i) for (_, b), i in zip(pairs, actions, strict=True)]
            )
        for lane, ((a, b), i) in enumerate(zip(pairs, actions, strict=True)):
            counts[a.choices[i].kind] += 1
            a.play(i)
            _compare(a, b, f"{stage} lane={lane} action={i}")

    def report(name):
        if "컴파일" in name:
            print(name, flush=True)

    with latency.collect() as timer, wt_kernels.trace(report):
        timer.start("compat")
        print("특수 행동과 후속 타패 대조", flush=True)
        pairs = list(zip(fixtures(), fixtures(), strict=True))
        inputs([a.observation for a, _ in pairs])
        print("실제 대국의 패스·중복 부로와 선택한 후속 타패 대조", flush=True)
        inputs(list(response_views()))
        if not timer.native["replies"]:
            raise RuntimeError("no native response input was exercised")
        advance(
            pairs,
            [
                next(
                    (
                        i
                        for i, c in enumerate(a.choices)
                        if c.kind
                        in (
                            "riichi",
                            "ron",
                            "tsumo",
                            "chi",
                            "pon",
                            "ankan",
                            "chakan",
                            "daiminkan",
                            "yao9",
                        )
                    ),
                    0,
                )
                for a, _ in pairs
            ],
            "drill",
        )

        def games():
            return [
                Table((), seed + i, 169, rules="majsoul" if i % 2 else "tenhou")
                for i in range(tables)
            ]

        pairs = list(zip(games(), games(), strict=True))
        for step in range(steps):
            pairs = [(a, b) for a, b in pairs if a.phase != "end"]
            if not pairs:
                break
            for a, b in pairs:
                if a.phase == "round":
                    a.deal()
                    b.deal()
            if step in (0, steps // 2, steps - 1):
                inputs([b.observation for _, b in pairs])
            actions = [
                next(
                    (
                        i
                        for i, c in enumerate(a.choices)
                        if c.kind
                        in ("ron", "tsumo", "riichi", "daiminkan", "ankan", "chakan")
                    ),
                    rng.randrange(len(a.choices)),
                )
                for a, _ in pairs
            ]
            advance(pairs, actions, step)
            if step % 32 == 0:
                print(f"대국 전이 {step + 1}/{steps}", flush=True)
        if device == "cuda":
            torch.cuda.synchronize()
            if not timer.native["direct"]:
                raise RuntimeError("no direct GPU input was exercised")
        if not timer.native["turns"] or not timer.native["melds"]:
            raise RuntimeError("missing native turn coverage")
        return {
            "result": "PASS",
            "device": device,
            "actions": dict(counts),
            "native": dict(timer.native),
            "training": False,
        }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--seed", type=int, default=1222)
    parser.add_argument("--steps", type=int, default=320)
    parser.add_argument("--tables", type=int, default=8)
    args = parser.parse_args()
    if min(args.steps, args.tables) <= 0:
        parser.error("steps and tables must be positive")
    print(json.dumps(run(**vars(args)), ensure_ascii=False))


if __name__ == "__main__":
    main()
