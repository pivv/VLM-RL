"""Price the optional two-channel draw forecast, without loading or updating a model."""

import argparse
import ctypes
import random
import time
import zlib
from contextlib import closing
from dataclasses import replace
from itertools import islice
from pathlib import Path
from statistics import median
from types import SimpleNamespace
from xml.etree import ElementTree as ET

import numpy as np

from vlm_rl.envs.mahjong import prospects, wt_batch, wt_kernels
from vlm_rl.envs.mahjong.constants import AKADORAS
from vlm_rl.envs.mahjong.scoring import Scoring

SOURCE = Path(__file__).with_suffix(".cpp")
KERNEL = "wu_draw_prices"


def arena_views(out):
    from experiments import mahjong_wu_analysis, mahjong_wu_backfill
    from experiments.mahjong_wu_placement import replay_views
    from experiments.mahjong_wu_rank_audit import read_game

    games, sources = mahjong_wu_analysis.completed(out)
    args = SimpleNamespace(out=out, device="cpu", batch=1, gpus=1)
    for game in games:
        key = game["step"], game["opponent"]
        _, jobs, _, _ = mahjong_wu_backfill.paired_jobs(args, game, sources[key])
        print(f"패보  {key[1]}@{key[0]}")
        for job in jobs:
            data, owners = read_game(job)
            moves = {
                i: row
                for i, row in enumerate(data["moves"])
                if owners[row["seat"]] and not row["forced"]
            }
            yield from replay_views(data, moves)


def tenhou_views(path, limit):
    from experiments import mahjong_tenhou_source as source
    from experiments.mahjong_tenhou_archive import hands, public_events
    from vlm_rl.envs.mahjong.board import MahjongBoard
    from vlm_rl.envs.mahjong.env import decision_view

    games, _ = source.split([path], limit, 1, 42)
    rng = random.Random(42)
    with closing(source.connect(path)) as db:
        name = source.table(db)
        for _, key in games:
            blob = source.fetch(db, name, key)
            for events in hands(ET.fromstring(zlib.decompress(blob, 47))):
                # Spread the timing batch over games, selecting before knowing
                # the action, hand strength, or result.
                target = rng.randrange(sum(e[0] == "defg" for e in events) or 1)
                board = MahjongBoard(169, play_mode="log_self_play")
                moves = []
                reach = None
                for event, move in public_events(events):
                    kind = event[0]
                    if kind == "reach" and event[2] == 1:
                        reach = event
                        continue
                    if kind == "defg":
                        seat = event[1]
                        offer = (
                            "defg",
                            seat,
                            board.players[seat].tiles_cannot_be_thrown,
                        )
                        if not target:
                            yield decision_view(board, seat, offer, tuple(moves))[0]
                            break
                        target -= 1
                        if reach:
                            board.process_reach(reach)
                            reach = None
                    getattr(board, "process_" + kind)(event)
                    if move:
                        moves.append(move)


def decisions(views):
    for obs in views:
        if obs.remaining < 5 or obs.seats[obs.seat].reached:
            continue
        # The structural batch shares one job between red/plain cuts. For the
        # cost probe use the highest-scoring retained copy of the same face.
        cuts = {}
        for c in obs.choices:
            if c.kind != "discard":
                continue
            tile = c.tiles[0]
            if tile // 4 not in cuts or tile not in AKADORAS:
                cuts[tile // 4] = c
        if len(cuts) > 1:
            yield replace(obs, choices=tuple(cuts.values()))


def pack(views):
    after, before, public = wt_batch._requests(views, wt_batch.Prepared())
    _, rows, history = wt_batch._pack(after, before, public)
    bonuses = np.zeros((len(after), 37), np.int32)
    index = {job[-2:]: i for i, job in enumerate(after)}
    for lane, obs in enumerate(views):
        visible = prospects.visible_tiles(obs)
        me = obs.seats[obs.seat]
        reds = set() if obs.game_type & 2 else set(AKADORAS)
        held = set(obs.hand) | {t for *_, tiles in me.melds for t in tiles}
        dora = np.bincount(
            [Scoring.compute_dora_tile_type(t) for t in obs.indicators], minlength=34
        )
        free = sum(1 << (t // 36) for t in reds - visible)
        for cut in obs.choices:
            tile = cut.tiles[0]
            hand = held - {tile}
            aka = reds & hand
            only = sum(
                1 << (t // 36)
                for t in aka.intersection(obs.hand)
                if not any(u != t and u // 4 == t // 4 for u in hand)
            )
            i = index[lane, tile // 4]
            bonuses[i, :34] = dora
            bonuses[i, 34:] = sum(dora[t // 4] for t in hand) + len(aka), free, only
    return rows, history, bonuses


def host(arrays):
    rows, history, bonuses = arrays
    n, total = len(bonuses), len(rows)
    lanes, stride = history.shape
    results = np.empty((n, 22), np.int64)
    draws = np.empty((n, 34, 105), np.int64)
    extra = np.empty((total, 35, wt_kernels.EDIT_WIDTH), np.int8)
    tokens = np.empty((n, wt_kernels.TOKEN_FIELDS), np.int16)
    safety = np.empty((lanes, 5, 34), np.uint8)
    prices = np.empty((n, 36, 2), np.int16)
    program = wt_kernels._module(SOURCE)
    normal = wt_kernels._host(SOURCE)
    probe = getattr(program, KERNEL)
    ptr, integer = ctypes.c_void_p, ctypes.c_int
    probe.argtypes = [ptr] * 4 + [integer, ptr, ptr, integer]
    probe.restype = None
    tables = wt_kernels.targets()
    params = (rows, *tables, results, draws, extra, tokens, history, safety)
    prices_args = (rows, bonuses, results, history, stride, draws, prices, n)

    def baseline():
        draws.fill(0)
        tokens.fill(0)
        if normal(*(x.ctypes.data for x in params), n, total, stride, lanes):
            raise ValueError("WT 계산 실패")

    def added():
        probe(*(x if isinstance(x, int) else x.ctypes.data for x in prices_args))

    return baseline, added, results, prices


def gpu(arrays):
    import torch

    rows, history, bonuses = [torch.from_numpy(x).cuda() for x in arrays]
    n, total = len(bonuses), len(rows)
    lanes, stride = history.shape
    tables, launch = wt_kernels._launcher((KERNEL, SOURCE))
    groups = rows.new_empty((n, 4, 10, 5), dtype=torch.int64)
    buffer = rows.new_empty(
        (wt_kernels._output_bytes(n, total, lanes),), dtype=torch.uint8
    )
    results, quotes, tokens, extra, safety = wt_kernels._output_views(
        buffer, n, total, lanes
    )
    draws = rows.new_empty((n, 34, 105), dtype=torch.int64)
    prices = rows.new_empty((n, 36, 2), dtype=torch.int16)

    def baseline():
        draws.zero_()
        tokens.zero_()
        launch("wt_local", n * 40, rows, *tables, groups)
        launch("wt_finish", (n + 31) // 32, rows, groups, results, n)
        launch("wt_future", n, rows, results, draws)
        launch("wt_extra", (total + 31) // 32, rows, extra, total)
        launch("wt_safety", (lanes + 31) // 32, history, safety, stride, lanes)
        launch(
            "wt_tokens", (n + 31) // 32, rows, safety, results, extra, draws, tokens, n
        )
        quotes.copy_(draws[:, :, 103:105])

    def added():
        launch(KERNEL, n, rows, bonuses, results, history, stride, draws, prices, n)

    return baseline, added, results, prices


def measure(baseline, added, device, repeat):
    if device == "cuda":
        import torch

        start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))

    def timed(mode):
        if device == "cuda":
            start.record()
        else:
            before = time.perf_counter()
        if mode != 2:
            baseline()
        if mode != 0:
            added()
        if device == "cuda":
            end.record()
            end.synchronize()
            return start.elapsed_time(end)
        return 1000 * (time.perf_counter() - before)

    samples = [[], [], []]
    for r in range(repeat + 3):
        for mode in (0, 1, 2) if r % 2 else (1, 0, 2):
            elapsed = timed(mode)
            if r >= 3:
                samples[mode].append(elapsed)
    return [median(x) for x in samples]


def openings(views, rows, shanten, prices):
    """Only the diagnostic uses the scoreboard. Both features remain gross points."""
    import torch

    from vlm_rl.envs.mahjong import placement, policy

    state = torch.from_numpy(np.stack([policy.encode(v).state for v in views]))
    targets = (80 * placement.overtake_thresholds(state)).round().numpy()
    idx = np.flatnonzero(shanten == 0)
    rivals = targets[rows[idx, 113]]
    need = rivals[..., [1, 3]]  # direct ron or gross tsumo, hundreds of points

    def enough(points):
        return ((points[:, None] >= need) & (points[:, None] > 0)).any(-1)

    behind = (rivals[..., 0] > 0) & ~enough(prices[idx, 34])
    opens = behind & enough(prices[idx, :34].max(1))
    return int(opens.sum()), int(behind.sum())


def describe(views, arrays, results, prices):
    rows, history, bonuses = arrays
    n = len(bonuses)
    s = (results[:, 1] >> 34) - 1
    left = 4 - rows[:n, 79:113]
    now, future = prices[:, 34], prices[:, :34]
    gain = prices[:, 35]
    improved = future > now[:, None]
    assert (gain >= improved.sum(1)).all()
    assert (gain <= (improved * left[..., None]).sum(1)).all()
    print(
        f"일반 타패 {len(history):,}국면  후보 {n:,}개  텐파이 {(s == 0).sum():,}  1샨텐 {(s == 1).sum():,}"
    )
    print(
        "현재보다 높은 타점이 가능한 후보 / 해당 샨텐 후보  ·  후보별 상승패 장수 / 미확인 장수의 평균"
    )
    for level in (0, 1):
        mask = s == level
        if not mask.any():
            continue
        for j, name in enumerate(("론", "쯔모")):
            copies = gain[mask, j]
            rate = (copies / left[mask].sum(1)).mean()
            print(
                f"{level}샨텐 {name}  {(copies > 0).sum():,}/{mask.sum():,} ({(copies > 0).mean():.2%})  ·  {rate:.2%}"
            )
    opened, blocked = openings(views, rows, s, prices)
    if blocked:
        print(
            f"텐파이 후보 × 앞선 상대  직격·쯔모 모두 역전 불가 → 손바꿈 후 가능  {opened:,}/{blocked:,} ({opened / blocked:.2%})"
        )
    print(
        "1샨텐 현재값은 0. 직접 쯔모 화료 제외. 리치 추가 없이 공개 도라·가능한 적패 포함. 실현 확률은 미측정."
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument(
        "--out", type=Path, help="WU 실행 폴더, 최신 완료 아레나부터 재생"
    )
    source.add_argument("--db", type=Path, help="천봉 00a9 SQLite 기보")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--batch", type=int, default=512, help="일반 타패 국면 수")
    parser.add_argument("--repeat", type=int, default=21)
    args = parser.parse_args()
    if min(args.batch, args.repeat) < 1:
        parser.error("--batch와 --repeat는 양수여야 합니다.")
    if args.device == "cuda":
        import torch

        if not torch.cuda.is_available():
            parser.error("CUDA 장치 접근 불가. CPU 측정은 --device cpu")
        print(torch.cuda.get_device_name())
    views = arena_views(args.out) if args.out else tenhou_views(args.db, args.batch)
    batch = list(islice(decisions(views), args.batch))
    if not batch:
        parser.error("일반 타패 표본 없음")
    arrays = pack(batch)
    normal, added, result, prices = host(arrays)
    normal()
    added()
    describe(batch, arrays, result, prices)
    if args.device == "cuda":
        normal, added, gpu_result, gpu_prices = gpu(arrays)
        normal()
        added()
        np.testing.assert_array_equal(result[:, 1], gpu_result[:, 1].cpu().numpy())
        np.testing.assert_array_equal(prices, gpu_prices.cpu().numpy())
        print("CPU/CUDA 샨텐·대기와 최대 타점·상승 장수 일치")
    base, both, extra = measure(normal, added, args.device, args.repeat)
    print(
        f"{args.device} {args.repeat}회 중앙값  기존 WT {base:.3f}ms  추가 후 {both:.3f}ms ({both / base - 1:+.1%})  타점 단독 {extra:.3f}ms"
    )
    print(
        "동일 입력·버퍼 재사용. 구조 계산과 추가 타점 커널만 측정. 패보 재생·입력 준비·모델·PPO 제외."
    )


if __name__ == "__main__":
    main()
