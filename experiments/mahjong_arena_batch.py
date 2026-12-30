"""Greedy arena batches. Each policy owns its input format and decision order."""

from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from time import perf_counter

import torch

from experiments.mahjong_arena_stats import Behavior
from experiments.mahjong_external import ArenaEvents
from experiments.mahjong_pairs import play_match, wall_id
from experiments.mahjong_vs_sl import choose_greedy
from play.mahjong.table import Table
from vlm_rl.envs.mahjong import wt_batch, wu_resident, wu_table, wu_turn, wu_wall


class EventLane(ArenaEvents, wu_table.Lane):
    def commit(self, action, report):
        n = len(self._state.history)
        super().commit(action, report)
        if action < 0:
            self.start_events()
        else:
            self.advance_events(n)


@torch.inference_mode()
def decisions(policy, tables, *, record=None):
    """One GPU-to-host read per policy batch, including combined riichi moves."""
    if getattr(policy, "decision_tokens", False):
        dispatch = wu_resident.Dispatch(tables)
        dispatch.device_inputs = True
        batch = wt_batch.encode_batch(policy, tables, tables=tables, dispatch=dispatch)
    else:
        batch = [t.observation for t in tables]
        if getattr(policy, "draw_recovery", False):
            batch = wt_batch.encode_batch(policy, batch)
    if record is None:
        logits = policy.action_logits(batch).float().cpu()
    else:
        from experiments.mahjong_wu_scores import Scores

        inputs = policy._inputs(batch)
        personal = getattr(policy, "action_outcomes", False)
        logits, _, pred, *profiles = policy(
            inputs, actor_only=True, predictions=True, wait_predictions=personal
        )
        # These outputs are already used by the public Actor. No extra forward,
        # oracle inputs or per-table GPU synchronizations.
        width = logits.size(1)
        fields = [
            logits.float(),
            pred[:, :3, :49].float().sigmoid().flatten(1),
            inputs[4][:, :, 0],
        ]
        if personal:
            raw = profiles[0].matchup_logits[:, :, :2, :]
            fields.append(raw[..., [0, 1, 22]].float().sigmoid().flatten(1))
        packed = torch.cat(fields, 1).cpu()
        logits = packed[:, :width]
        end = width + 3 * 49
        for t, row in zip(tables, packed, strict=True):
            if t.choices[0].kind == "discard":
                record[t] = Scores(
                    row[: len(t.choices)],
                    row[width:end].view(3, 49).numpy(),
                    row[end : end + 14].numpy(),
                    row[end + 14 :].view(3, 2, 3).numpy() if personal else None,
                )
    return [
        choose_greedy(t.choices, row[: len(t.choices)], policy)
        for t, row in zip(tables, logits, strict=True)
    ]


def verify(seed, seat, moves, scores, settlements, readings=None):
    # Reconstruct the same portable record as the scalar arena. play_match
    # checks every wall, seat, action, forced flag and physical tile.
    observer = Behavior(seat, dict(readings or ()))
    game = play_match(
        Table((), seed, 169), seed, 0, moves, None, None, inspect_move=observer.inspect
    )
    del game["mcts"]
    game["focal"] = seat
    if scores != game["scores"] or settlements != [r["scores"] for r in game["rounds"]]:
        raise ValueError(f"arena settlement mismatch for seed {seed}")
    return {"match": game, "moves": moves, "behavior": observer.finish(game)}


def _external(choose, t):
    with torch.inference_mode():
        return choose(t)


@torch.inference_mode()
def play(
    jobs,
    candidate,
    opponent,
    policies,
    external,
    *,
    start,
    device,
    tables,
    workers,
    publish,
    events=False,
    failed=None,
    record_scores=False,
):
    """Advance mixed lineups on the same table engine, then verify off-stream."""
    began = perf_counter()
    stats = Counter()
    seconds = Counter()
    pending = []
    done = 0
    last = began

    def drain(wait=False):
        nonlocal done
        while pending and (wait or pending[0][1].done() or len(pending) >= workers * 2):
            job, future, entries = pending.pop(0)
            try:
                data = future.result()
            except (ValueError, TypeError, KeyError, IndexError, AssertionError) as exc:
                if failed is None:
                    raise
                failed(job, exc)
                stats["failed"] += 1
                continue
            if entries:
                data["wu_scores"] = entries
            publish(job, data)
            done += 1

    kind = EventLane if events else wu_table.Lane
    with (
        wt_batch.feature_backend(device),
        ThreadPoolExecutor(workers) as pool,
        ThreadPoolExecutor(min(workers, 4)) as checks,
    ):
        for offset in range(0, len(jobs), tables):
            active = {
                kind(start + i, 169): (i, focus)
                for i, focus in jobs[offset : offset + tables]
            }
            moves = {t: [] for t in active}
            scores = {t: [] for t in active}
            saved = defaultdict(list)
            lanes = list(active)
            wu_wall.deal(lanes)
            walls = wu_wall.WallPool()
            walls.reset(lanes)
            engine = wu_table.Engine(lanes, walls)
            wall = {t: wall_id(t) for t in lanes}
            engine.deal(lanes)
            while active:
                groups = defaultdict(list)
                selected = {}
                readings = {}
                for t, (i, focus) in active.items():
                    if len(t.choices) == 1:
                        selected[t] = 0, 0.0
                    else:
                        name = (
                            candidate
                            if (t.turn == i % 4) == (focus == candidate)
                            else opponent
                        )
                        groups[name].append(t)
                # CPU bots run while compatible policies infer a whole batch.
                futures = {
                    name: [pool.submit(_external, external[name], t) for t in group]
                    for name, group in groups.items()
                    if name not in policies
                }
                for name in sorted(groups, key=lambda name: name in futures):
                    group = groups[name]
                    before = perf_counter()
                    if name in futures:
                        actions = []
                        for t, future in zip(group, futures[name], strict=True):
                            try:
                                actions.append(future.result())
                            except (
                                ValueError,
                                TypeError,
                                KeyError,
                                IndexError,
                                AssertionError,
                            ) as exc:
                                if failed is None:
                                    raise
                                failed(active.pop(t), exc)
                                if events:
                                    t.close_sessions()
                                stats["failed"] += 1
                                actions.append(None)
                    elif record_scores and name == candidate:
                        actions = decisions(policies[name], group, record=readings)
                    else:
                        actions = decisions(policies[name], group)
                    elapsed = perf_counter() - before
                    seconds[name] += elapsed
                    stats[name + "_decisions"] += len(group)
                    stats[name + "_batches"] += 1
                    for t, a in zip(group, actions, strict=True):
                        if t in active:
                            selected[t] = a, elapsed / len(group)
                if not active:
                    break
                before = perf_counter()
                for t, (a, duration) in selected.items():
                    c = t.choices[a]
                    if t in readings:
                        saved[t].append((len(moves[t]), readings[t]))
                    moves[t].append(
                        {
                            "seat": t.turn,
                            "index": a,
                            "deal": len(scores[t]),
                            "wall": wall[t],
                            "forced": len(t.choices) == 1,
                            "seconds": duration,
                            "searches": [],
                            "action": [c.kind, *map(int, c.tiles)],
                        }
                    )
                wu_turn.play_batch([(t, selected[t][0]) for t in active])
                stats["steps"] += len(active)
                fresh = []
                for t in list(active):
                    if t.phase == "play":
                        continue
                    scores[t].append(t.scores())
                    stats["hands"] += 1
                    if t.phase == "round":
                        fresh.append(t)
                        continue
                    job = active.pop(t)
                    if events:
                        t.close_sessions()
                    i, _ = job
                    pending.append(
                        (
                            job,
                            checks.submit(
                                verify,
                                start + i,
                                i % 4,
                                moves.pop(t),
                                t.scores(),
                                scores.pop(t),
                                saved.get(t),
                            ),
                            saved.pop(t, None),
                        )
                    )
                if fresh:
                    wu_wall.deal(fresh)
                    walls.refresh(fresh)
                    wall.update((t, wall_id(t)) for t in fresh)
                    engine.deal(fresh)
                seconds["table"] += perf_counter() - before
                drain()
                now = perf_counter()
                if now - last >= 10:
                    print(
                        f"[{opponent}] {device}  완료 {done}/{len(jobs)}반장  진행 {len(active)}탁  "
                        f"정산 {stats['hands']:,}국  {stats['steps'] / (now - began):,.1f}스텝/s",
                        flush=True,
                    )
                    last = now
        drain(True)
    elapsed = perf_counter() - began
    return {
        "device": device,
        "tables": tables,
        "games": done,
        "elapsed": elapsed,
        "counts": dict(stats),
        "seconds": dict(seconds),
        "steps_s": stats["steps"] / elapsed,
        "estimated_256_seconds": elapsed * 256 / done if done else None,
    }
