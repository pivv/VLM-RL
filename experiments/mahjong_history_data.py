"""Build per-seat public memories and strictly later, separately labelled decisions."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from experiments.mahjong_history_archive import read_game
from experiments.mahjong_tenhou_archive import hands, ints, public_events
from vlm_rl.envs.mahjong.hands import waits
from vlm_rl.envs.mahjong.player_history import (
    BOARD,
    MOVE,
    PublicResult,
    PublicRound,
)
from vlm_rl.envs.mahjong.wait_profiles import S, shape_code

TASKS = (
    "tenpai",
    "push",
    "open",
    "riichi",
    "win",
    "deal_in",
    "win_8000",
    "chiitoi_win",
    "flush_win",
    "ryanmen",
    "tanki",
    "full_suji",
)
CONTEXT = BOARD + 34 * 4 + 5
WINDOW = 16
GAMES_PER_CHUNK = 16


def results(tags):
    """Convert only public hand-end tags. Do not use simulated hidden tiles."""
    info = [{"delta": 0} for _ in range(4)]
    for tag in tags:
        a = tag.attrib
        if "sc" in a:
            for s, n in enumerate(ints(a["sc"])[1::2]):
                info[s]["delta"] += n
        if tag.tag == "ryuukyoku":
            for s, r in enumerate(info):
                r["draw"] = True
                # Abortive draws may reveal a 14-tile hand, not a standing wait.
                if "type" not in a and f"hai{s}" in a:
                    r["shown"] = tuple(ints(a[f"hai{s}"]))
            continue
        who, source = int(a["who"]), int(a["fromwho"])
        if source != who:
            info[source]["dealt_in"] = True
        hand = ints(a["hai"])
        winning = int(a["machi"])
        hand.remove(winning)
        fu, points = ints(a["ten"])[:2]
        yakuman = "yakuman" in a
        if yakuman:
            kinds = ints(a["yakuman"])
            han = 0
        else:
            pairs = ints(a["yaku"])
            kinds = pairs[::2]
            han = sum(pairs[1::2])
        info[who].update(
            win=True,
            tsumo=source == who,
            points=points,
            han=han,
            fu=fu,
            yakuman=yakuman,
            yaku=tuple(kinds),
            shown=tuple(hand),
            winning_tile=winning,
        )
    return [PublicResult(**r) for r in info]


def public_context(board, s):
    v = board.context(s).tolist()
    v.extend(n / 4 for n in board.remaining)
    v.extend(int(f in board.river[s]) for f in range(34))
    v.extend(int(f in board.dora) for f in range(34))
    v.extend(
        int(
            any(
                board.evidence(j, f) for j in range(4) if j != s and board.ready[j] >= 0
            )
        )
        for f in range(34)
    )
    row = board.actions[s]
    v.extend(
        (
            len(row) / 20,
            sum(r[9] for r in row) / 20,
            sum(r[0] == 3 for r in row) / 4,
            sum(r[0] == 4 for r in row) / 4,
            sum(r[0] >= 5 for r in row) / 4,
        )
    )
    return np.array(v, np.float32)


def push_label(board, s, hand, tile):
    """Weak label for a free post-draw decision. No hidden information in the history."""
    threats = [j for j in range(4) if j != s and board.ready[j] >= 0]
    if board.ready[s] >= 0 or not threats:
        return -1

    def safe(t):
        return all(board.evidence(j, t // 4) for j in threats)

    if len({safe(t) for t in hand}) != 2:
        return -1
    return int(not safe(tile))


def targets(board, s, hand, draw, discard, result, opened, reached):
    # Only labels may access the true standing hand or subsequent events.
    counts = tuple(np.bincount([t // 4 for t in hand], minlength=34).tolist())
    wait = waits(counts)
    y = np.full(len(TASKS) + 68, -1, np.int8)
    if board.ready[s] < 0:
        y[0] = bool(wait)
        if discard is not None:
            y[1] = push_label(board, s, [*hand, draw], discard)
        if not board.open[s]:
            y[2:4] = opened, reached
    y[4:6] = result.win, result.dealt_in
    if result.win:
        y[6:9] = (
            result.points >= 8000,
            22 in result.yaku,
            bool({34, 35}.intersection(result.yaku)),
        )
    if wait:
        codes = board.relations(s)
        flags = 0
        for f in wait:
            flags |= shape_code(counts, f) | codes[f]
        y[9:11] = bool(flags & 1), bool(flags & (1 << 4))
        if any(code & (2 << S) for code in codes):
            y[11] = bool(flags & (2 << S))
        for f in range(34):
            if not board.evidence(s, f):
                y[len(TASKS) + f] = f in wait
    y[-34:] = np.asarray(counts) > 0
    return y


def round_data(events, settlement, seats, supervised, scheduled):
    _, _, indicators, raw, _, _, dealer, index, honba, sticks, scores = events[0]
    board = PublicRound(index, dealer, honba, sticks, scores, indicators)
    end = results(settlement)
    samples = {}
    if supervised:
        standing = [list(h) for h in raw]
        opened = {
            e[2] for e in events if e[0] == "n" and e[1] in ("chi", "pon", "daiminkan")
        }
        reached = {e[1] for e in events if e[0] == "reach" and e[2] == 2}
    for i, (e, move) in enumerate(public_events(events)):
        if e[0] == "dora":
            board.indicator(e[1])
        if e[0] == "reach" and e[2] == 2:
            board.deposit(e[1])
        if e[0] == "tuvw":
            _, s, t = e
            if supervised:
                # Stop immediately before a draw, at a predetermined turn or on
                # the first opposing riichi. Neither the tile nor the next action
                # decides whether to sample the observation.
                threatened = any(board.ready[j] >= 0 for j in range(4) if j != s)
                if s not in samples and (
                    len(board.actions[s]) >= scheduled or threatened
                ):
                    j = i + 1
                    while j < len(events) and events[j][0] in ("reach", "dora"):
                        j += 1
                    discard = (
                        events[j][2]
                        if j < len(events)
                        and events[j][0] == "defg"
                        and events[j][1] == s
                        else None
                    )
                    x = public_context(board, s)
                    y = targets(
                        board,
                        s,
                        standing[s],
                        t,
                        discard,
                        end[s],
                        s in opened,
                        s in reached,
                    )
                    samples[s] = (x, y)
                standing[s].append(t)
            board.wall -= 1
        if move is None:
            continue
        s = move.seat
        board.observe(move, record=s in seats)
        if supervised:
            remove = (
                move.tiles[-1:]
                if move.kind == "chakan"
                else [t for j, t in enumerate(move.tiles) if j != move.called]
            )
            for t in remove:
                standing[s].remove(t)
    return {s: board.finish(s, end[s]) for s in seats}, samples


def game_data(file, key, seats, supervised=False):
    game = read_game(file, key)
    settlement = []
    for tag in game:
        if tag.tag == "init":
            settlement.append([])
        elif tag.tag in ("agari", "ryuukyoku"):
            settlement[-1].append(tag)
    for i, (events, tags) in enumerate(zip(hands(game), settlement, strict=True)):
        if not tags:
            raise ValueError("missing settlement")
        yield round_data(events, tags, seats, supervised, 5 + (i * 3 + key) % 8)


def make_chunk(job):
    directory, cohort, number, entries = job
    rounds = []
    offsets = [0]
    context, labels, history, ids = [], [], [], []
    with (directory / "games.bin").open("rb") as src:
        for split, players, key, previous in entries:
            if split != cohort:
                raise ValueError("cohort mismatch")
            current = list(game_data(src, key, range(4), True))
            for s, person in enumerate(players):
                prior = []
                for earlier, seat in previous[s]:
                    if earlier >= key:
                        raise ValueError("time travel")
                    part = [rows[seat] for rows, _ in game_data(src, earlier, (seat,))]
                    prior += part[::-1]
                    if len(prior) >= WINDOW:
                        break
                rounds.extend(prior[:WINDOW][::-1])
                for rows, samples in current:
                    if s in samples:
                        x, y = samples[s]
                        context.append(x)
                        labels.append(y)
                        ids.append(person)
                        history.append(
                            (max(offsets[-1], len(rounds) - WINDOW), len(rounds))
                        )
                    rounds.append(rows[s])
                offsets.append(len(rounds))
    size = np.array([len(r.actions) for r in rounds])
    moves = np.zeros((len(rounds), size.max(), MOVE), np.uint8)
    for i, r in enumerate(rounds):
        moves[i, : len(r.actions)] = r.actions
    path = directory / f"{cohort}-{number:04d}.npz"
    np.savez(
        path,
        probe_only=True,
        actions=moves,
        board=np.stack([r.board for r in rounds]),
        result=np.stack([r.result for r in rounds]),
        offsets=offsets,
        context=np.stack(context),
        labels=np.stack(labels),
        history=history,
        ids=ids,
    )
    return len(context)


def build(directory, workers=2):
    meta = json.loads((directory / "index.json").read_text())
    if meta["window"] < WINDOW:
        raise ValueError("not enough history indexed")
    entries = [
        json.loads(line)
        for line in (directory / "index.jsonl").read_text().splitlines()
    ]
    if {p for c, players, *_ in entries if c == "fit" for p in players} & {
        p for c, players, *_ in entries if c == "test" for p in players
    }:
        raise ValueError("shared player")
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for split in ("fit", "test"):
            chosen = [r for r in entries if r[0] == split]
            if len(chosen) != meta[split]:
                raise ValueError(f"incomplete {split} index")
            jobs = [
                (
                    directory,
                    split,
                    i // GAMES_PER_CHUNK,
                    chosen[i : i + GAMES_PER_CHUNK],
                )
                for i in range(0, len(chosen), GAMES_PER_CHUNK)
            ]
            n = 0
            for i, b in enumerate(pool.map(make_chunk, jobs)):
                n += b
                if i % 10 == 0:
                    print(split, i, len(jobs), n, flush=True)
            print(split, len(chosen), n, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("directory", type=Path)
    p.add_argument("--workers", type=int, default=2)
    build(**vars(p.parse_args()))
