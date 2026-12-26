"""Stream old Tenhou XML into compact, evaluation-only first-hand samples."""

import argparse
from collections import Counter, defaultdict
from contextlib import closing
import gzip
from html import unescape
import json
from pathlib import Path
import re
from urllib.parse import unquote
from xml.etree import ElementTree as ET

from vlm_rl.envs.mahjong.env import PublicMove
from vlm_rl.envs.mahjong.history import EMPTY, WINDOW, finish_hand

FORMAT = "tenhou-first-hand-eval-v2"
LONG = 128


def meld(who, m):
    """Four-player Tenhou bit fields. Preserve physical copies and source."""
    source = (who + (m & 3)) % 4
    if m & 4:
        run, called = divmod(m >> 10, 3)
        base = run // 7 * 9 + run % 7
        tiles = [4 * (base + i) + ((m >> (3 + 2 * i)) & 3) for i in range(3)]
        kind = "chi"
    elif m & 24:
        face, called = divmod(m >> 9, 3)
        fourth = (m >> 5) & 3
        tiles = [face * 4 + i for i in range(4) if i != fourth]
        kind = "pon" if m & 8 else "chakan"
        if kind == "chakan":
            tiles.append(face * 4 + fourth)
    elif m & 32:
        raise ValueError("unexpected north extraction")
    else:
        face, called = divmod(m >> 8, 4)
        tiles = list(range(4 * face, 4 * face + 4))
        kind = "daiminkan" if source != who else "ankan"
        if kind == "ankan":
            called = -1
    return ("n", kind, who, (source, called, tiles))


def ints(value):
    return [int(x) for x in value.split(",")]


def hands(root):
    events = []
    for item in root:
        tag, a = item.tag.lower(), item.attrib
        if tag == "init":
            if events:
                yield events
            seed = ints(a["seed"])
            events = [
                (
                    "init",
                    False,
                    [seed[5]],
                    [ints(a[f"hai{i}"]) for i in range(4)],
                    [],
                    [],
                    int(a["oya"]),
                    *seed[:3],
                    ints(a["ten"]),
                )
            ]
        elif tag == "n":
            events.append(meld(int(a["who"]), int(a["m"])))
        elif tag in ("reach", "dora"):
            events.append(
                ("dora", int(a["hai"]))
                if tag == "dora"
                else ("reach", int(a["who"]), int(a["step"]))
            )
        elif tag[0] in "tuvwdefg" and tag[1:].isdigit():
            if tag[0] in "tuvw":
                events.append(("tuvw", "tuvw".index(tag[0]), int(tag[1:])))
            else:
                events.append(("defg", "defg".index(tag[0]), int(tag[1:]), None))
        elif tag not in (
            "go",
            "un",
            "taikyoku",
            "bye",
            "shuffle",
            "agari",
            "ryuukyoku",
            "owari",
        ):
            raise ValueError(f"unsupported record type {tag}")
    if events:
        yield events


def public_events(events):
    """Only completed public moves. A draw is never an encoder token."""
    drawn = [None] * 4
    declared = set()
    for event in events:
        tag = event[0]
        move = None
        if tag == "tuvw":
            drawn[event[1]] = event[2]
        elif tag == "reach" and event[2] == 1:
            declared.add(event[1])
        elif tag == "defg":
            _, seat, tile, _ = event
            move = PublicMove(
                seat,
                "riichi" if seat in declared else "discard",
                (tile,),
                drawn[seat] == tile,
            )
            declared.discard(seat)
            drawn[seat] = None
        elif tag == "n":
            _, kind, seat, (source, called, tiles) = event
            drawn[seat] = None
            move = PublicMove(seat, kind, tuple(tiles), False, called, source)
        yield event, move


def names(root, link):
    user = root.find("un")
    ids = [unquote(user.get(f"n{i}", ""), errors="strict") for i in range(4)]
    text = unescape(link.decode("utf8"))
    if any(name and name not in text for name in ids):
        raise ValueError("log_links and logs disagree on the players")
    return tuple(
        name
        if name.strip().lower() not in ("", "no_name", "guest", "anonymous")
        and ids.count(name) == 1
        else None
        for name in ids
    )


def games(directory, limit, stats):
    """Use binary rows. Link records may end with CR CR LF on Windows."""
    with (
        (directory / "logs.txt").open("rb") as logs,
        (directory / "log_links.txt").open("rb") as links,
    ):
        last = 0
        for line, link in zip(logs, links, strict=True):
            stats["read"] += 1
            time = re.search(rb"log=(\d{10})", link)
            if time is None:
                raise ValueError("missing link time")
            stamp = int(time[1]) * 100 + int(link[3:5])
            if stamp < last:
                raise ValueError(f"unordered timestamp at row {stats['read']}")
            last = stamp
            root = ET.fromstring(line)
            mode = int(root.find("go").get("type"))
            if mode & 16:
                stats["three_player"] += 1
                continue
            ids = names(root, link)
            rounds = list(hands(root))
            if not rounds or sum(
                e.tag == "ryuukyoku" or e.tag == "agari" for e in root
            ) < len(rounds):
                stats["incomplete"] += 1
                continue
            stats["four_player"] += 1
            yield stamp, ids, mode, rounds
            if stats["four_player"] >= limit:
                return


def archive(directory, path, *, warmup, matches):
    if warmup < 0 or matches < 1:
        raise ValueError("expected nonnegative warmup and a positive evaluation size")
    past = defaultdict(tuple)
    public_rates = {}
    seen = Counter()
    stats = Counter()
    # Entries at a given minute cannot see one another.
    pending = {}
    pending_rates = {}
    last = None
    path.parent.mkdir(parents=True, exist_ok=True)
    with (
        closing(games(directory, warmup + matches, stats)) as source,
        gzip.open(path, "xt", compresslevel=2) as out,
    ):
        for i, (time, players, mode, rounds) in enumerate(source):
            if time != last:
                past.update(pending)
                pending.clear()
                public_rates.update(pending_rates)
                pending_rates.clear()
                last = time
            prior = tuple(past.get(k, ()) if k else () for k in players)
            seen.update(k for k in players if k)
            final = EMPTY
            outcomes = []
            for events in rounds:
                moves = [m for _, m in public_events(events) if m]
                final = finish_hand(final, moves)
                outcomes.append(
                    [
                        [
                            int(
                                any(
                                    m.seat == s
                                    and m.kind in ("chi", "pon", "daiminkan")
                                    for m in moves
                                )
                            ),
                            int(any(m.seat == s and m.kind == "riichi" for m in moves)),
                        ]
                        for s in range(4)
                    ]
                )
            rates = []
            for seat, (k, prev, new) in enumerate(
                zip(players, prior, final, strict=True)
            ):
                recent = public_rates.get(k, ())
                rates.append(
                    [len(recent), sum(x[0] for x in recent), sum(x[1] for x in recent)]
                )
                if k:
                    pending[k] = (new + prev)[:WINDOW]
                    pending_rates[k] = (
                        tuple(o[seat] for o in reversed(outcomes)) + recent
                    )[:LONG]
            if i < warmup:
                continue
            stats["matches"] += 1
            stats["hands"] += len(rounds)
            stats["seats_with_past"] += sum(bool(x) for x in prior)
            stats["south_matches" if mode & 8 else "east_matches"] += 1
            # No names, account keys, timestamps, ratings or future walls.
            # The decoder keeps evaluation targets separate from public inputs.
            print(
                json.dumps(
                    dict(
                        format=FORMAT,
                        evaluation_only=True,
                        game_type=mode,
                        history=prior,
                        past_counts=rates,
                        first=rounds[0],
                        behavior=outcomes,
                    ),
                    separators=(",", ":"),
                ),
                file=out,
            )
    stats.update(
        unique_names=len(seen),
        repeat_names=sum(n > 1 for n in seen.values()),
        bytes=path.stat().st_size,
    )
    return dict(stats)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("path", type=Path)
    parser.add_argument("--warmup", type=int, default=256)
    parser.add_argument("--matches", type=int, default=1024)
    options = parser.parse_args()
    print(json.dumps(archive(**vars(options)), indent=2))
