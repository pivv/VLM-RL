"""Local Tenhou history diagnostic. No player names, links, IDs as model features or PPO outputs."""

import argparse
import gzip
import json
from collections import Counter, defaultdict
from pathlib import Path
from xml.etree import ElementTree as ET

from experiments.mahjong_style_population import choose_group, names, paired


def index(
    source,
    output,
    tail=70000,
    window=32,
    warmup=None,
    test_tail=None,
    skip_mismatch=False,
):
    # Fixed holdout and a variable training prefix for sample-size experiments.
    start = tail * 2 // 7 if warmup is None else warmup
    split = tail * 9 // 14 if test_tail is None else tail - test_tail
    if not (0 <= start < split < tail and window > 0):
        raise ValueError("invalid warmup, holdout or window")
    output.mkdir(parents=True, exist_ok=False)
    people = {}
    previous = defaultdict(list)
    totals = Counter()
    with (
        (output / "games.bin").open("xb") as data,
        (output / "index.jsonl").open("x") as index_file,
    ):
        for i, stamp, link, raw in paired(source, tail):
            game = ET.fromstring(raw)
            if int(game.find("go").get("type")) != 169:
                if skip_mismatch:
                    totals["mode_mismatch"] += 1
                    continue
                raise ValueError("source mismatch")
            try:
                ids = names(game, link)
            except ValueError:
                totals["identity_mismatch"] += 1
                continue
            if (
                not all(ids)
                or game.find("bye") is not None
                or not any("owari" in e.attrib for e in game)
            ):
                continue
            for name in ids:
                if name not in people:
                    people[name] = (len(people), choose_group(name))
            seats = [people[name][0] for name in ids]
            cohort = "fit" if i < split else "test"
            selected = i >= start and all(people[name][1] == cohort for name in ids)
            # Keep only gameplay elements. Private tiles remain in the local
            # source cache for label reconstruction. Never tokenize this file directly.
            events = [
                x
                for x in game
                if x.tag not in ("un", "go", "taikyoku", "shuffle", "bye")
            ]
            n = sum(x.tag == "init" for x in events)
            if not n:
                continue
            key = data.tell()
            game[:] = events
            game.attrib.clear()
            entry = gzip.compress(ET.tostring(game, encoding="utf-8"), compresslevel=1)
            data.write(len(entry).to_bytes(4, "little"))
            data.write(entry)
            if selected:
                history = [
                    [(k, s) for t, k, s, _ in previous[p] if t < stamp] for p in seats
                ]
                print(json.dumps([cohort, seats, key, history]), file=index_file)
                totals[cohort] += 1
            for s, p in enumerate(seats):
                h = previous[p]
                h.insert(0, (stamp, key, s, n))
                while sum(row[-1] for row in h[1:]) >= window:
                    h.pop()
            totals["games"] += 1
            if totals["games"] % 5000 == 0:
                print(totals, flush=True)
    meta = dict(
        totals,
        tail=tail,
        window=window,
        people=len(people),
        warmup=start,
        test_tail=tail - split,
    )
    (output / "index.json").write_text(json.dumps(meta))
    print(meta)


def read_game(file, key):
    file.seek(key)
    size = int.from_bytes(file.read(4), "little")
    return ET.fromstring(gzip.decompress(file.read(size)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--tail", type=int, default=70000)
    parser.add_argument("--window", type=int, default=32)
    parser.add_argument("--warmup", type=int)
    parser.add_argument("--test-tail", type=int)
    parser.add_argument("--skip-mismatch", action="store_true")
    index(**vars(parser.parse_args()))
