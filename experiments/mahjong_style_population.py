"""Make two disjoint, chronological cohorts for the isolated human style probe."""

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
import gzip
from itertools import islice
import json
from pathlib import Path
from random import Random
import re
from xml.etree import ElementTree as ET

from experiments.mahjong_tenhou_archive import hands, names, public_events
from vlm_rl.envs.mahjong.history import EMPTY, finish_hand


def tail_offset(f, n):
    f.seek(0, 2)
    left = f.tell()
    remaining = n + 1
    while left:
        end = left
        left = max(0, end - 8 * 1024 * 1024)
        f.seek(left)
        chunk = f.read(end - left)
        if end == f.seek(0, 2) and not chunk.endswith(b"\n"):
            raise ValueError("expected newline-terminated paired files")
        count = chunk.count(b"\n")
        if count >= remaining:
            pos = len(chunk)
            for _ in range(remaining):
                pos = chunk.rindex(b"\n", 0, pos)
            return left + pos + 1
        remaining -= count
    return 0


def choose_group(name):
    # Stable across runs. Never include a name or group membership as a feature.
    return "fit" if Random("style-v1:" + name).random() < 0.53 else "test"


def parse(chunk):
    for index, stamp, link, raw in chunk:
        root = ET.fromstring(raw)
        if int(root.find("go").get("type")) != 169:
            raise ValueError(f"unpaired modes at row {index}")
        try:
            ids = names(root, link)
        except ValueError:
            yield None
            continue
        if not all(ids) or root.find("bye") is not None:
            yield None
            continue
        rounds = list(hands(root))
        if not rounds or not any("owari" in e.attrib for e in root):
            yield None
            continue
        rows = []
        for events in rounds:
            rows.append(finish_hand(EMPTY, [m for _, m in public_events(events) if m]))
        yield index, stamp, ids, rows, rounds


def batch(chunk):
    return list(parse(chunk))


def paired(directory, tail):
    with (
        (directory / "log_links.txt").open("rb") as links,
        (directory / "logs.txt").open("rb") as logs,
    ):
        links.seek(tail_offset(links, tail))
        logs.seek(tail_offset(logs, tail))
        last = 0
        for i, (link, raw) in enumerate(zip(links, logs, strict=True)):
            if b"gm-00a9-" not in link:
                continue
            stamp = int(re.search(rb"log=(\d{10})", link)[1]) * 100 + int(link[3:5])
            if stamp < last:
                raise ValueError(f"unordered link at {i}")
            last = stamp
            yield i, stamp, link, raw


def parsed(items, workers):
    with ProcessPoolExecutor(max_workers=workers) as pool:
        while block := list(islice(items, 256)):
            chunks = (block[i : i + 16] for i in range(0, len(block), 16))
            for results in pool.map(batch, chunks):
                yield from results


def build(directory, dest, tail=70000, workers=2):
    dest.mkdir(parents=True, exist_ok=False)
    past = defaultdict(tuple)
    pending = {}
    last = None
    groups = {}
    users = {"fit": set(), "test": set()}
    counts = Counter()
    with (
        gzip.open(dest / "fit.jsonl.gz", "xt", compresslevel=1) as fit,
        gzip.open(dest / "test.jsonl.gz", "xt", compresslevel=1) as test,
    ):
        for record in parsed(paired(directory, tail), workers):
            counts["hanchan"] += 1
            if record is None:
                counts["skipped"] += 1
                continue
            i, stamp, ids, rounds, logs = record
            if stamp != last:
                past.update(pending)
                pending.clear()
                last = stamp
            for name in ids:
                if name not in groups:
                    groups[name] = (choose_group(name), len(groups))
            # Mixed games may update each person's own public profile only.
            # They never enter the supervised examples for either cohort.
            before = [past[name] for name in ids]
            for s, name in enumerate(ids):
                latest = tuple(x[s][0] for x in reversed(rounds) if x[s])
                pending[name] = (latest + before[s])[:128]
            subset = "fit" if i < tail * 9 // 14 else "test"
            if i >= tail * 2 // 7 and all(groups[k][0] == subset for k in ids):
                users[subset].update(ids)
                counts[subset] += 1
                print(
                    json.dumps(
                        dict(
                            probe_only=True,
                            users=[groups[k][1] for k in ids],
                            previous=before,
                            rounds=logs,
                        ),
                        separators=(",", ":"),
                    ),
                    file=fit if subset == "fit" else test,
                )
            if counts["hanchan"] % 5000 == 0:
                print(counts, flush=True)
    assert users["fit"].isdisjoint(users["test"])
    result = dict(
        counts,
        total_people=len(groups),
        **{g + "_people": len(v) for g, v in users.items()},
    )
    (dest / "stats.json").write_text(json.dumps(result, indent=2) + "\n")
    print(result)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("directory", type=Path)
    ap.add_argument("dest", type=Path)
    ap.add_argument("--tail", type=int, default=70000)
    ap.add_argument("--workers", type=int, default=2)
    build(**vars(ap.parse_args()))
