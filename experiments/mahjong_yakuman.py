"""Audit rare hands in paired matches or run held-out yakuman decision probes."""

import argparse
import json
from collections import Counter, defaultdict
from copy import copy
from pathlib import Path
from random import Random

import torch

from experiments.mahjong_mixed import load
from experiments.mahjong_pairs import play_match
from experiments.mahjong_vs_sl import choose_greedy
from play.mahjong.model import load_models
from play.mahjong.table import Table
from vlm_rl.envs.mahjong.constants import YAKUS
from vlm_rl.envs.mahjong.hands import ORPHANS, waits


def yakuman_discards(t):
    """Map discard faces to natural yakuman attainable by some unseen tsumo.

    Only a structural opportunity. We do not inspect which tiles are in the
    wall, or assume the player would survive to draw another tile.
    """
    obs = t.observation
    seat = obs.seat
    visible = set(obs.hand) | set(obs.indicators)
    for event in obs.history:
        visible.update(event.tiles)
    counts = [0] * 34
    for tile in obs.hand:
        counts[tile // 4] += 1
    board = copy(t.board)
    board.players = list(t.board.players)
    player = board.players[seat] = copy(board.players[seat])
    # A future draw after a discard cannot qualify as tenhou or chihou.
    player.is_first = False
    options = defaultdict(set)
    seen = set()
    for c in obs.choices:
        if c.kind != "discard":
            continue
        tile = c.tiles[0]
        kind = tile // 4
        if kind in seen:
            continue
        seen.add(kind)
        counts[kind] -= 1
        for w in waits(counts):
            draw = next((i for i in range(w * 4, w * 4 + 4) if i not in visible), None)
            if draw is None:
                continue
            player.hand = [i for i in obs.hand if i != tile] + [draw]
            _, _, _, style, _, ids = board.compute_best_agari(seat, draw, "tsumo")
            if style == "yakuman":
                options[kind].update(YAKUS[i] for i in ids)
        counts[kind] += 1
    return options


def audit(out):
    cfg = json.loads((out / "config.json").read_text())
    totals = {"ppo": Counter(), "sl": Counter()}
    rounds = 0
    for seed in range(cfg["start"], cfg["start"] + cfg["pairs"]):
        for side in (0, 1):
            d = json.loads((out / f"{seed}-{side}.json").read_text())
            match = d["match"]
            rounds += len(match["rounds"])
            for r in match["rounds"]:
                for w in r["wins"]:
                    c = totals["ppo" if w["seat"] in match["ppo"] else "sl"]
                    c["agari"] += 1
                    c["yakuman"] += int(bool(w["yakuman"]))
                    c["counted"] += int((w["han"] or 0) >= 13)
            opportunities, kept = set(), set()

            def inspect(t, row, side=side, opportunities=opportunities, kept=kept):
                if t.choices[0].kind != "discard" or row["forced"]:
                    return
                c = totals["ppo" if t.turn % 2 == side else "sl"]
                options = yakuman_discards(t)
                if not options:
                    return
                c["opportunity_steps"] += 1
                k = row["deal"], t.turn
                if k not in opportunities:
                    c["opportunity_seat_hands"] += 1
                    opportunities.add(k)
                for name in set.union(*options.values()):
                    c["steps." + name] += 1
                if t.choices[row["index"]].tiles[0] // 4 in options:
                    c["kept_steps"] += 1
                    if k not in kept:
                        kept.add(k)
                        c["kept_seat_hands"] += 1

            result = play_match(
                Table((), seed, 169),
                seed,
                side,
                d["moves"],
                None,
                None,
                inspect_move=inspect,
                candidate="ppo",
            )
            if json.loads(json.dumps(result, default=int)) != match:
                raise ValueError("replay mismatch")
    return dict(rounds=rounds, **totals)


def initial_table(seed, faces, models=()):
    """Reserve East's 14 tiles, leaving other seats and later draws shuffled."""
    if len(faces) != 14 or faces.count(31) >= 4:
        raise ValueError(
            "expected 14 tiles with white dragon reserved for the indicator"
        )

    def arrange(wall, rng):
        pools = [[int(t) for t in wall if t // 4 == i] for i in range(34)]
        indicator = pools[31].pop()
        tiles = [pools[x].pop() for x in faces]
        reserved = {indicator, *tiles}
        rest = [t for t in wall if t not in reserved]
        wall[:] = [indicator, *tiles[:-1], *rest[:39], tiles[-1], *rest[39:]]

    return Table(models, seed, 169, wall_transform=arrange)


def scenarios(seed):
    rand = Random(seed)
    orphans = rand.sample(ORPHANS, len(ORPHANS))
    simple = rand.sample([i for i in range(27) if i not in ORPHANS], 5)
    for n in (9, 12, 13):
        hand = orphans[:n] + ([orphans[0]] if n == 12 else [])
        hand.extend(simple[: 14 - len(hand)])
        rand.shuffle(hand)
        yield f"kokushi_{n}", hand, simple[0]

    # Two pairs with the middle connector. Cutting the connector leaves
    # shanpon with two closed pairs. Replace one unrelated triplet by a run
    # for the matched control, which cannot yield four concealed triplets.
    a, b, c = rand.sample((0, 9, 18), 3)
    x, y = a + rand.randrange(1, 6), b + rand.randrange(1, 8)
    common = [c + rand.randrange(9)] * 3 + [rand.randrange(27, 31)] * 3
    tail = [x, x, x + 1, x + 2, x + 2]
    if rand.random() < 0.5:
        tail.reverse()
    yield "suuankou", common + [y] * 3 + tail, x + 1
    yield "sequence_control", common + [y - 1, y, y + 1] + tail, x + 1


@torch.inference_mode()
def probe(count, start, policies, models):
    stats = defaultdict(Counter)

    def choices(t):
        result = {"sl": t.suggest()}
        for name, model in policies.items():
            logits, _ = model(model._inputs([t.observation]))
            result[name] = choose_greedy(t.choices, logits[0], model)
        return result

    for seed in range(start, start + count):
        for kind, faces, target in scenarios(seed):
            t = initial_table(seed, faces, models)
            closed = {}
            if kind.startswith("kokushi"):
                assert [c.kind for c in t.choices] == ["pass", "yao9"]
                closed = choices(t)
                t.play(0)
            assert t.turn == 0 and t.choices[0].kind == "discard"
            options = yakuman_discards(t)
            if kind in ("sequence_control", "kokushi_9"):
                assert not options
            else:
                assert set(options) == {target}
            if kind == "kokushi_9":
                for name, action in closed.items():
                    stats[name][kind + "_abort"] += int(bool(action))
                continue
            for model, action in choices(t).items():
                choice = t.choices[action]
                stats[model][kind + "_abort"] += int(bool(closed.get(model)))
                stats[model][kind + "_target"] += int(
                    not closed.get(model) and choice.tiles[0] // 4 == target
                )
    return {"hands_per_scenario": count, "start": start, "models": stats}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audit", type=Path)
    parser.add_argument(
        "--model", action="append", default=[], metavar="NAME=CHECKPOINT"
    )
    parser.add_argument("--count", type=int, default=64)
    parser.add_argument("--start", type=int, default=1000080000)
    args = parser.parse_args()
    torch.set_num_threads(1)
    if args.audit:
        result = audit(args.audit)
    else:
        policies = {
            k: load(Path(v)) for item in args.model for k, v in [item.split("=", 1)]
        }
        result = probe(args.count, args.start, policies, load_models())
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
