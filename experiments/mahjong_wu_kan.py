"""Main-game kan settlements and PRISM coverage, using CPU lane reports only."""

from collections import Counter, defaultdict
from dataclasses import dataclass, field

# Indices 0..4 count revealed kan indicators at the decision.
VS_RIICHI, STACKED = 5, 6


def _bins():
    return [0] * (STACKED + 1)


def _stacked(row, opened):
    # Each indicator face maps to one distinct dora face, including honors.
    return len({tile // 4 for tile in row[12 : 13 + opened]}) <= opened


def _observe(bins, table):
    # Read the public column before the decision, including delayed indicators.
    row = table._row
    opened = row[11] - 1
    bins[opened] += 1
    if opened and _stacked(row, opened):
        bins[STACKED] += 1
    if opened >= 2 and any(
        row[57 + 28 * seat] & 4 for seat in range(4) if seat != table.turn
    ):
        bins[VS_RIICHI] += 1


@dataclass
class Hand:
    decisions: list[int] = field(default_factory=_bins)
    roots: list[int] = field(default_factory=_bins)
    kans: int = 0
    opened: int = 0
    stacked: bool = False
    wins: int = 0
    points: int = 0
    loss: int | None = None

    def record(self, c, name, choices, roots):
        prefix = f"kan.{name}."
        c[prefix + "hands"] += 1
        c[prefix + "wins"] += self.wins
        c[prefix + "points"] += self.points
        if self.loss is not None:
            c[prefix + "dealt"] += 1
            c[prefix + "paid"] += self.loss
        c[prefix + "choices"] += choices
        c[prefix + "eligible"] += int(choices > 0)
        c[prefix + "roots"] += roots
        c[prefix + "covered"] += int(roots > 0)


class Study:
    """Keep only counts until the last paired wave finishes. No policy inputs."""

    def __init__(self):
        self.live = defaultdict(Hand)
        self.finished = {}

    def decision(self, seed, table):
        _observe(self.live[seed].decisions, table)

    def settle(self, seed, table, tracked):
        hand = self.live.pop(seed, None) or Hand()
        # The output row contains the NEXT round and honba. Lane retains the
        # original pair throughout settlement, matching each immutable root.
        self.finished[seed, table.round, table.honba] = hand
        row = table._row
        hand.kans = row[10]
        hand.opened = row[11] - 1
        hand.stacked = hand.opened > 0 and _stacked(row, hand.opened)
        wins = table.result["wins"]
        if hand.kans and (
            table.result["draw"] == "ron3" or (wins and "from" in wins[0])
        ):
            # The engine increments kans before offering chankan. Inspect the
            # source action since a yakuman can suppress the chankan yaku.
            source = next(
                (e["kind"] for e in reversed(table.log) if e["kind"] != "ron"), None
            )
            if source in ("chakan", "ankan"):
                hand.kans -= 1
        for win in wins:
            if win["seat"] in tracked:
                hand.wins += 1
                hand.points += win["hand_points"]
        if wins and (payer := wins[0].get("from")) in tracked:
            hand.loss = sum(win["payments"][payer] for win in wins)

    def report(self, roots):
        # All retained roots have now executed. Count each once regardless of
        # the number of actions, wall trials or subsequent rollout decisions.
        for root in roots:
            t = root.table
            hand = self.finished[root.seed, t.round, t.honba]
            _observe(hand.roots, t)
        counts = Counter()
        for hand in self.finished.values():
            counts["kan.hands"] += 1
            counts[f"kan.open.{hand.opened}"] += 1
            k = hand.kans
            d, r = hand.decisions, hand.roots
            # Require all k indicators for exact strata. For 2+ count every
            # choice after the second reveal, including before a later third.
            hand.record(counts, k, d[k], r[k])
            if k >= 2:
                hand.record(counts, "multi", sum(d[2:5]), sum(r[2:5]))
            if d[VS_RIICHI]:
                hand.record(counts, "riichi", d[VS_RIICHI], r[VS_RIICHI])
            if hand.stacked:
                hand.record(counts, "stacked", d[STACKED], r[STACKED])
        return counts
