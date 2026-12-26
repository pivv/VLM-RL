"""One retrospective riichi/dama or ukeire contrast per normal match."""

from collections import Counter, defaultdict
from random import Random

from experiments.mahjong_counterfactual import Root, fork_table
from vlm_rl.envs.mahjong import placement
from vlm_rl.envs.mahjong import yaku_distance as yd

# Sampling priorities only. Retain ordinary declarations and dama as controls.
WEIGHTS = {"riichi_quiet": 3, "dama_flat": 3, "riichi": 1, "dama": 1, "width": 2}


def width_pair(table, obs, played, proposal=None):
    """Compare distinct discards tied for minimum shanten, using visible counts."""
    if proposal is not None:
        code = int(proposal[22])
        return (abs(code) - 1, "narrow" if code > 0 else "wide") if code else None
    choices = table.choices
    pos = obs.choices[:, 2] - 1
    row = obs.shape[pos[played]]
    if row[1] or not row[4]:
        return None
    best, gap = None, 0
    for i, choice in enumerate(choices):
        if (
            choice.kind != "discard"
            or not obs.choices[i, 0]
            or choice.tiles[0] // 4 == choices[played].tiles[0] // 4
        ):
            continue
        other = obs.shape[pos[i]]
        # shape.features normalizes types by 10 and copies by 32.
        if other[1] or not other[4] or round(max(row[3], other[3]) * 10) < 2:
            continue
        diff = other[4] - row[4]
        if abs(diff) > gap:
            gap = abs(diff)
            best = (i, "narrow" if diff > 0 else "wide")
    return best


class TacticsReview:
    def __init__(self, seed, budget):
        self.seed = seed
        self.rng = Random(f"wg-tactics:{seed}")
        self.pending = {}
        self.seen = Counter()
        self.pools = defaultdict(list)
        # Allow for collisions with all ordinary pairs and the defense pair.
        self.capacity = budget + 2

    def offer(self, kind, tag, table, obs_id, actions):
        self.seen[kind] += 1
        pool = self.pools[kind]
        index = (
            len(pool)
            if len(pool) < self.capacity
            else self.rng.randrange(self.seen[kind])
        )
        if index >= self.capacity:
            return
        if kind == "width":
            table = fork_table(table)
        root = Root(
            self.seed,
            obs_id,
            "tactics_" + tag,
            actions,
            table,
            self.rng.getrandbits(64),
        )
        if index == len(pool):
            pool.append(root)
        else:
            pool[index] = root

    def observe(self, table, obs, played, *, proposal=None):
        if obs.choices[played, 0] != 1:
            return
        flag, slot = obs.choices[played, 1:3]
        if flag:
            # Same physical tile, including red fives and drawn vs held copies.
            alt = next(
                (
                    i
                    for i, row in enumerate(obs.choices)
                    if row[0] == 1 and row[1] == -flag and row[2] == slot
                ),
                None,
            )
            if alt is None:
                return
            waits = {
                (int(row[yd.WAIT]) - 1) % 34
                for row in obs.outcomes
                if row[yd.PARENT] == played + 1 and row[yd.MODE] == yd.RON
            }
            # One latest decision per seat per hand. A delayed declaration
            # replaces a previous dama decision on the same turn sequence.
            self.pending[table.turn] = fork_table(table), id(obs), (played, alt), waits
        elif pair := width_pair(table, obs, played, proposal):
            alt, tag = pair
            self.offer("width", tag, table, id(obs), (played, alt))

    def settle(self, table):
        winners = {w["seat"] for w in table.result["wins"]}
        for seat, (before, obs_id, actions, waits) in self.pending.items():
            later = table.log[len(before.log) + 1 :]
            if before.choices[actions[0]].kind == "riichi":
                discards = [
                    e["tiles"][0] // 4
                    for e in later
                    if e["seat"] != seat and e["kind"] in ("discard", "riichi")
                ]
                # No inference about whether anyone deliberately defended.
                quiet = (
                    seat not in winners
                    and waits
                    and discards
                    and waits.isdisjoint(discards)
                )
                kind = "riichi_quiet" if quiet else "riichi"
            else:
                unchanged = all(
                    e["kind"] in ("ron", "tsumo")
                    or (e["kind"] == "discard" and e["tsumogiri"])
                    for e in later
                    if e["seat"] == seat
                )
                initial = (before.dealer - before.round) % 4
                flat = placement.index(
                    before.scores(), seat, initial
                ) == placement.index(table.scores(), seat, initial)
                kind = "dama_flat" if seat in winners and unchanged and flat else "dama"
            self.offer(kind, kind, before, obs_id, actions)
        self.pending.clear()

    def extra(self, used, counts, *, split=False):
        counts["tactics.matches"] += 1
        available = {}
        for key, pool in self.pools.items():
            counts["tactics.candidates." + key] += self.seen[key]
            if free := [r for r in pool if r.obs_id not in used]:
                available[key] = free
        if not available:
            counts["tactics.skipped"] += 1
            return []
        # Reserve riichi/dama separately so frequent width decisions never
        # displace the same-physical-tile comparison. At most one of each.
        chosen = []
        if split and "width" in available:
            chosen.append(self.rng.choice(available.pop("width")))
            counts["tactics.width_added"] += 1
        if available:
            key = self.rng.choices(
                list(available), weights=[WEIGHTS[k] for k in available]
            )[0]
            chosen.append(self.rng.choice(available[key]))
            if split:
                counts["tactics.declaration_added"] += 1
        counts["tactics.covered"] += 1
        counts["tactics.added"] += len(chosen)
        return chosen


def record_result(root, pair, counts):
    """Report paired evidence in a consistent direction regardless of PPO's move."""
    tag = root.kind.removeprefix("tactics_")
    if tag in ("wide", "narrow"):
        first, second = "wide", "narrow"
    else:
        first, second = "riichi", "dama"
    sign = -1 if tag.startswith(first) else 1
    result = first if sign * pair.gap > 0 else second if pair.gap else "tie"
    counts[f"tactics.outcome.{tag}.{result}"] += 1
    if pair.gap and all(g * pair.gap > 0 for g in pair.trial_gaps):
        counts[f"tactics.consistent.{tag}.{result}"] += 1
