"""WQ PRISM. Replace a width comparison, never a defense or declaration pair."""

from collections import Counter, defaultdict
from copy import deepcopy
from random import Random

import numpy as np
import torch

from experiments.mahjong_counterfactual import Root
from vlm_rl.envs.mahjong import extra_routes as er
from vlm_rl.envs.mahjong import overtake, placement
from vlm_rl.envs.mahjong import yaku_distance as yd
from vlm_rl.envs.mahjong.shape import distance

TRACK = slice(er.FAMILIES.index("ittsu"), er.FAMILIES.index("sanshoku_doukou") + 1)


def approaches(hand, packed, winds, left, useful):
    """One lookup for all 34 possible draws for this candidate.

    Compare two non-saturated structural distances. A draw can help both
    routes without the best follow-up discards necessarily coinciding.
    """
    matrix = er.routes(hand, packed, *winds)[:, TRACK]
    start = matrix[34]
    live = np.asarray(left)[:, None]
    reduce = (matrix[:34] >= 0) & (matrix[:34] < start) & (start > 0) & (start < 7)
    also = np.asarray([useful >> i & 1 for i in range(34)])[:, None]
    return (reduce * live).sum(0), (reduce * live * also).sum(0)


def switches(view, obs, played, proposal=None):
    """Contrast discarding the current draw with keeping it via a legal switch.

    Every comparison contains the observed action. Never force a later draw
    or change whether the player declares riichi between the two branches.
    """
    if proposal is not None:
        # Preserve the reference enumeration order for the seeded reservoir.
        flags = tuple(map(int, proposal[27:32]))
        if any(flags):
            for i in range(len(view.choices)):
                for name, mask in zip(
                    ("revive", "enable", "overtake", "widen", "yaku"),
                    flags,
                    strict=True,
                ):
                    if mask & (1 << i):
                        yield name, i
        return
    me = view.seats[view.seat]
    if not view.drawn or me.reached or view.choices[played].kind != "discard":
        return
    draw = view.hand[-1]
    indices = {
        i: c.tiles[0]
        for i, c in enumerate(view.choices)
        if c.kind == "discard" and obs.choices[i, 0]
    }
    keep = next((i for i, t in indices.items() if t == draw), None)
    if keep is None or played not in indices:
        return
    rows = obs.outcomes
    by_action = {int(r[yd.PARENT]) - 1: r for r in rows}
    original = by_action[keep]
    s = original[yd.SHANTEN]
    # A different shanten is already covered by the standard selector.
    if s > 2:
        return
    others = [
        i
        for i, t in indices.items()
        if t // 4 != draw // 4
        and (played == keep or i == played)
        and by_action[i][yd.SHANTEN] == s
    ]
    if not others:
        return
    if s == 0:
        state = torch.tensor(obs.state[None], dtype=torch.float32)
        need, chasing = overtake.requirements(placement.overtake_thresholds(state))
        need, chasing = need[0].numpy(), chasing[0].numpy()

        def quote(i):
            amounts = np.zeros(3)
            for r in rows[rows[:, yd.PARENT] == i + 1]:
                if r[yd.MODE] not in (yd.RON, yd.TSUMO) or not r[yd.UNSEEN]:
                    continue
                col = 2 if r[yd.MODE] == yd.TSUMO else 0
                amounts[col] = max(amounts[col], 100 * int(r[yd.POINTS]))
            amounts[1] = amounts[0]
            return amounts.any(), chasing & ((amounts >= need) & (amounts > 0)).any(1)

        legal, cross = quote(keep)
        for alt in others:
            can_win, targets = quote(alt)
            if can_win and not legal:
                yield ("revive" if not original[yd.IMPROVING + 1] else "enable"), alt
            elif legal and (targets & ~cross).any():
                yield "overtake", alt
            elif (
                can_win
                and by_action[alt][yd.IMPROVING + 1] > original[yd.IMPROVING + 1]
            ):
                yield "widen", alt
        return

    # Shape-preserving changes that retain a near yaku but change how many
    # unseen copies can advance it. Never sum han from incompatible routes.
    cols = slice(yd.MORE_YAKU + TRACK.start, yd.MORE_YAKU + TRACK.stop)
    near = (original[cols] >= 1) & (original[cols] <= 2)
    paths = {}
    for alt in others:
        row = by_action[alt]
        if row[yd.IMPROVING + 1] > original[yd.IMPROVING + 1]:
            yield "widen", alt
        tied = near & (original[cols] == row[cols])
        if not tied.any():
            continue
        for i in (keep, alt):
            if i not in paths:
                melds = er.pack_melds([(k, t) for k, _, _, t in me.melds])
                winds = ((view.seat - view.dealer) % 4, view.round_index // 4)
                left = (4 - 4 * obs.state[54:88]).astype(int)
                h = list(yd._counts(view.hand))
                h[indices[i] // 4] -= 1
                paths[i] = approaches(tuple(h), melds, winds, left, distance(h)[1])[0]
        if (tied & (paths[keep] != paths[alt])).any():
            yield "yaku", alt


def break_pair(table, obs, played, proposal=None):
    """Non-riichi discard comparison. Keep a dead/no-yaku wait vs return to iishanten."""
    if proposal is not None:
        keep, alt, kind = map(int, proposal[24:27])
        return (
            (("break_dead" if kind == 1 else "break_no_win"), (keep, alt))
            if kind
            else None
        )
    if table.choices[played].kind != "discard" or not obs.shape[:, 2].any():
        return None
    candidates = [
        i
        for i, c in enumerate(table.choices)
        if c.kind == "discard" and obs.choices[i, 0]
    ]
    rows = obs.outcomes
    ready = []
    broken = []
    for i in candidates:
        r = rows[rows[:, yd.PARENT] == i + 1]
        if not len(r) or not r[0, yd.KNOWN]:
            continue
        if (
            r[0, yd.SHANTEN] == 0
            and not (
                ((r[:, yd.MODE] == yd.RON) | (r[:, yd.MODE] == yd.TSUMO))
                & (r[:, yd.UNSEEN] > 0)
            ).any()
        ):
            ready.append(
                (i, "break_dead" if not r[0, yd.IMPROVING + 1] else "break_no_win")
            )
        if r[0, yd.SHANTEN] == 1 and r[0, yd.IMPROVING + 1] > 0:
            broken.append((i, r[0, yd.IMPROVING + 1]))
    if ready and broken:
        keep, tag = next((a for a in ready if a[0] == played), ready[0])
        alt = max(broken, key=lambda a: (a[0] == played, a[1]))[0]
        if played in (keep, alt):
            return tag, (keep, alt)
    return None


class ChangeReview:
    """Use an independent RNG. Sample one alternative per reason per decision."""

    def __init__(self, seed, *, break_ready=False):
        self.break_ready = break_ready
        self.seed = seed
        self.rng = Random(f"wq-change:{seed}")
        self.mix_common = self.rng.random() < 0.5
        self.seen = Counter()
        self.pools = defaultdict(list)

    def observe(self, table, obs, played, *, proposal=None):
        if obs.choices[played, 0] != 1:
            return
        if self.break_ready and (pair := break_pair(table, obs, played, proposal)):
            name, actions = pair
            pool = self.pools[name]
            self.seen[name] += 1
            i = len(pool) if len(pool) < 3 else self.rng.randrange(self.seen[name])
            if i < 3:
                root = Root(
                    self.seed,
                    id(obs),
                    "change_" + name,
                    actions,
                    deepcopy(table),
                    self.rng.getrandbits(64),
                )
                if i == len(pool):
                    pool.append(root)
                else:
                    pool[i] = root
        # Don't screen out rare rescues and rank changes. Both require a
        # ready shape after the actual discard.
        if not self.mix_common and obs.shape[obs.choices[played, 2] - 1, 0] != 0:
            return
        options = defaultdict(list)
        view = table.observation
        for reason, alt in switches(view, obs, played, proposal):
            if not self.mix_common and reason in ("widen", "yaku"):
                continue
            options[reason].append(alt)
        if not options:
            return
        keep = (
            int(proposal[23])
            if proposal is not None
            else next(
                i
                for i, c in enumerate(view.choices)
                if c.kind == "discard" and c.tiles[0] == view.hand[-1]
            )
        )
        snapshot = None
        for reason, alts in options.items():
            pool = self.pools[reason]
            self.seen[reason] += 1
            index = (
                len(pool) if len(pool) < 3 else self.rng.randrange(self.seen[reason])
            )
            if index >= 3:
                continue
            if snapshot is None:
                snapshot = deepcopy(table)
            # Fixed direction, gap = switch minus keep, irrespective of who
            # played which. PRISM scores both arms under the same pi_old.
            root = Root(
                self.seed,
                id(obs),
                "change_" + reason,
                (keep, self.rng.choice(alts)),
                snapshot,
                self.rng.getrandbits(64),
            )
            if index == len(pool):
                pool.append(root)
            else:
                pool[index] = root

    def replace_width(self, original, used, counts):
        if original.kind not in ("tactics_wide", "tactics_narrow"):
            return original
        for name, n in self.seen.items():
            counts["change.candidates." + name] += n
        # Only a previously budgeted ordinary width comparison is replaceable.
        # Do not steal a root already committed to any other family.
        for group in (
            ("revive", "enable", "overtake", "break_dead", "break_no_win"),
            ("yaku", "widen"),
        ):
            eligible = {
                k: [r for r in self.pools.get(k, ()) if r.obs_id not in used]
                for k in group
            }
            keys = [k for k in group if eligible[k]]
            if keys:
                key = self.rng.choice(keys)
                counts["change.selected." + key] += 1
                return self.rng.choice(eligible[key])
        return original
