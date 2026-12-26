"""Device-owned selection for retrospective WU PRISM roots.

Python retains only a mapping back to rollout objects for accepted handles.
The four MT states, stratified reservoirs, settlement tests, collisions and
selection all live alongside the resident tables. CPU runs the same kernels
for verification against the original samplers.
"""

from collections import Counter, defaultdict

import numpy as np

from experiments import mahjong_counterfactual as cf
from experiments.mahjong_rare import FAMILY, FLAT
from experiments.mahjong_yaku_review import GOALS
from vlm_rl.envs.mahjong import latency, wu_review
from vlm_rl.envs.mahjong.wu_resident import run, upload, zeros

DEFENSE = ("drop", "ron", "push", "fold", "q", "ron_error", "sacrifice")
TACTICS = ("riichi_quiet", "dama_flat", "riichi", "dama", "width")
CHANGES = (
    "revive",
    "enable",
    "overtake",
    "widen",
    "yaku",
    "break_dead",
    "break_no_win",
)
RARE = tuple(FAMILY)
NAMES = (
    tuple("defense_" + x for x in DEFENSE)
    + tuple("tactics_" + x for x in (*TACTICS[:-1], "wide"))
    + tuple("change_" + x for x in CHANGES)
    + tuple("rare_" + x for x in RARE)
    + ("tactics_narrow",)
)
assert len(NAMES) == 44 and len(GOALS) == 7 and len(RARE) == 24


class Specialty:
    def __init__(
        self, reservoir, flow, defense, tactics, changes, rare, split, focus, utility
    ):
        self.pool = pool = reservoir.pool
        self.n = len(flow.keys)
        self.budget = reservoir.budget
        self.utility = utility
        self.split = split
        self.defense, self.tactics, self.changes, self.rare = map(
            bool, (defense, tactics, changes, rare)
        )
        rng = np.zeros((self.n, 4, 766), np.uint32)
        config = np.zeros(8 + self.n, np.int32)
        config[0] = sum(
            1 << i
            for i, x in enumerate(
                (defense, tactics, rare, changes, split, focus is not None)
            )
            if x
        )
        for j, name in enumerate(GOALS):
            if focus and name in focus:
                config[1 + j] = 29 if focus[name] == "weak" else 36
        for i, (seed, _) in enumerate(flow.keys):
            for j, samplers in enumerate((defense, tactics, changes, rare)):
                if samplers:
                    rng[i, j, 136:761] = samplers[seed].rng.getstate()[1]
            if changes:
                config[8 + i] = changes[seed].mix_common
        self.streams = upload(pool, rng.view(np.int32))
        self.config = upload(pool, config)
        self.state = zeros(pool, self.n, 1024)
        self.bank = zeros(pool, self.n, 20, self.budget + 6, 6)
        self.capacity = 16
        self.pools = zeros(pool, self.capacity, self.n, 24, self.budget + 6, 6)
        self.hands = Counter()
        self.references = defaultdict(dict)

    def step(
        self,
        specs,
        reviews,
        picks,
        choices,
        outcomes,
        shape,
        labels,
        best,
        *,
        risk,
        actions,
    ):
        pool = self.pool
        keep = zeros(pool, len(specs), 1)
        run(
            pool,
            "wu_special_step",
            len(specs),
            specs,
            reviews,
            picks,
            choices,
            outcomes,
            shape,
            risk if risk is not None else specs,
            labels if labels is not None else specs,
            actions,
            best if best is not None else specs,
            self.state,
            self.bank,
            self.pools,
            self.streams,
            self.config,
            keep,
            self.n,
            self.budget,
            self.capacity,
            choices.shape[1],
            outcomes.shape[1],
            int(best is not None and risk is not None) + 2 * int(labels is not None),
        )
        timer = latency.current()
        if timer and timer.phase:
            timer.native["special_rows"] += len(specs)
        return keep

    def remember(self, seed, table, obs):
        # In deferred mode the table already holds an immutable device snapshot.
        self.references[seed][table._row[38]] = (id(obs), cf.fork_table(table))

    @latency.timed("schedule")
    def close(self, flow, delta, pending, finished):
        n = len(pending)
        total = n + len(finished)
        ids = flow.edges[:total]
        slots = flow.slots[ids].int()
        flat = (
            (delta.abs() <= FLAT * (max(self.utility) - min(self.utility))).int()
            if delta is not None
            else slots.new_zeros((n, 4))
        )
        out = zeros(self.pool, max(1, len(finished)), 128)
        run(
            self.pool,
            "wu_special_close",
            total,
            slots if self.pool.cuda else slots.numpy(),
            flat if self.pool.cuda else flat.numpy(),
            self.state,
            self.bank,
            self.pools,
            self.streams,
            self.config,
            out,
            self.n,
            self.budget,
            self.capacity,
            n,
        )
        for table in pending:
            self.hands[table.slot // 2] += 1
        if pending and max(self.hands.values()) >= self.capacity:
            grown = zeros(self.pool, self.capacity * 2, *self.pools.shape[1:])
            grown[: self.capacity] = self.pools
            self.pools = grown
            self.capacity *= 2
        timer = latency.current()
        if timer and timer.phase:
            timer.native["special_settlements"] += total
            timer.native["special_matches"] += len(finished)
        if not finished:
            return None
        return wu_review.stage_report(out) if self.pool.cuda else (None, out)

    def bind(self, seed, selector, report, counts):
        if report[98]:
            raise RuntimeError(f"WU retrospective reservoir failed ({report[98]})")
        refs = self.references.pop(seed, {})
        base = [r for _, r in selector.saved] + selector.finals

        def roots(row):
            v, k, a, b, lo, hi = map(int, row)
            if not v:
                return []
            oid, table = refs[v]
            nonce = (lo & 0xFFFFFFFF) | ((hi & 0xFFFFFFFF) << 32)
            return [cf.Root(seed, oid, NAMES[k], (a, b), table, nonce)]

        threats, folds, width, declaration, rare = map(roots, report[:30].reshape(5, 6))
        seen = report[30:73]
        if self.defense:
            counts["defense.matches"] += 1
            counts["defense.added" if threats else "defense.skipped"] += 1
            for j, name in enumerate(DEFENSE):
                if seen[j] or (self.split and name == "sacrifice"):
                    counts["defense.candidates." + name] += int(seen[j])
            if self.split:
                counts["defense.covered"] += int(bool(threats or folds))
                if folds:
                    counts["defense.sacrifice_added"] += 1
        extra = width + declaration
        if self.tactics:
            counts["tactics.matches"] += 1
            for j, name in enumerate(TACTICS, 7):
                if seen[j]:
                    counts["tactics.candidates." + name] += int(seen[j])
            counts["tactics.covered" if extra else "tactics.skipped"] += 1
            if extra:
                counts["tactics.added"] += len(extra)
            if width:
                counts["tactics.width_added"] += 1
                if self.changes:
                    for j, name in enumerate(CHANGES, 12):
                        if seen[j]:
                            counts["change.candidates." + name] += int(seen[j])
                    if width[0].kind.startswith("change_"):
                        counts["change.selected." + width[0].kind[7:]] += 1
            if self.split and declaration:
                counts["tactics.declaration_added"] += 1
        if self.rare:
            counts["rare.matches"] += 1
            if report[97]:
                counts["rare.double_ron_hands"] += int(report[97])
            for j, name in enumerate(RARE, 19):
                if seen[j]:
                    counts["rare.candidates." + name] += int(seen[j])
                    counts["rare.hands." + name] += int(report[73 + j - 19])
            counts["rare.added" if rare else "rare.skipped"] += 1
            if rare:
                counts["rare.group." + FAMILY[rare[0].kind[5:]]] += 1
        return base, threats, folds, extra, rare
