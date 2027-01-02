"""Device-owned selection for retrospective WU PRISM roots.

Python retains only a mapping back to rollout objects for accepted handles.
The four MT states, stratified reservoirs, settlement tests, collisions and
selection all live alongside the resident tables. CPU runs the same kernels
for verification against the original samplers.
"""

import os
from collections import Counter, defaultdict

import numpy as np

from experiments import mahjong_counterfactual as cf
from experiments import mahjong_wu_push_fold as response
from experiments.mahjong_rare import FAMILY, FLAT, RARE_YAKU
from experiments.mahjong_wu_standings import KINDS, Commitment, Standing, cases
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
# Keep native indices through Pao fixed, including the predictor route offsets.
RARE_EXTRA = ("yakuman_deal_in", "yao9_10plus", *RARE_YAKU)
REPORT_WIDTH = 158 + 2 * len(RARE_EXTRA)
RARE = tuple(k for k in FAMILY if k not in RARE_EXTRA) + RARE_EXTRA
NAMES = (
    tuple("defense_" + x for x in DEFENSE)
    + tuple("tactics_" + x for x in (*TACTICS[:-1], "wide"))
    + tuple("change_" + x for x in CHANGES)
    + tuple("rare_" + x for x in RARE)
    + ("tactics_narrow",)
)
assert len(NAMES) == 57 and len(GOALS) == 7 and RARE[24] == "pao"


READINGS = (
    "ready_low",
    "ready_high",
    "ron_low",
    "ron_high",
    "call_low",
    "call_high",
    "price_low",
    "yaku_low",
)
NAMES += tuple(
    prefix + kind for prefix in ("prediction_", "control_") for kind in READINGS
)


# Order matches wu_special::Guard. New types come after the control bank.
GUARDS = (
    "no_safe_near",
    "no_safe_far",
    "confirmed",
    "clean_push",
    "inversion",
    "price_miss",
    "low",
    "high",
    "single_wait",
    "multi_wait",
    "silent",
    "open",
    "south4",
    "tanyao",
    "yakuhai",
    "pairs",
    "outside",
    "sequence",
    "flush",
    "yakuman",
)
NAMES += tuple("defense_mix_" + name for name in GUARDS) + ("wait_switch",) + KINDS


def enabled():
    return all(
        os.getenv(name, "1") != "0"
        for name in ("WU_PREDICTION_PRISM", "WU_SPECIAL_PRISM", "WU_NATIVE_PRISM")
    )


def readings(p, players):
    """Detached seat forecasts for the GPU sampler only, prior to the response."""
    import torch

    from vlm_rl.envs.mahjong import discard_calls

    calls = discard_calls.probabilities(p[..., -discard_calls.SIZE :].float()).sum(-1)
    prices = torch.nn.functional.softplus(p[..., 49:63].float()) * 8000
    yaku = players.conditional()[..., 1:8]
    if players.yaku_mask is not None:
        yaku = yaku.masked_fill(~players.yaku_mask[..., 1:8], -1)
    return torch.cat(
        (
            p[..., 0].float().sigmoid(),
            calls,
            prices.flatten(1),
            yaku.float().flatten(1),
        ),
        1,
    ).detach()


class Specialty:
    def __init__(
        self,
        reservoir,
        flow,
        defense,
        tactics,
        changes,
        rare,
        split,
        focus,
        utility,
        *,
        prediction=True,
        coverage=False,
        compare_waits=False,
        standings=False,
        push_fold=False,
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
        rate = float(os.getenv("WU_PREDICTION_PRISM_RATE", "0.5"))
        self.prediction = bool(
            rate > 0 and prediction and self.defense and focus is not None and enabled()
        )
        self.coverage = bool(coverage and self.defense)
        self.compare_waits = bool(compare_waits and self.tactics)
        self.standings = bool(standings and self.defense)
        self.push_fold = bool(push_fold and split and self.defense)
        self.placements = {}
        self.waits = {}
        self.guards = {}
        self.nominations = {}
        self.pao_rate = next(iter(rare.values())).pao_rate if rare else 0
        config = np.zeros(10 + 2 * self.n, np.int32)
        config[-2] = round(rate * (1 << 24))
        config[-1] = round(self.pao_rate * (1 << 24))
        config[0] = sum(
            1 << i
            for i, x in enumerate(
                (defense, tactics, rare, changes, split, focus is not None)
            )
            if x
        )
        config[0] |= 64 * int(self.prediction) | 128 * int(self.coverage)
        config[0] |= 256 * int(self.compare_waits) | 512 * int(self.standings)
        config[0] |= 1024 * int(self.push_fold)
        for j, name in enumerate(GOALS):
            if focus and name in focus:
                config[1 + j] = 29 if focus[name] == "weak" else 36
        for i, (seed, _) in enumerate(flow.keys):
            config[8 + self.n + i] = (seed ^ (seed >> 32)) & 0x7FFFFFFF
            for j, samplers in enumerate((defense, tactics, changes, rare)):
                if samplers:
                    rng[i, j, 136:761] = samplers[seed].rng.getstate()[1]
            if changes:
                config[8 + i] = changes[seed].mix_common
        self.streams = upload(pool, rng.view(np.int32))
        self.config = upload(pool, config)
        self.state = zeros(pool, self.n, 3072)
        self.bank = zeros(pool, self.n, 20, self.budget + 6, 6)
        self.capacity = 16
        self.pools = zeros(pool, self.capacity, self.n, len(RARE), self.budget + 6, 6)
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
        prediction=None,
        ron_families=None,
        safety=None,
        candidates=None,
        situation=None,
        *,
        risk,
        actions,
    ):
        if prediction is not None and prediction.shape != (len(specs), 80):
            raise ValueError("invalid PRISM prediction layout")
        if ron_families is not None and ron_families.shape != (len(specs), 3, 14):
            raise ValueError("invalid PRISM ron family layout")
        if self.pao_rate and (situation is None or situation.shape != (len(specs), 98)):
            raise ValueError("missing public PRISM liability quotes")
        if self.push_fold and (
            safety is None
            or safety.shape != (len(specs), 14, 3)
            or candidates is None
            or candidates.shape != (*choices.shape[:2], 57)
        ):
            raise ValueError("invalid PRISM push/fold layout")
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
            prediction if prediction is not None else specs,
            ron_families if ron_families is not None else specs,
            safety if self.push_fold else specs,
            candidates if self.push_fold else specs,
            situation if self.pao_rate else specs,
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
            int(best is not None and risk is not None)
            + 2 * int(labels is not None)
            + 4 * int(prediction is not None)
            + 8 * int(ron_families is not None),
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
        out = zeros(self.pool, max(1, len(finished)), REPORT_WIDTH)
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

    def bind(self, seed, selector, report, counts, *, expected=None):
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
        if self.push_fold:
            response.bind(folds, report[144:154], counts)
        if expected is not None:
            # The reference samplers cover legacy slots before the native
            # rank/riichi lottery. Verify all of those, including wall nonces.
            def signature(groups):
                return [
                    [(r.obs_id, r.kind, r.actions, r.nonce) for r in group]
                    for group in groups
                ]

            actual = signature((base, threats, folds, width + declaration, rare))
            if signature(expected) != actual:
                raise ValueError(
                    f"special PRISM selection mismatch seed {seed}: {signature(expected)} vs {actual}"
                )
        if self.prediction:
            counts["prediction_prism.matches"] += 1
            counts["prediction_prism.admitted"] += int(report[105])
            counts["prediction_prism.controls_requested"] += int(report[106])
            if candidate := roots(report[99:105]):
                counts["prediction_prism.nominated"] += 1
                self.nominations[seed] = candidate[0]
        if self.coverage:
            counts["defense.mix_matches"] += 1
            for j, name in enumerate(GUARDS):
                if int(report[114]) & (1 << j):
                    counts["defense.offered." + name] += 1
            if candidate := roots(report[107:113]):
                root = candidate[0]
                root.guard_tags = tuple(
                    name for j, name in enumerate(GUARDS) if int(report[113]) & (1 << j)
                )
                self.guards[seed] = root
                counts["defense.mix_nominated"] += 1
        if self.compare_waits:
            counts["wait_switch.matches"] += 1
            counts["wait_switch.turns"] += int(report[121])
            if report[121]:
                counts["wait_switch.available"] += 1
            if candidate := roots(report[115:121]):
                counts["wait_switch.nominated"] += 1
                counts["wait_switch.equal_copies"] += int(bool(report[122] & 2))
                counts["wait_switch.equal_both"] += int(report[122] == 3)
                self.waits[seed] = candidate[0]
        if self.standings:
            counts["standing.matches"] += 1
            if candidate := roots(report[123:129]):
                counts["standing.nominated"] += 1
                candidate[0].standing = Standing(
                    *map(int, report[129:135]), int(report[143])
                )
                self.placements[seed] = candidate[0]
            if self.tactics and self.split and report[142]:
                for key in ("all", *cases(int(report[142]))):
                    counts[f"commitment.{key}.offered"] += 1
                if report[135]:
                    # Keep the slot and its wall draw, replace only the decision.
                    declaration = roots((*report[135:139], *report[22:24]))
                    declaration[0].commitment = Commitment(*map(int, report[139:142]))
        seen = report[30:73]
        if self.defense:
            counts["defense.matches"] += 1
            counts["defense.added" if threats else "defense.skipped"] += 1
            for j, name in enumerate(DEFENSE):
                if seen[j] or (self.split and name == "sacrifice"):
                    counts["defense.candidates." + name] += int(seen[j])
            if self.split:
                counts["defense.covered"] += int(
                    bool(threats or folds or seed in self.guards)
                )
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
            if self.pao_rate:
                counts["rare.pao_matches"] += int(report[154] > 0)
                counts["rare.pao_with_yao9"] += int(
                    report[154] > 0 and (seen[19] > 0 or report[160] > 0)
                )
            if report[97]:
                counts["rare.double_ron_hands"] += int(report[97])
            counts["rare.yakuman_ron_hands"] += int(report[157])
            for j, name in enumerate(RARE[:24], 19):
                if seen[j]:
                    counts[f"rare.{name}_matches"] += 1
                    counts["rare.candidates." + name] += int(seen[j])
                    counts["rare.hands." + name] += int(report[73 + j - 19])
            if report[154]:
                counts["rare.candidates.pao"] += int(report[154])
                counts["rare.hands.pao"] += int(report[155])
                counts["rare.pao_eligible"] += int(report[156])
            for name, (offers, hands) in zip(
                RARE_EXTRA, report[158:].reshape(-1, 2), strict=True
            ):
                if offers:
                    counts[f"rare.{name}_matches"] += 1
                    counts["rare.candidates." + name] += int(offers)
                    counts["rare.hands." + name] += int(hands)
            counts["rare.added" if rare else "rare.skipped"] += 1
            if rare:
                counts["rare.group." + FAMILY[rare[0].kind[5:]]] += 1
        return base, threats, folds, extra, rare
