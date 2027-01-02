"""Rare decisions in natural WG games. Retrospective signals are for selection only."""

from collections import Counter, defaultdict
from random import Random

import numpy as np

from experiments.mahjong_counterfactual import Root, fork_table
from vlm_rl.envs.mahjong import extra_routes, hand_forecast, opponents, placement
from vlm_rl.envs.mahjong import yaku_distance as yd
from vlm_rl.envs.mahjong.constants import YAKUS
from vlm_rl.envs.mahjong.hands import ORPHANS

# The native sampler uses this order for the six scored wait contrasts.
RARE_SHAPES = {
    "sanshoku_doukou": 26,
    "sankantsu": 27,
    "shousangen": 30,
    "honroutou": 31,
    "ryanpeikou": 32,
    "junchan": 33,
}
RARE_YAKU = (*RARE_SHAPES, "double_riichi", "rinshan", "last_tile", "yakuman_win")
SCORED = {
    **RARE_SHAPES,
    "double_riichi": 21,
    "rinshan": 4,
    "haitei": 5,
    "houtei": 6,
    "chankan": 3,
    "tenhou": 37,
    "chihou": 38,
}

# A new pattern can join an existing family without buying another draw.
# Order is a sampling hypothesis, never an action preference.
FAMILIES = {
    "exception": (
        "yao9",
        "double_deal_in",
        "double_ron",
        "yakuman_deal_in",
        "yao9_10plus",
    ),
    "settlement": ("terminal_flat_ron", "flat_ron"),
    "potential": ("yakuman", "combo", "chinitsu", "honitsu", "dora"),
    "predictor": tuple(
        f"{reason}_{goal}"
        for reason in ("weak", "sparse")
        for goal in hand_forecast.SINGLE_GOALS
    ),
    "liability": ("pao",),
    "yaku": RARE_YAKU,
}
FAMILY = {kind: group for group, kinds in FAMILIES.items() for kind in kinds}
NEAR = 1  # structural shanten
FLAT = 0.01  # fraction of the full rank-utility spread
BONUS = 3  # visible dora units including red
YAKUMAN = yd.MORE_YAKU + extra_routes.FAMILIES.index("yakuman")
HAND_YAKU = np.array(
    [
        yd.TYPES + i
        for i in range(YAKUS.index("pinfu"), YAKUS.index("chinitsu") + 1)
        if YAKUS[i] != "daburu riichi"
    ]
)


def routes(obs):
    """Minimum structural distance per legal action, including post-call discards."""
    rows = obs.outcomes
    idx = rows[:, yd.PARENT] - 1
    far = 99
    best = np.full((len(obs.choices), 4), far, dtype=np.int16)
    raw = rows[:, yd.WIDTH : yd.IMPROVING].reshape(len(rows), 3, len(yd.ROUTES), 2)
    costs = np.where(raw[..., 1] > 0, raw[..., 0], far)
    yakuman = rows[:, YAKUMAN]
    values = np.stack(
        (
            np.where(yakuman >= 0, yakuman, far),
            costs[:, :, 2:].min((1, 2)),
            costs[:, :, 1].min(1),
            costs[:, :, 0].min(1),
        ),
        axis=1,
    )
    np.minimum.at(best, idx, values)
    # Other combinations are only confirmed by one scored wait. Never add
    # independent yaku distances across incompatible shapes or different waits.
    waits = (rows[:, yd.MODE] == yd.RON) | (rows[:, yd.MODE] == yd.TSUMO)
    if waits.any():
        multi = rows[waits][:, HAND_YAKU].sum(1) >= 2
        best[idx[waits][multi], 1] = 0
    return best


def contrast(t, obs, played, proposal=None):
    """Find a legal alternative that changes proximity, not just the physical copy."""
    if proposal is not None:
        family, alt = map(int, proposal[20:22])
        return (FAMILIES["potential"][family - 1], alt) if family else None
    if t.choices[played].kind == "riichi":
        return None
    response = t.choices[0].kind == "pass"
    if response and t.choices[1].kind not in yd.MELDS:
        return None
    if response:
        others = (
            [0]
            if played
            else [i for i in range(1, len(t.choices)) if obs.choices[i, 0]]
        )
    else:
        others = [
            i
            for i, c in enumerate(t.choices)
            if c.kind == "discard"
            and obs.choices[i, 0]
            and c.tiles[0] // 4 != t.choices[played].tiles[0] // 4
        ]
    if not others:
        return None
    distances = routes(obs)

    def shape(i):
        if response:
            return 0, 0
        x = obs.shape[obs.choices[i, 2] - 1]
        return x[0], -x[4]

    for col, kind in enumerate(("yakuman", "combo", "chinitsu", "honitsu")):
        dist = distances[:, col]
        if dist.min() > NEAR:
            continue
        # Keep both directions. Prefer the best shape among ways to leave
        # the route, or the nearest route if the sampled action abandoned it.
        better = [i for i in others if dist[i] < dist[played] and dist[i] <= NEAR]
        if better:
            return kind, min(better, key=lambda i: (dist[i], shape(i)))
        if dist[played] <= NEAR:
            worse = [i for i in others if dist[i] > dist[played]]
            if worse:
                return kind, min(worse, key=shape)
    if not response:
        # Last three columns are lost dora, lost red and retained bonuses.
        remaining = obs.candidates[:, -1]
        if obs.candidates[played, -3:].sum() >= BONUS:
            choices = [i for i in others if remaining[i] != remaining[played]]
            if choices:
                return "dora", min(choices, key=shape)
    return None


def yaku_pairs(t, obs, played):
    """Only public quotes and legal actions. Never condition a kan on its actual draw."""
    moves = t.choices
    kind = moves[1].kind if moves[0].kind == "pass" else "discard"
    if kind in ("tsumo", "ron"):
        win = t.observation.win
        if win and (any(37 <= k < 52 for k in win.yaku) or sum(win.values) >= 13):
            yield "yakuman_win", 1 - played
        elif win and (5 in win.yaku or 6 in win.yaku):
            yield "last_tile", 1 - played
        return
    cut = kind == "discard"
    if not cut and kind not in yd.MELDS:
        return
    if cut and obs.choices[played, 1] and t.board.players[t.turn].is_first:
        for i, c in enumerate(moves):
            if i != played and c.tiles == moves[played].tiles and obs.choices[i, 0]:
                yield "double_riichi", i
                break
    # A third kan is a decision even before tenpai. For other shapes use
    # a single live, priced ron or tsumo row, including post-call continuations.
    rows = obs.outcomes
    waits = rows[
        ((rows[:, yd.MODE] == yd.RON) | (rows[:, yd.MODE] == yd.TSUMO))
        & (rows[:, yd.UNSEEN] > 0)
        & (rows[:, yd.POINTS] > 0)
    ]
    third = (
        kind in yd.KANS
        and sum(k in yd.KANS for k, *_ in t.observation.seats[t.turn].melds) == 2
    )
    if not len(waits) and not third:
        return
    options = []
    for i, c in enumerate(moves):
        if i == played or not obs.choices[i, 0]:
            continue
        if cut:
            if (
                c.kind != moves[played].kind
                or c.tiles[0] // 4 == moves[played].tiles[0] // 4
            ):
                continue
            pos = obs.choices[i, 2] - 1
            options.append((obs.shape[pos, 0], -obs.shape[pos, 4], i))
        elif not played or not i:
            options.append((0, 0, i))
    for name, k in (*RARE_SHAPES.items(), ("rinshan", 4)):
        if k == 4 and kind not in yd.KANS:
            continue
        present = set(waits[waits[:, yd.TYPES + k] > 0, yd.PARENT] - 1)
        if k == 27 and third:
            present.update(range(1, len(moves)))
        if present:
            choices = [x for x in options if (x[2] in present) != (played in present)]
            if choices:
                yield name, min(choices)[2]


def pao_contrast(t, obs, played):
    """Compare two legal ordinary cuts using only the public liability quotes."""
    if t.choices[played].kind != "discard" or obs.situation is None:
        return None
    quotes = obs.situation[14:].reshape(14, 3, 2)
    risk = (quotes[:, :, 0] > 0).any(axis=1)
    if not risk.any():
        return None
    actual = obs.choices[played, 2] - 1
    if not 0 <= actual < 14:
        return None
    options = []
    for i, c in enumerate(t.choices):
        if c.kind != "discard" or not obs.choices[i, 0]:
            continue
        pos = obs.choices[i, 2] - 1
        if 0 <= pos < 14 and risk[pos] != risk[actual]:
            options.append((obs.shape[pos, 0], -obs.shape[pos, 4], i))
    return min(options)[2] if options else None


class RareReview:
    def __init__(self, seed, budget, *, pao_rate=0.0, wu=True):
        self.seed = seed
        self.wu = wu
        self.pao_rate = pao_rate
        self.rng = Random(f"wg-rare:{seed}")
        self.pending = {}
        self.source = None
        self.capacity = budget + 3
        self.hand = 0
        self.seen = Counter()
        self.by_hand = Counter()
        self.pools = defaultdict(lambda: defaultdict(list))

    def offer(self, kind, t, obs_id, actions):
        # Retain up to one usable choice plus backups for conflicts with
        # earlier slots. Do not let a long streak buy a hand more tickets.
        self.seen[kind] += 1
        self.by_hand[kind, self.hand] += 1
        pool = self.pools[kind][self.hand]
        i = (
            len(pool)
            if len(pool) < self.capacity
            else self.rng.randrange(self.by_hand[kind, self.hand])
        )
        if i >= self.capacity:
            return
        root = Root(
            self.seed,
            obs_id,
            "rare_" + kind,
            actions,
            fork_table(t),
            self.rng.getrandbits(64),
        )
        if i == len(pool):
            pool.append(root)
        else:
            pool[i] = root

    def observe(self, t, obs, played, labels, *, proposal=None):
        kind = t.choices[1].kind if t.choices[0].kind == "pass" else "discard"
        if kind == "yao9":
            if (
                self.wu
                and len({z // 4 for z in t.observation.hand}.intersection(ORPHANS))
                >= 10
            ):
                kind = "yao9_10plus"
            self.offer(kind, t, id(obs), (played, 1 - played))
            return
        if self.wu:
            for name, alt in yaku_pairs(t, obs, played):
                self.offer(name, t, id(obs), (played, alt))
        if kind == "ron" and played:
            self.pending[t.turn] = (fork_table(t), id(obs), (played, 0))
            return
        if self.wu and kind in ("ankan", "chakan") and played:
            # A robbed kan also has a legal alternative (pass).
            self.source = (fork_table(t), id(obs), (played, 0))
        if kind == "discard" and labels is not None:
            slot = obs.choices[played, 2] - 1
            hits = labels[:3, 1 + opponents.FACES : 1 + opponents.FACES + 14] == 1
            if 0 <= slot < 14 and hits[:, slot].sum() >= (1 if self.wu else 2):
                # Ura can turn a single ron into a counted yakuman. Only the
                # eventual settlement qualifies the source for a rare review.
                others = [
                    i
                    for i, c in enumerate(t.choices)
                    if c.kind == "discard"
                    and obs.choices[i, 0]
                    and c.tiles[0] // 4 != t.choices[played].tiles[0] // 4
                ]
                if others:
                    alt = min(
                        others,
                        key=lambda i: (
                            self.wu and hits[:, obs.choices[i, 2] - 1].any(),
                            obs.shape[obs.choices[i, 2] - 1, 0],
                            -obs.shape[obs.choices[i, 2] - 1, 4],
                        ),
                    )
                    self.source = (fork_table(t), id(obs), (played, alt))
        if result := contrast(t, obs, played, proposal):
            tag, alt = result
            self.offer(tag, t, id(obs), (played, alt))
        if self.pao_rate and (alt := pao_contrast(t, obs, played)) is not None:
            self.offer("pao", t, id(obs), (played, alt))

    def settle(self, t, delta, utility, counts, *, flat=None):
        wins = [w for w in t.result["wins"] if w["kind"] == "ron"]
        double = len(wins) == 2
        yakuman = self.wu and any(w["limit"] == 5 for w in wins)
        if double:
            counts["rare.double_ron_hands"] += 1
        if yakuman:
            counts["rare.yakuman_ron_hands"] += 1
        if (double or yakuman) and self.source:
            before, oid, actions = self.source
            move = before.choices[actions[0]]
            if (
                before.turn == wins[0]["from"]
                and move.tiles[-1] == wins[0]["tiles"][0]
                and len(before.log) + 1 + len(wins) == len(t.log)
            ):
                self.offer(
                    "yakuman_deal_in" if yakuman else "double_deal_in",
                    before,
                    oid,
                    actions,
                )
        for win in wins:
            seat = win["seat"]
            if seat not in self.pending:
                continue
            before, oid, actions = self.pending[seat]
            if double:
                self.offer("double_ron", before, oid, actions)
            # Only actual termination makes current placement final. South 4
            # can continue through a dealer repeat or West extension.
            if t.phase == "end":
                dealer = (before.dealer - before.round) % 4
                if placement.index(before.scores(), seat, dealer) == placement.index(
                    t.scores(), seat, dealer
                ):
                    self.offer("terminal_flat_ron", before, oid, actions)
            elif (
                flat[seat]
                if flat is not None
                else abs(delta[seat]) <= FLAT * (max(utility) - min(utility))
            ):
                self.offer("flat_ron", before, oid, actions)
        self.pending.clear()
        self.source = None
        self.hand += 1

    def extra(self, used, counts):
        counts["rare.matches"] += 1
        if self.pao_rate:
            counts["rare.pao_matches"] += int(self.seen["pao"] > 0)
            counts["rare.pao_with_yao9"] += int(
                self.seen["pao"] > 0
                and self.seen["yao9"] + self.seen["yao9_10plus"] > 0
            )
        free = defaultdict(dict)
        for kind, hands in self.pools.items():
            if kind != "pao":
                counts[f"rare.{kind}_matches"] += 1
            counts["rare.candidates." + kind] += self.seen[kind]
            counts["rare.hands." + kind] += len(hands)
            eligible = {}
            for hand, pool in hands.items():
                rows = [r for r in pool if r.obs_id not in used]
                if rows:
                    eligible[hand] = rows
            if eligible:
                free[FAMILY[kind]][kind] = eligible
        # Resolve tiers after collisions, so a higher tier taken elsewhere
        # cannot block a still-available comparison. WU keeps one rare slot.
        nine = ten = None
        if self.wu and "exception" in free:
            nine = free["exception"].pop("yao9", None)
            ten = free["exception"].pop("yao9_10plus", None)
            if not free["exception"]:
                del free["exception"]

        def select(group, hands):
            counts["rare.added"] += 1
            counts["rare.group." + group] += 1
            return [self.rng.choice(self.rng.choice(list(hands.values())))]

        liability = free.pop("liability", None)
        if "exception" not in free:
            if ten:
                return select("exception", ten)
            if liability:
                counts["rare.pao_eligible"] += 1
                if self.rng.random() < self.pao_rate:
                    return select("liability", liability["pao"])
            if nine:
                return select("exception", nine)
            if "yaku" in free:
                free = {"yaku": free["yaku"]}
        if not free:
            counts["rare.skipped"] += 1
            return []

        # Exceptional decisions have first claim. Among other groups and
        # reasons prefer those appearing in fewer different hands.
        def choose(sizes):
            return self.rng.choices(
                list(sizes), weights=[n**-0.5 for n in sizes.values()]
            )[0]

        group = (
            "exception"
            if "exception" in free
            else choose(
                {
                    name: len({h for rows in kinds.values() for h in rows})
                    for name, kinds in free.items()
                }
            )
        )
        kinds = free[group]
        weak = {k: v for k, v in kinds.items() if k.startswith("weak_")}
        kind = choose({k: len(v) for k, v in (weak or kinds).items()})
        return select(group, kinds[kind])
