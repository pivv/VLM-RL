"""One additional retrospective PRISM contrast per ordinary match.

Hidden tenpai and realized results are training-only sampling signals. The
actor still sees the same observation. Only fresh paired returns label a pair.
"""

from collections import Counter, defaultdict, deque
from dataclasses import dataclass
from random import Random

from experiments.mahjong_counterfactual import Root, fork_table
from vlm_rl.envs.mahjong import opponents, placement

# Sampling hypotheses. Balance categories first so frequent Q disagreements
# cannot drown out rare settlements. Keep a few backups for duplicate roots.
WEIGHTS = {"drop": 3, "ron": 1, "push": 2, "fold": 2, "q": 1, "ron_error": 2}


@dataclass
class Decision:
    table: object
    obs_id: int
    played: int
    safer: int
    push: bool
    attack: int | None


class DefenseReview:
    def __init__(self, seed, budget, *, contrast=False, risk_errors=False):
        self.risk_errors = risk_errors
        self.contrast = contrast
        self.covered = False
        self.seed = seed
        self.rng = Random(f"wc-defense:{seed}")
        self.recent = defaultdict(lambda: deque(maxlen=3))
        self.pools = defaultdict(list)
        self.seen = Counter()
        self.capacity = budget + 1

    def offer(self, kind, row, actions):
        # Uniform reservoir within each type, independent of all gameplay RNGs.
        self.seen[kind] += 1
        pool = self.pools[kind]
        if len(pool) < self.capacity:
            pool.append((row, actions))
        else:
            index = self.rng.randrange(self.seen[kind])
            if index < self.capacity:
                pool[index] = (row, actions)

    def observe(
        self, table, obs, played, signal, supervision, counts, *, proposal=None
    ):
        """Remember the last three discards, including forced turns as gaps."""
        choices = table.choices
        if choices[played].kind not in ("discard", "riichi"):
            return
        history = self.recent[table.turn]
        history.append(None)
        if signal is None or len(choices) == 1:
            return
        labels = supervision.get(id(obs))
        if labels is not None and proposal is not None:
            contrast, error, safer, push, attack, bad, good, go, fold = map(
                int, proposal[4:13]
            )
            if contrast:
                counts["defense.ron_contrasts"] += 1
            if error:
                supervision["risk_error", id(obs)] = True
                counts["defense.ron_errors"] += 1
            if safer < 0:
                return
            row = Decision(
                fork_table(table),
                id(obs),
                played,
                safer,
                bool(push),
                attack if attack >= 0 else None,
            )
            history[-1] = row
            if self.risk_errors and bad >= 0:
                self.offer("ron_error", row, (bad, good))
            if self.contrast and go >= 0:
                self.offer("sacrifice", row, (go, fold))
            risk, actor, critic = signal
            pos = obs.choices[:, 2] - 1
            if (
                choices[actor].tiles[0] // 4 != choices[critic].tiles[0] // 4
                and risk[pos[actor]] != risk[pos[critic]]
            ):
                self.offer("q", row, (actor, critic))
            return
        if labels is None or not (labels[:3, 0] == 1).any():
            return
        risk, actor, critic = signal
        # Use hidden truth only to select examples. -1 is unlabelled.
        ron = labels[:3, 1 + opponents.FACES : opponents.SCORE_START].max(axis=0)
        if (ron == 1).any() and (ron == 0).any():
            counts["defense.ron_contrasts"] += 1
            if risk[ron == 1].min() < risk[ron == 0].max():
                supervision["risk_error", id(obs)] = True
                counts["defense.ron_errors"] += 1

        pos = obs.choices[:, 2] - 1

        def face(i):
            return choices[i].tiles[0] // 4

        def danger(i):
            return float(risk[pos[i]])

        def shape(i):
            x = obs.shape[pos[i]]
            return float(x[0]), -float(x[4])  # shanten, then effective copies

        others = [
            i
            for i, c in enumerate(choices)
            if c.kind == "discard" and obs.choices[i, 0] and face(i) != face(played)
        ]
        if not others:
            return
        safer = min(others, key=lambda i: (danger(i), shape(i)))
        push = (
            obs.shape[pos[played], 1] == 0
            and danger(safer) < danger(played)
            and shape(played) < shape(safer)
        )
        attack = min(
            (
                i
                for i in others
                if danger(i) > danger(played) and shape(i) < shape(played)
            ),
            key=lambda i: (shape(i), danger(i)),
            default=None,
        )
        row = Decision(fork_table(table), id(obs), played, safer, push, attack)
        history[-1] = row
        if self.risk_errors and supervision.get(("risk_error", id(obs))):
            legal = [
                i
                for i, c in enumerate(choices)
                if c.kind == "discard" and obs.choices[i, 0] and pos[i] >= 0
            ]
            pairs = [
                (bad, good)
                for bad in legal
                if ron[pos[bad]] == 1
                for good in legal
                if ron[pos[good]] == 0
                and face(bad) != face(good)
                and danger(bad) < danger(good)
            ]
            if pairs:
                # Match shanten first. A ron opportunity does not force a ron.
                bad, good = min(
                    pairs,
                    key=lambda p: (
                        abs(shape(p[0])[0] - shape(p[1])[0]),
                        danger(p[0]) - danger(p[1]),
                    ),
                )
                self.offer("ron_error", row, (bad, good))
        if self.contrast:
            # Independent of who actually won. Include costly folds that
            # worsen shanten, even if both alternatives differ from PPO.
            riichi = obs.state[5:8] > 0
            if riichi.any():
                legal = [
                    i
                    for i, c in enumerate(choices)
                    if c.kind == "discard" and obs.choices[i, 0]
                ]
                safe = [i for i in legal if (obs.safety[pos[i], riichi] > 0).all()]
                attack = [
                    i for i in legal if i not in safe and obs.shape[pos[i], 1] == 0
                ]
                if safe and attack:
                    fold = min(safe, key=shape)
                    go = min(attack, key=lambda i: (shape(i), danger(i)))
                    if shape(fold)[0] > shape(go)[0]:
                        self.offer("sacrifice", row, (go, fold))
        if face(actor) != face(critic) and danger(actor) != danger(critic):
            self.offer("q", row, (actor, critic))

    def settle(self, table):
        wins = table.result["wins"]
        winners = {w["seat"] for w in wins}
        sources = {w["from"] for w in wins if "from" in w}
        last = next((e for e in reversed(table.log) if e["kind"] != "ron"), None)
        for seat, history in self.recent.items():
            if seat in sources:
                row = history[-1]
                # Chankan and forced tsumogiri must not blame a previous discard.
                if (
                    row is not None
                    and last
                    and last["seat"] == seat
                    and last["kind"] in ("discard", "riichi")
                ):
                    drop = placement.index(table.scores(), seat) > placement.index(
                        row.table.scores(), seat
                    )
                    self.offer("drop" if drop else "ron", row, (row.played, row.safer))
            elif seat in winners:
                row = next((r for r in reversed(history) if r and r.push), None)
                if row:
                    self.offer("push", row, (row.played, row.safer))
            elif wins and not sources:
                row = next(
                    (r for r in reversed(history) if r and r.attack is not None), None
                )
                if row:
                    self.offer("fold", row, (row.played, row.attack))
        self.recent.clear()

    def extra(self, selector, counts):
        # One comparison label per observation. Never overwrite either a
        # standard PRISM comparison or a separately reserved final win.
        used = {r.obs_id for _, r in selector.saved} | {
            r.obs_id for r in selector.finals
        }
        available = {}
        counts["defense.matches"] += 1
        for kind, pool in self.pools.items():
            if kind == "sacrifice":
                continue
            counts["defense.candidates." + kind] += self.seen[kind]
            remaining = [(r, a) for r, a in pool if r.obs_id not in used]
            if remaining:
                available[kind] = remaining
        self.covered = bool(available)
        if not available:
            counts["defense.skipped"] += 1
            return []
        kind = self.rng.choices(
            list(available), weights=[WEIGHTS[k] for k in available]
        )[0]
        row, actions = self.rng.choice(available[kind])
        counts["defense.added"] += 1
        return [
            Root(
                self.seed,
                row.obs_id,
                "defense_" + kind,
                actions,
                row.table,
                self.rng.getrandbits(64),
            )
        ]

    def sacrifice(self, used, counts):
        counts["defense.candidates.sacrifice"] += self.seen["sacrifice"]
        pool = [
            (r, a) for r, a in self.pools.get("sacrifice", ()) if r.obs_id not in used
        ]
        counts["defense.covered"] += int(self.covered or bool(pool))
        if not pool:
            return []
        row, actions = self.rng.choice(pool)
        counts["defense.sacrifice_added"] += 1
        return [
            Root(
                self.seed,
                row.obs_id,
                "defense_sacrifice",
                actions,
                row.table,
                self.rng.getrandbits(64),
            )
        ]
