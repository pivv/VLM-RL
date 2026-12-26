"""WT. Use previous natural settlements to select yaku contrasts, never as rewards."""

from collections import deque

import numpy as np

from vlm_rl.envs.mahjong import hand_forecast as hf
from vlm_rl.envs.mahjong import yaku_distance as yd

GOALS = hf.SINGLE_GOALS
# Initial screening heuristics. Rare tasks with no positives have no measured AUC.
WINDOW = 16
MIN_CLASS = 8
MIN_AUC = 0.65


class YakuWatch:
    """One vote per winning seat. Predictions are recorded before each PPO update."""

    def __init__(self, history=()):
        self.history = deque(history, maxlen=WINDOW)

    def priorities(self, stats):
        rows = [row for batch in self.history for row in batch]
        focus = {}
        for i, name in enumerate(GOALS):
            scores = [(p[i], y[i]) for p, y in rows]
            yes = np.array([p for p, y in scores if y])
            no = np.array([p for p, y in scores if not y])
            key = "yaku_watch." + name
            stats[key + ".positive"] = len(yes)
            stats[key + ".negative"] = len(no)
            if min(len(yes), len(no)) < MIN_CLASS:
                focus[name] = "sparse"
            else:
                no.sort()
                ranks = no.searchsorted(yes) + no.searchsorted(yes, side="right")
                auc = float(ranks.mean() / (2 * len(no)))
                stats[key + ".auc"] = auc
                if auc < MIN_AUC:
                    focus[name] = "weak"
            if name in focus:
                stats[key + "." + focus[name]] = 1
        return focus


def route_pairs(table, obs, played, focus, proposal=None):
    """Keep or abandon a route within one shanten. A score is never inferred here."""
    if proposal is not None:
        for name, code in zip(GOALS, proposal[13:20], strict=True):
            if name in focus and code:
                other = abs(int(code)) - 1
                yield name, (other, played) if code > 0 else (played, other)
        return
    response = table.choices[0].kind == "pass"
    if response and table.choices[1].kind not in yd.MELDS:
        return
    if not response and table.choices[played].kind != "discard":
        return
    if (
        not response
        and obs.shape[:, 2].sum() == 0
        and not ((obs.shape[:, 0] <= 0.34) & (obs.shape[:, 4] > 0)).any()
    ):
        return
    legal = [
        i
        for i, c in enumerate(table.choices)
        if obs.choices[i, 0] and (c.kind == "discard" or response)
    ]
    alternatives = [
        i
        for i in legal
        if i != played
        and (
            (not i or not played)
            if response
            else table.choices[i].tiles[0] // 4 != table.choices[played].tiles[0] // 4
        )
    ]
    if not alternatives:
        return
    rows = obs.outcomes
    possible = rows[:, yd.POSSIBLE : yd.SHAPE] > 0
    shape = np.where(possible, rows[:, yd.DIST : yd.POSSIBLE], 99)
    suits = rows[:, yd.WIDTH : yd.IMPROVING].reshape(len(rows), 3, len(yd.ROUTES), 2)
    suit = np.where(suits[:, :, :2, 1] > 0, suits[:, :, :2, 0], 99).min(1)
    dist = np.full((len(table.choices), len(GOALS)), 99, dtype=np.int16)
    known = (rows[:, yd.KNOWN] > 0) & (rows[:, yd.PARENT] > 0)
    np.minimum.at(
        dist, rows[known, yd.PARENT] - 1, np.concatenate((shape, suit), 1)[known]
    )
    for idx, name in enumerate(GOALS):
        if name not in focus:
            continue
        d = dist[:, idx]
        closer = [i for i in alternatives if d[i] < d[played] and d[i] <= 1]
        if closer:
            yield name, (min(closer, key=d.__getitem__), played)
        elif d[played] <= 1:
            farther = [i for i in alternatives if d[i] > d[played]]
            if farther:
                yield name, (played, min(farther, key=d.__getitem__))


class HandReview:
    """Remember earlier observers of the pursuing seat, separately for each hand."""

    def __init__(self):
        self.latest = {}
        self.near = set()
        self.observers = {}

    def observe(self, table, obs, played, focus, review, forecast, *, proposal=None):
        seat = table.turn
        if focus:
            for name, actions in route_pairs(table, obs, played, focus, proposal):
                if review is not None:
                    review.offer(f"{focus[name]}_{name}", table, id(obs), actions)
                # Preserve both positives and negatives. Never use simulated outcomes
                # to label a predictor trained on ordinary matches.
                for observer, (key, _) in self.latest.items():
                    if observer != seat:
                        self.observers[key] = observer
                        self.near.add(
                            (key, (seat - observer) % 4 - 1, GOALS.index(name))
                        )
        if forecast is not None and table.choices[0].kind == "discard":
            self.latest[seat] = (id(obs), hf.calibrated_yaku(forecast))

    def settle(self, wins, supervision, counts, *, linked=False):
        samples = []
        for win in wins:
            seat = win["seat"]
            preds = [
                p[(seat - s) % 4 - 1] for s, (_, p) in self.latest.items() if s != seat
            ]
            if preds:
                samples.append(
                    (np.mean(preds, axis=0).tolist(), hf.goals(win)[: len(GOALS)])
                )
        for key, slot, i in sorted(self.near):
            if linked:
                seat = self.observers[key]
                if any(w["seat"] == (seat + 1 + slot) % 4 for w in wins):
                    supervision.setdefault(("review", key), []).append((slot, i))
                    counts["rare.predictor_labels." + GOALS[i]] += 1
                continue
            target = supervision.get(("forecast", key))
            if target is None or target.opponent_results[slot][0] != 1:
                continue
            supervision["forecast", key] = target._replace(
                yaku_review=(*target.yaku_review, (slot, i))
            )
            counts["rare.predictor_labels." + GOALS[i]] += 1
        self.latest.clear()
        self.near.clear()
        self.observers.clear()
        return samples
