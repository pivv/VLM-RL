"""Seat statistics from verified games only. No additional policy inference."""

from collections import Counter

from vlm_rl.envs.mahjong.safety import face_safety

CALLS = {"chi", "pon", "daiminkan"}


class Behavior:
    def __init__(self):
        self.seats = [Counter() for _ in range(4)]
        self.calls = set()
        self.declared = set()
        self.last = {}

    def inspect(self, t, row):
        seat, deal = row["seat"], row["deal"]
        c = t.choices[row["index"]]
        stats = self.seats[seat]
        stats["actions." + c.kind] += 1
        kinds = {choice.kind for choice in t.choices}
        for k in kinds:
            stats["offers." + k] += 1
        if c.kind in CALLS:
            self.calls.add((deal, seat))
        if c.kind not in ("discard", "riichi"):
            return
        threats = [s for s in range(4) if s != seat and (deal, s) in self.declared]
        if c.kind == "riichi":
            stats["chase" if threats else "first_riichi"] += 1
            self.declared.add((deal, seat))
        self.last.pop(deal, None)
        if not threats or row["forced"]:
            return
        if (deal, seat) in self.declared and c.kind != "riichi":
            return
        known = face_safety(t.observation)[threats].all(0)
        safe = bool(known[c.tiles[0] // 4])
        options = {
            bool(known[x.tiles[0] // 4])
            for x in t.choices
            if x.kind in ("discard", "riichi")
        }
        stats["vs_riichi.discards"] += 1
        stats["vs_riichi.safe"] += safe
        stats["vs_riichi.no_safe_option"] += True not in options
        if len(options) == 2:
            stats["vs_riichi.choice"] += 1
            stats["vs_riichi.chose_safe"] += safe
        self.last[deal] = (seat, safe)

    def finish(self, game):
        for deal, r in enumerate(game["rounds"]):
            for s, counts in enumerate(self.seats):
                counts["hands"] += 1
                counts["open_hands"] += (deal, s) in self.calls
                counts["riichi_hands"] += (deal, s) in self.declared
            for win in r["wins"]:
                seat = win["seat"]
                stats = self.seats[seat]
                stats["wins"] += 1
                stats["win_points"] += win["hand_points"]
                # Natural yakuman have no han/fu. Counted yakuman still
                # carry their actual han and belong in the ordinary sum.
                if win["han"] is not None:
                    stats["win_han"] += win["han"]
                    stats["wins_with_han"] += 1
                else:
                    stats["wins_yakuman"] += 1
                    stats["yakuman_units"] += win["yakuman"]
                stats["wins_open"] += (deal, seat) in self.calls
                stats["wins_riichi"] += (deal, seat) in self.declared
                for yaku, _ in win["yaku"]:
                    stats[f"yaku.{yaku}"] += 1
                if "from" in win:
                    src = win["from"]
                    self.seats[src]["ron_paid"] += win["payments"][src]
            # A double ron is one deal-in. Only attribute ron to a discard,
            # never to a previous discard when the loss comes from chankan.
            recent = next(
                (a for a in reversed(r["actions"]) if a["kind"] not in ("pass", "ron")),
                None,
            )
            if recent and recent["kind"] in ("discard", "riichi") and deal in self.last:
                src, safe = self.last[deal]
                if any(w.get("from") == src for w in r["wins"]):
                    self.seats[src]["vs_riichi.dealt_in"] += 1
                    self.seats[src]["vs_riichi.dealt_in_safe"] += safe
        return self.seats
