"""Seat statistics from verified games only. No additional policy inference."""

from collections import Counter

from vlm_rl.envs.mahjong.safety import face_safety

CALLS = {"chi", "pon", "daiminkan"}


def ron_style(wins, declared, open_seats):
    if len(wins) > 1:
        return "multiple"
    s = wins[0]["seat"]
    return "riichi" if s in declared else "open" if s in open_seats else "dama"


class Behavior:
    def __init__(self, focal=None, readings=None):
        # Keep measured zeros distinguishable from older behavior journals.
        self.seats = [
            Counter({"riichi.direct": 0, "riichi.later": 0}) for _ in range(4)
        ]
        self.focal = focal
        self.readings = readings or {}
        self.move = -1
        self.calls = set()
        self.declared = set()
        self.last = {}

    def inspect(self, t, row):
        self.move += 1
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
        if (
            self.move in self.readings
            and not row["forced"]
            and (deal, seat) not in self.declared
        ):
            self.forecast(t, c.tiles[0], self.readings[self.move].prob)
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

    def forecast(self, t, tile, prob):
        """Score only predictions about the other model at WU's chosen discard."""
        v = t.observation
        slot = v.hand.index(tile)
        safe = face_safety(v)
        stats = self.seats[v.seat]
        for j in range(3):
            other = (v.seat + j + 1) % 4
            if (other == self.focal) == (v.seat == self.focal):
                continue
            ready = bool(t.board.check_player_is_tenpai(other))
            pt = float(prob[j, 0])
            if not v.seats[other].reached:
                stats["forecast.tenpai.n"] += 1
                stats["forecast.tenpai.pred"] += pt
                stats["forecast.tenpai.true"] += int(ready)
                stats["forecast.tenpai.brier"] += (pt - ready) ** 2
            if safe[other, tile // 4]:
                continue
            player = t.board.players[other]
            legal = bool(
                ready
                and not (player.is_furiten or player.is_temp_furiten)
                and t.board.compute_agari_availables(other, v.seat, tile, "ron")
            )
            risk = pt * float(prob[j, 35 + slot])
            stats["forecast.ron.n"] += 1
            stats["forecast.ron.pred"] += risk
            stats["forecast.ron.true"] += int(legal)
            stats["forecast.ron.brier"] += (risk - legal) ** 2

    def finish(self, game):
        seen = set()
        scores = [25000] * 4
        for deal, r in enumerate(game["rounds"]):
            stage = r.get("round")
            if stage in (6, 7) and stage not in seen:
                seen.add(stage)
                order = sorted(range(4), key=lambda seat: (-scores[seat], seat))
                for rank, seat in enumerate(order, 1):
                    stats = self.seats[seat]
                    key = f"south{stage - 3}.{rank}"
                    stats[key + ".n"] += 1
                    stats[key + ".stay"] += int(game["ranks"][seat] == rank)
                    stats[key + ".last"] += int(game["ranks"][seat] == 4)
            scores = r.get("scores", scores)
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
            ron = [w for w in r["wins"] if "from" in w]
            if ron:
                ready = {s for d, s in self.declared if d == deal}
                opened = {s for d, s in self.calls if d == deal}
                src = ron[0]["from"]
                style = ron_style(ron, ready, opened)
                kind = recent["kind"] if recent else None
                source = (
                    "declare"
                    if kind == "riichi"
                    else "kan"
                    if kind in ("chakan", "ankan")
                    else "locked"
                    if src in ready
                    else "ordinary"
                )
                self.seats[src][f"deal_in.{style}.{source}"] += 1
                if src in ready:
                    self.seats[src][
                        "riichi.direct" if kind == "riichi" else "riichi.later"
                    ] += 1
                self.seats[src][f"ron_paid.{style}"] += sum(
                    w["payments"][src] for w in ron
                )
            if recent and recent["kind"] in ("discard", "riichi") and deal in self.last:
                src, safe = self.last[deal]
                if any(w.get("from") == src for w in r["wins"]):
                    self.seats[src]["vs_riichi.dealt_in"] += 1
                    self.seats[src]["vs_riichi.dealt_in_safe"] += safe
        return self.seats
