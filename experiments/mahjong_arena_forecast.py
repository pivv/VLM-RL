"""Verified WU discards. Only use hidden hands after the move has been chosen."""

from collections import defaultdict

from vlm_rl.envs.mahjong.constants import AKADORAS
from vlm_rl.envs.mahjong.safety import face_safety
from vlm_rl.envs.mahjong.shape import distance


def binary(stats, key, prob, target):
    """Match Predictions._binary_batch. Keep sparse ranks only until pairs merge."""
    p, y = float(prob), int(target)
    prefix = f"forecast.{key}."
    stats[prefix + "n"] += 1
    stats[prefix + "true"] += y
    stats[prefix + "pred"] += p
    stats[prefix + "brier"] += (p - y) ** 2
    x = 16 * p
    bucket = min(1023, int((x**0.25 if x < 1 else x) * 64))
    stats[f"bin.{key}.{bucket * 2 + y}"] += 1


def finalize(stats):
    """Compute one pooled AUC per matchup, never average per-game AUCs."""
    ranks = defaultdict(dict)
    for name in list(stats):
        if name.startswith("bin."):
            _, key, i = name.split(".")
            ranks[key][int(i)] = stats.pop(name)
    for key, bins in ranks.items():
        neg = pos = pairs = 0
        for i, n in sorted(bins.items()):
            if i % 2:
                pairs += n * (neg - bins.get(i - 1, 0) / 2)
                pos += n
            else:
                neg += n
        if pos and neg:
            stats[f"forecast.{key}.auc"] = pairs / (pos * neg)


def _ranking(stats, name, positive, negative):
    if positive and negative:
        stats[f"forecast.{name}.n"] += 1
        stats[f"forecast.{name}.sum"] += sum(
            (p > q) + 0.5 * (p == q) for p in positive for q in negative
        ) / (len(positive) * len(negative))


def discard(t, tile, prob, focal, stats):
    """P(ron | tenpai) for legal hand alternatives, P(ron) for the actual cut."""
    v = t.observation
    slot = v.hand.index(tile)
    safe = face_safety(v)
    options = {}
    for c in v.choices:
        if c.kind == "discard":
            tid = c.tiles[0]
            # Same physical-copy deduplication as wu_resident::targets.
            options.setdefault((tid // 4, tid in AKADORAS and not v.game_type & 2), tid)
    active = [i for i, seat in enumerate(v.seats) if i != v.seat and seat.reached]
    no_safe = bool(active) and not any(
        all(safe[i, face] for i in active) for face, _ in options
    )
    for j in range(3):
        other = (v.seat + j + 1) % 4
        if (other == focal) == (v.seat == focal):
            continue
        ready = bool(t.board.check_player_is_tenpai(other))
        pt = float(prob[j, 0])
        reached = v.seats[other].reached
        if not reached:
            binary(stats, "tenpai", pt, ready)
        player = t.board.players[other]
        hits = set()
        if ready:
            waits = set(player.waiting_type)
            for face in range(34):
                if not safe[other, face]:
                    binary(stats, "wait_ready", prob[j, 1 + face], face in waits)
            positive, negative = [], []
            for (face, _), tid in options.items():
                if safe[other, face]:
                    continue
                legal = bool(
                    face in waits
                    and not (player.is_furiten or player.is_temp_furiten)
                    and t.board.compute_agari_availables(other, v.seat, tid, "ron")
                )
                if legal:
                    hits.add(face)
                score = float(prob[j, 35 + v.hand.index(tid)])
                binary(stats, "ron_riichi" if reached else "ron_quiet", score, legal)
                (positive if legal else negative).append(score)
            _ranking(stats, "hand_ron", positive, negative)
            if reached and no_safe:
                _ranking(stats, "no_safe_riichi", positive, negative)
        if not safe[other, tile // 4]:
            binary(stats, "ron", pt * float(prob[j, 35 + slot]), tile // 4 in hits)
    return safe


def _stance(view, tile, observer):
    """The two push classes and clear fold in wu_link::response, else unknown."""
    if view.seats[view.seat].reached:
        return None
    faces = {c.tiles[0] // 4 for c in view.choices if c.kind == "discard"}
    if len(faces) < 2:
        return None
    safe = face_safety(view)[observer]
    if len({bool(safe[f]) for f in faces}) < 2:
        return None
    counts = [0] * 34
    for tid in view.hand:
        counts[tid // 4] += 1

    def after(f):
        counts[f] -= 1
        value = distance(counts)[0]
        counts[f] += 1
        return value

    chosen = tile // 4
    current = after(chosen)
    retreat = any(after(f) < current for f in faces if f != chosen)
    if safe[chosen]:
        return "fold" if retreat else None
    return None if retreat else "push"


def _switch(cuts, i, seat, rival):
    """First reply before our next discard or a new declaration, same hand only."""
    before = next((c for c in reversed(cuts[:i]) if c[1].seat == rival), None)
    if before is None:
        return None
    for _, view, move, _ in cuts[i + 1 :]:
        if view.seat == rival:
            if (
                view.seats[rival].reached
                or _stance(before[1], before[2].tiles[0], seat) != "push"
            ):
                return None
            reply = _stance(view, move.tiles[0], seat)
            return None if reply is None else reply == "fold"
        if view.seat == seat or move.kind == "riichi":
            break
    return None


def outcomes(cuts, last_move, wins, focal, seats):
    """Same observed hold/reach arms as training. One outcome per rival seat."""
    rons = {(w["from"], w["seat"]) for w in wins if "from" in w}
    for i, (step, view, move, reading) in enumerate(cuts):
        if reading is None:
            continue
        s = view.seat
        if step == last_move and any(payer == s for payer, _ in rons):
            continue  # The initial discard itself dealt in. Censor every rival.
        declared = move.kind == "riichi"
        if not declared:
            # The grouped hold head also covers closed tenpai without a legal reach.
            if any(m[0] != "ankan" for m in view.seats[s].melds):
                continue
            if reading.shanten[view.hand.index(move.tiles[0])] != 0:
                continue
            pair = any(
                c.kind == "riichi" and c.tiles == move.tiles for c in view.choices
            )
            if (
                not pair
                and len({c.tiles[0] // 4 for c in view.choices if c.kind == "discard"})
                < 2
            ):
                continue
        arm = "reach" if declared else "hold"
        for j, (hit, ron, switch) in enumerate(reading.personal[:, int(declared)]):
            rival = (s + j + 1) % 4
            if (rival == focal) == (s == focal):
                continue
            binary(seats[s], f"response_{arm}_later_hit", hit, (s, rival) in rons)
            binary(seats[s], f"response_{arm}_later_ron", ron, (rival, s) in rons)
            changed = _switch(cuts, i, s, rival)
            if changed is not None:
                binary(seats[s], f"response_{arm}_switch_fold", switch, changed)
