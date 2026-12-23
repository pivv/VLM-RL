"""Training-only 13-tile starting shapes. No action labels or scripted draws."""

from random import Random

from vlm_rl.envs.mahjong.constants import YAKUS
from vlm_rl.envs.mahjong.hands import ORPHANS

SHAPES = (
    "kokushi_13",
    "kokushi_12",
    "kokushi_11",
    "orphans_9",
    "chiitoitsu",
    "suuankou_tanki",
    "toitoi",
    "honitsu",
    "chinitsu",
    "pon_dragon",
    "pon_other",
    "chi_simple",
    "chi_other",
)
SIMPLES = tuple(i for i in range(27) if i not in ORPHANS)


def starting_faces(rng, shape):
    """A route is available, without requiring the player to pursue it."""
    if shape in ("kokushi_13", "kokushi_12", "kokushi_11", "orphans_9"):
        n = int(shape.split("_")[-1])
        hand = rng.sample(ORPHANS, n)
        if n in (11, 12):
            hand.append(rng.choice(hand))
        return hand + rng.sample(SIMPLES, 13 - len(hand))
    if shape == "chiitoitsu":
        pairs = rng.sample(range(34), 7)
        return pairs + pairs[:6]
    if shape in ("suuankou_tanki", "toitoi"):
        faces = rng.sample(range(34), 5)
        tail = (
            [faces[3]] * 3 + [faces[4]] if shape == "suuankou_tanki" else faces[3:] * 2
        )
        return faces[:3] * 3 + tail
    if shape in ("honitsu", "chinitsu"):
        suit = rng.choice((0, 9, 18))
        hand = [rng.randrange(27, 34)] * 3 if shape == "honitsu" else []
        while len(hand) < 12:
            start = suit + rng.randrange(7)
            hand.extend((start, start + 1, start + 2))
        # A singleton which can be paired without requiring a fifth copy.
        return hand + [
            rng.choice([i for i in range(suit, suit + 9) if hand.count(i) < 3])
        ]
    # Matched opportunities: two complete sequences, an incomplete group,
    # a pair and a surplus honor. Vary the suits and reflect ranks.
    a, b, c = rng.sample((0, 9, 18), 3)
    if shape in ("pon_dragon", "pon_other"):
        pair = rng.randrange(31, 34) if shape == "pon_dragon" else a + 8
        eye, extra = rng.sample(range(27, 31), 2)
        hand = [
            pair,
            pair,
            a,
            a + 1,
            a + 2,
            b + 3,
            b + 4,
            b + 5,
            c + 5,
            c + 6,
            eye,
            eye,
            extra,
        ]
    elif shape in ("chi_simple", "chi_other"):
        start = b + 3 if shape == "chi_simple" else b
        hand = [
            a + 2,
            a + 3,
            start,
            start + 1,
            start + 2,
            c + 5,
            c + 6,
            c + 7,
            b + 1,
            b + 2,
            c + 2,
            c + 2,
            rng.randrange(27, 34),
        ]
    else:
        raise ValueError("unknown starting shape")
    return (
        [t + 8 - 2 * (t % 9) if t < 27 else t for t in hand]
        if rng.randrange(2)
        else hand
    )


class YakuStart:
    """One instance per table. Seat and shape are available only for logging."""

    def __call__(self, wall, rng):
        rand = Random(int(rng.randint(2**31)))
        self.seat = rand.randrange(4)
        self.shape = rand.choice(SHAPES)
        faces = starting_faces(rand, self.shape)
        # The game has already shuffled physical IDs. Draw copies without
        # replacement, then reshuffle the remainder including the indicator.
        rest = list(wall)
        hand = []
        for face in faces:
            index = next(i for i, tile in enumerate(rest) if tile // 4 == face)
            hand.append(rest.pop(index))
        rand.shuffle(hand)
        rand.shuffle(rest)
        index = 1 + 13 * self.seat
        wall[:] = rest[:index] + hand + rest[index:]

    def log_choice(self, counts, obs, choice):
        if obs.seat != self.seat or obs.choices[0].kind != "pass":
            return
        kind = obs.choices[1].kind
        prefix = f"scenario.{self.shape}.{kind}"
        counts[prefix + ".offers"] += 1
        counts[prefix + ".takes"] += int(choice.kind == kind)

    def log_result(self, counts, result):
        prefix = f"scenario.{self.shape}"
        counts[prefix + ".rounds"] += 1
        counts[prefix + ".delta"] += int(result["delta"][self.seat])
        for win in result["wins"]:
            if win["seat"] == self.seat:
                counts[prefix + ".wins"] += 1
                counts[prefix + ".yakuman"] += int(bool(win["yakuman"]))
                for kind, _ in win["yaku"]:
                    counts[prefix + ".yaku." + YAKUS[kind].replace(" ", "_")] += 1
