"""Can the current input distinguish two single-deck histories? Evaluation only."""

from collections import Counter
from functools import cache

from .codebook import CARDS, draw


def next_cards(deck):
    for i, n in enumerate(deck):
        if n:
            yield i + 1, n / sum(deck), deck[:i] + (n - 1,) + deck[i + 1 :]


@cache
def stand(player, house, soft, deck):
    if house >= 17:
        return float(house > 21 or player > house) - float(player < house <= 21)
    return sum(
        p * stand(player, *draw(house, soft, card), rest)
        for card, p, rest in next_cards(deck)
    )


@cache
def values(total, deck):
    # Fixed dealer 10, player starts hard 16. A hit can never create a usable ace.
    hit = sum(
        p * (-1 if total + card > 21 else max(values(total + card, rest)))
        for card, p, rest in next_cards(deck)
    )
    return stand(total, 10, False, deck), hit


def probe(history):
    counts = Counter(CARDS * 4)
    counts.subtract((10, 6, 10, *history))
    if min(counts.values()) < 0:
        raise ValueError("impossible observed cards")
    return values(16, tuple(counts[i] for i in range(1, 11)))


if __name__ == "__main__":
    for history in [(10,) * 12, (2, 3, 4) * 4]:
        stand_ev, hit_ev = probe(history)
        print(f"seen={history} stand={stand_ev:.5f} hit={hit_ev:.5f}")
