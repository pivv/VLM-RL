"""Simulated blackjack, IID draws, net profit measured in initial betting units."""

from dataclasses import dataclass
from random import Random

from ..rollout import Outcome


def score(hand):
    total = sum(hand)
    soft = 1 in hand and total <= 11
    return total + 10 * soft, soft


class BasicBlackjack:
    def __init__(self):
        self.rng = Random()

    def draw(self):
        return min(self.rng.randint(1, 13), 10)

    def observation(self):
        total, soft = score(self.hand)
        return total, self.upcard, int(soft)

    def reset(self, seed):
        self.rng.seed(seed)
        self.hand = (self.draw(), self.draw())
        self.upcard = self.draw()
        return self.observation()

    def snapshot(self):
        return self.hand, self.upcard, self.rng.getstate()

    def restore(self, snapshot, *, seed=None):
        self.hand, self.upcard, state = snapshot
        if seed is None:
            self.rng.setstate(state)
        else:
            self.rng.seed(seed)
        return self.observation()

    def valid_action(self, action):
        return type(action) is int and action in (0, 1)

    def step(self, action):
        if not self.valid_action(action):
            raise ValueError("expected stand (0) or hit (1)")
        if action == 1:
            self.hand += (self.draw(),)
            bust = score(self.hand)[0] > 21
            return Outcome(self.observation(), -float(bust), terminated=bust)

        # Draw the hidden card only at showdown. Draws are IID with replacement.
        dealer = (self.upcard, self.draw())
        while score(dealer)[0] < 17:
            dealer += (self.draw(),)
        player, house = score(self.hand)[0], score(dealer)[0]
        reward = 1 if house > 21 or player > house else -int(player < house)
        return Outcome(self.observation(), float(reward), terminated=True)


STAND, HIT, DOUBLE, SPLIT, SURRENDER, INSURE, DECLINE = range(7)
ACTIONS = {
    name: i
    for i, name in enumerate(
        ("stand", "hit", "double_down", "split", "surrender", "insure", "decline")
    )
}
NAMES = tuple(ACTIONS)


@dataclass(frozen=True)
class RoundView:
    upcard: int
    hands: tuple[tuple[int, ...], ...]
    bets: tuple[int, ...]
    active: int
    insured: bool
    legal: tuple[int, ...]


class Blackjack:
    """S17, US peek, 3:2 natural, late surrender, DAS, up to four hands.

    Draw the dealer hole card when needed. Conditioning on a failed peek
    lets counterfactual continuations resample without exposing private cards.
    """

    def __init__(self):
        self.rng = Random()

    def draw(self):
        return min(self.rng.randint(1, 13), 10)

    def reset(self, seed):
        self.rng.seed(seed)
        self.hands = [(self.draw(), self.draw())]
        self.bets = [1]
        self.active = 0
        self.upcard = self.draw()
        self.insurance_offer = self.upcard == 1
        self.insured = False
        self.done = False
        self.dealer_natural = self.upcard == 10 and self.draw() == 1
        return self.observation()

    @property
    def natural(self):
        return (
            len(self.hands) == 1
            and len(self.hands[0]) == 2
            and score(self.hands[0])[0] == 21
        )

    def _legal(self):
        if self.done:
            return ()
        if self.insurance_offer:
            return (INSURE, DECLINE)
        if self.dealer_natural or self.natural:
            # reset() returns an observation, so automatic settlements use a forced step.
            return (STAND,)
        hand = self.hands[self.active]
        actions = [STAND, HIT]
        if len(hand) == 2:
            actions.append(DOUBLE)
            if hand[0] == hand[1] and len(self.hands) < 4:
                actions.append(SPLIT)
            if len(self.hands) == 1:
                actions.append(SURRENDER)
        return tuple(actions)

    def observation(self):
        return RoundView(
            self.upcard,
            tuple(self.hands),
            tuple(self.bets),
            self.active,
            self.insured,
            self._legal(),
        )

    def snapshot(self):
        return self.observation(), self.dealer_natural, self.rng.getstate()

    def restore(self, snapshot, *, seed=None):
        view, self.dealer_natural, state = snapshot
        self.hands = list(view.hands)
        self.bets = list(view.bets)
        self.upcard = view.upcard
        self.active = view.active
        self.insured = view.insured
        self.insurance_offer = INSURE in view.legal
        self.done = not view.legal
        if seed is None:
            self.rng.setstate(state)
        else:
            self.rng.seed(seed)
        return self.observation()

    def valid_action(self, action):
        return type(action) is int and action in self._legal()

    def _settle(self, profit):
        self.done = True
        insurance = (1.0 if self.dealer_natural else -0.5) if self.insured else 0.0
        return Outcome(self.observation(), float(profit) + insurance, terminated=True)

    def _showdown(self):
        players = [score(hand)[0] for hand in self.hands]
        if min(players) > 21:
            return self._settle(-sum(self.bets))
        hole = self.draw()
        while (self.upcard, hole) in ((1, 10), (10, 1)):
            hole = self.draw()
        dealer = (self.upcard, hole)
        while score(dealer)[0] < 17:
            dealer += (self.draw(),)
        house = score(dealer)[0]
        profit = 0
        for total, bet in zip(players, self.bets, strict=True):
            if total > 21 or total < house <= 21:
                profit -= bet
            elif house > 21 or total > house:
                profit += bet
        return self._settle(profit)

    def _advance(self):
        while self.active + 1 < len(self.hands):
            self.active += 1
            self.hands[self.active] += (self.draw(),)
            if score(self.hands[self.active])[0] < 21:
                return Outcome(self.observation(), 0.0)
        return self._showdown()

    def step(self, action):
        if not self.valid_action(action):
            raise ValueError(f"illegal blackjack action {action!r}")
        if self.insurance_offer:
            self.insured = action == INSURE
            self.insurance_offer = False
            self.dealer_natural = self.draw() == 10
        if self.dealer_natural:
            return self._settle(0 if self.natural else -1)
        if self.natural:
            return self._settle(1.5)
        if action in (INSURE, DECLINE):
            return Outcome(self.observation(), 0.0)
        if action == SURRENDER:
            return self._settle(-0.5)
        i = self.active
        if action == SPLIT:
            card = self.hands[i][0]
            self.hands[i] = (card, self.draw())
            self.hands.insert(i + 1, (card,))
            self.bets.insert(i + 1, 1)
            if card == 1:  # Both split aces get exactly one card, with no resplit.
                self.hands[i + 1] += (self.draw(),)
                self.active += 1
                return self._advance()
            if score(self.hands[i])[0] == 21:
                return self._advance()
            return Outcome(self.observation(), 0.0)
        if action in (DOUBLE, HIT):
            self.hands[i] += (self.draw(),)
            if action == DOUBLE:
                self.bets[i] = 2
            elif score(self.hands[i])[0] < 21:
                return Outcome(self.observation(), 0.0)
        return self._advance()
