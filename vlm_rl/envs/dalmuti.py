"""DalmutiSolver's rank/count game adapted for public observations and branching.

Player IDs stay fixed. The clockwise order changes with social rank. All card
values use the printed ranks (1..12) and 13 for Jesters.
"""

from collections import Counter
from collections.abc import Callable
from copy import deepcopy
from dataclasses import dataclass
from itertools import combinations
from random import Random

from ..rollout import Outcome

JESTER = 13
DECK = tuple(r for r in range(1, 13) for _ in range(r)) + (JESTER, JESTER)


@dataclass(frozen=True)
class Action:
    kind: str
    cards: tuple[int, ...] = ()


PASS = Action("pass")
DECLARE = Action("revolution")
DECLINE = Action("decline")


@dataclass(frozen=True)
class Event:
    player: int
    action: Action


@dataclass(frozen=True)
class Observation:
    seat: int
    hand_number: int
    total_hands: int
    order: tuple[int, ...]
    scores: tuple[int, ...]
    hand: tuple[int, ...]
    sizes: tuple[int, ...]
    finished: tuple[int, ...]
    table: tuple[int, ...]
    last_player: int | None
    passes: int
    history: tuple[Event, ...]
    given: tuple[int, ...]
    received: tuple[int, ...]
    choices: tuple[Action, ...]
    stripped: bool = False
    trick_leader: int | None = None


def plays(hand: tuple[int, ...], table: tuple[int, ...]) -> tuple[Action, ...]:
    """Enumerate physical multisets once. A wild set needs a natural anchor."""
    counts = Counter(hand)
    jokers = counts[JESTER]
    choices = []
    if table:
        choices.append(PASS)
    else:
        # Solver convention: Jesters alone can lead as a 13 single or pair.
        for n in range(1, jokers + 1):
            choices.append(Action("play", (JESTER,) * n))
    for rank, count in sorted(counts.items()):
        if rank == JESTER or (table and rank >= table[0]):
            continue
        for wild in range(jokers + 1):
            amounts = (len(table) - wild,) if table else range(1, count + 1)
            for n in amounts:
                if 1 <= n <= count:
                    choices.append(Action("play", (rank,) * n + (JESTER,) * wild))
    return tuple(choices)


def _validate(players, hands, stripped):
    if type(players) is not int or players not in range(4, 9):
        raise ValueError("expected 4 to 8 players")
    if type(hands) is not int or hands < 1:
        raise ValueError("expected a positive hand count")
    if stripped and players > 5:
        raise ValueError("the reduced deck is for 4 or 5 players")


class DalmutiGame:
    """One legal decision per step, including voluntary revolution and tax choices."""

    def __init__(
        self, players=6, *, seed: int, hands=1, stripped=False, first_revolution=False
    ):
        _validate(players, hands, stripped)
        self.players = players
        self.total_hands = hands
        self.first_revolution = first_revolution
        self.stripped = stripped
        highest = players + 6 if stripped else 12
        self.deck = tuple(r for r in DECK if r <= highest or r == JESTER)
        self.rng = Random(seed)
        # A uniformly random permutation has the same distribution as drawing
        # for initial class with tied players redrawing.
        self.order = tuple(self.rng.sample(range(players), players))
        self.scores = [0] * players
        self.hand_number = 0
        self._deal()

    def _deal(self):
        self.hand_number += 1
        deck = list(self.deck)
        self.rng.shuffle(deck)
        self.hands = [()] * self.players
        for i, player in enumerate(self.order):
            self.hands[player] = tuple(sorted(deck[i :: self.players]))
        self.trick_leader = None
        self.history = []
        self.finished = []
        self.given = [()] * self.players
        self.received = [()] * self.players
        self.table = ()
        self.last_player = None
        self.passes = 0
        self._pending = None
        automatic = self.first_revolution and self.hand_number == 1
        for player, cards in enumerate(self.hands):
            if cards.count(JESTER) == 2 and (not automatic or player == self.order[-1]):
                self.turn = player
                self.choices = (DECLINE, DECLARE)
                return
        self._before_tax()

    def _before_tax(self):
        if self.first_revolution and self.hand_number == 1:
            self._lead(self.order[0])
        else:
            self._ask_tax(0)

    def _ask_tax(self, position):
        self.turn = self.order[position]
        options = sorted(set(combinations(self.hands[self.turn], 2 - position)))
        self.choices = tuple(Action("tax", cards) for cards in options)

    def _exchange(self, cards):
        if self._pending is None:
            # Both choices refer to the pre-exchange hands. The second player
            # cannot observe the first player's selection.
            self._pending = cards
            self._ask_tax(1)
            return
        for i, outgoing in enumerate((self._pending, cards)):
            high, low = self.order[i], self.order[-1 - i]
            best = self.hands[low][: len(outgoing)]
            self.given[high] = self.received[low] = outgoing
            self.given[low] = self.received[high] = best
            self._remove(high, outgoing)
            self.hands[high] = tuple(sorted(self.hands[high] + best))
            self.hands[low] = tuple(sorted(self.hands[low][len(best) :] + outgoing))
        self._pending = None
        self._lead(self.order[0])

    def _remove(self, player, cards):
        hand = list(self.hands[player])
        for card in cards:
            hand.remove(card)
        self.hands[player] = tuple(hand)

    def _lead(self, player):
        self.trick_leader = player
        self.last_player = None
        self.passes = 0
        self.table = ()
        self.turn = player
        self.choices = plays(self.hands[player], ())

    def _next(self, player):
        i = self.order.index(player)
        for seat in self.order[i + 1 :] + self.order[:i]:
            if self.hands[seat]:
                return seat
        raise RuntimeError("no active opponent")

    def _settle(self):
        self.finished.append(self._next(self.turn))
        for place, seat in enumerate(self.finished, start=1):
            self.scores[seat] += self.players - place
        if self.hand_number == self.total_hands:
            self.turn = None
            self.choices = ()
        else:
            self.order = tuple(self.finished)
            self._deal()

    def valid_action(self, index):
        return type(index) is int and 0 <= index < len(self.choices)

    def play(self, index: int):
        if not self.valid_action(index):
            raise ValueError("expected an index in the current legal actions")
        action = self.choices[index]
        player = self.turn
        if action == DECLINE:
            self._before_tax()
            return
        if action.kind == "tax":
            self._exchange(action.cards)
            return
        self.history.append(Event(player, action))
        if action == DECLARE:
            if player == self.order[-1]:
                self.order = self.order[::-1]
            self._lead(self.order[0])
            return
        if action == PASS:
            self.passes += 1
            # If the last set emptied its owner's hand, *every* remaining
            # player must get a chance to beat it, including the last one.
            active = self.players - len(self.finished)
            still_in = bool(self.hands[self.last_player])
            if self.passes == active - int(still_in):
                self._lead(
                    self.last_player if still_in else self._next(self.last_player)
                )
                return
        else:
            self._remove(player, action.cards)
            self.table = action.cards
            self.last_player = player
            self.passes = 0
            if not self.hands[player]:
                self.finished.append(player)
                if len(self.finished) == self.players - 1:
                    self._settle()
                    return
        self.turn = self._next(player)
        self.choices = plays(self.hands[self.turn], self.table)

    def observe(self, seat: int) -> Observation:
        if type(seat) is not int or seat not in range(self.players):
            raise ValueError("unknown seat")
        return Observation(
            seat,
            self.hand_number,
            self.total_hands,
            self.order,
            tuple(self.scores),
            self.hands[seat],
            tuple(map(len, self.hands)),
            tuple(self.finished),
            self.table,
            self.last_player,
            self.passes,
            tuple(self.history),
            self.given[seat],
            self.received[seat],
            self.choices if seat == self.turn else (),
            self.stripped,
            self.trick_leader,
        )


def random_opponent(obs: Observation, rng: Random) -> int:
    return rng.randrange(len(obs.choices))


@dataclass
class Snapshot:
    game: DalmutiGame
    seat: int
    opponent_rng: Random


class DalmutiEnv:
    """One learner decision per step. Rewards are official optional scoring points."""

    def __init__(
        self,
        players=6,
        *,
        seat=0,
        hands=1,
        stripped=False,
        first_revolution=False,
        opponent: Callable[[Observation, Random], int] = random_opponent,
    ):
        _validate(players, hands, stripped)
        if type(seat) is not int or not 0 <= seat < players:
            raise ValueError("invalid learner seat")
        self.seat = seat
        self.opponent = opponent
        self.config = {
            "players": players,
            "hands": hands,
            "stripped": stripped,
            "first_revolution": first_revolution,
        }

    def reset(self, seed):
        self._state = Snapshot(
            DalmutiGame(seed=seed, **self.config), self.seat, Random(seed ^ 0xDA1)
        )
        return self._advance()

    def _advance(self):
        game = self._state.game
        while game.turn is not None and game.turn != self.seat:
            game.play(self.opponent(game.observe(game.turn), self._state.opponent_rng))
        return game.observe(self.seat)

    def valid_action(self, action):
        return self._state.game.valid_action(action)

    def step(self, action):
        game = self._state.game
        before = game.scores[self.seat]
        game.play(action)
        obs = self._advance()
        return Outcome(
            obs, float(obs.scores[self.seat] - before), terminated=game.turn is None
        )

    def snapshot(self):
        return deepcopy(self._state)

    def restore(self, snapshot, *, seed=None):
        g = snapshot.game
        if (
            snapshot.seat != self.seat
            or g.players != self.config["players"]
            or g.total_hands != self.config["hands"]
            or g.first_revolution != self.config["first_revolution"]
            or g.stripped != self.config["stripped"]
        ):
            raise ValueError("incompatible Dalmuti snapshot")
        self._state = deepcopy(snapshot)
        if seed is not None:
            self._state.game.rng.seed(seed)
            self._state.opponent_rng.seed(seed ^ 0xDA1)
        return self._state.game.observe(self.seat)
