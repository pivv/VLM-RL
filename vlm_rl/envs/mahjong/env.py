"""Single-seat RL interface over the four-seat event protocol."""

from collections.abc import Callable
from copy import deepcopy
from dataclasses import dataclass
from random import Random

from ...rollout import Outcome
from .board import MahjongBoard
from .game import MahjongGame
from .history import EMPTY, Histories, finish_hand
from .rules import rules_for


@dataclass(frozen=True)
class Choice:
    kind: str
    tiles: tuple[int, ...] = ()


@dataclass(frozen=True)
class PublicSeat:
    discards: tuple[int, ...]
    called: tuple[bool, ...]
    reach_discards: tuple[bool, ...]
    melds: tuple[tuple[str, int, int, tuple[int, ...]], ...]
    reached: bool
    double_riichi: bool = False
    ippatsu: bool = False


@dataclass(frozen=True)
class PublicMove:
    seat: int
    kind: str
    tiles: tuple[int, ...]
    drawn: bool = False
    called: int = -1
    source: int = -1


@dataclass(frozen=True)
class WinOffer:
    # Gross points before honba, deposits and any unrevealed ura.
    points: int
    fu: int
    yaku: tuple[int, ...]
    values: tuple[int, ...]
    # Single winner, before any unrevealed ura. Includes honba and deposits.
    source: int = -1
    payments: tuple[int, ...] = ()
    ends: bool = False
    ura_possible: bool = False


@dataclass(frozen=True)
class Observation:
    seat: int
    game_type: int
    round_index: int
    dealer: int
    honba: int
    sticks: int
    scores: tuple[int, ...]
    remaining: int
    indicators: tuple[int, ...]
    seats: tuple[PublicSeat, ...]
    hand: tuple[int, ...]
    choices: tuple[Choice, ...]
    drawn: bool = False
    history: tuple[PublicMove, ...] = ()
    rules: str = "tenhou"
    previous: Histories = EMPTY
    win: WinOffer | None = None
    furiten: bool = False
    temp_furiten: bool = False


@dataclass
class Snapshot:
    game: MahjongGame
    board: MahjongBoard
    seat: int
    offer: tuple | None
    opponent_rng: Random
    accepted_wins: tuple = ()
    history: tuple[PublicMove, ...] = ()
    previous: Histories = EMPTY

    def finish_hand(self):
        self.previous = finish_hand(self.previous, self.history)


def public_seat(player):
    melds = tuple(
        (kind, int(source), int(called), tuple(map(int, tiles)))
        for kind, source, called, tiles in zip(
            player.cumulative_melds_type,
            player.cumulative_melds_from_who,
            player.cumulative_melds_called,
            player.cumulative_melds,
            strict=True,
        )
    )
    return PublicSeat(
        tuple(map(int, player.thrown)),
        tuple(player.thrown_is_called),
        tuple(player.thrown_is_reached),
        melds,
        player.is_reached,
        bool(player.is_double_reached),
        bool(player.is_ippatsu),
    )


def options(board, seat, offer, *, ready=None):
    """Map compact action indices to public choices and private input events."""
    if offer is None:
        return
    player = board.players[seat]
    if offer[0] == "defg":
        hand = player.hand
        for i, tile in enumerate(hand):
            if tile in offer[2] or (player.is_reached and i != len(hand) - 1):
                continue
            discard = ("defg", seat, tile, None)
            yield Choice("discard", (int(tile),)), [discard]
            if player.is_reach_available and (
                ready[i]
                if ready is not None
                else board.compute_hand_is_tenpai(hand[:i] + hand[i + 1 :])
            ):
                yield Choice("riichi", (int(tile),)), [("reach", seat, 1), discard]
        return
    yield Choice("pass"), []
    if offer[0] == "n":
        for meld in offer[3]:
            yield Choice(offer[1], tuple(map(int, meld[2]))), [(*offer[:3], meld)]
    elif offer[0] == "agari":
        kind = "tsumo" if offer[2][0] == seat else "ron"
        yield Choice(kind, (int(board.agari_tile),)), [offer]
    elif offer[:2] == ("ryuukyoku", "yao9"):
        yield Choice("yao9"), [offer[:2]]
    else:
        raise ValueError("unknown player offer")


def random_opponent(obs: Observation, rng: Random) -> int:
    """Take wins, otherwise sample uniformly over the current offer."""
    if obs.choices[-1].kind in ("ron", "tsumo"):
        return len(obs.choices) - 1
    return rng.randrange(len(obs.choices))


def decision_view(
    board: MahjongBoard, seat: int, offer, history=(), previous=EMPTY, *, ready=None
):
    """Expose only the acting seat's information. Keep events in the adapter."""
    if seat not in range(4) or board.players[seat].hand is None:
        raise ValueError("expected a seat with a known hand")
    choices = tuple(options(board, seat, offer, ready=ready))
    win = None
    if offer and offer[0] == "agari" and len(offer[2]) == 6:
        source, basic, fu, style, types, values = offer[2]
        # The local engine computes this offer before asking for a decision.
        # Settlement (including ura) happens only after every player responds.
        if basic > 0 and 53 not in types:
            points = int(board.compute_score(seat, source, basic, False)[seat]) * 100
            payment = board.win_payments(seat, source, basic, types, values, first=True)
            dealer_win = seat == board.oya
            ends = board.ends_after_win(
                board.player_scores + payment,
                board.current_round + int(not dealer_win),
                board.combo + 1 if dealer_win else 0,
                board.oya,
            )
            win = WinOffer(
                points,
                int(fu),
                tuple(map(int, types)),
                tuple(map(int, values)),
                int(source),
                tuple(map(int, payment)),
                ends,
                bool(
                    board.players[seat].is_reached
                    and style == "yaku"
                    and sum(values) < 13
                ),
            )
    # The engine pre-marks a missed ron while queuing simultaneous offers.
    # A legal ron is presented BEFORE this player has actually declined it.
    player = board.players[seat]
    can_ron = any(c.kind == "ron" for c, _ in choices)
    obs = Observation(
        seat,
        board.game_type,
        board.current_round,
        board.oya,
        board.combo,
        board.reach_stick,
        tuple(map(int, board.player_scores)),
        board.remain_tile_num,
        tuple(map(int, board.dora_indicators)),
        tuple(map(public_seat, board.players)),
        tuple(map(int, board.players[seat].hand)),
        tuple(c for c, _ in choices),
        bool(board.players[seat].last_tsumoed),
        history,
        board.rules.name,
        previous,
        win,
        bool(player.is_furiten and not can_ron),
        bool(player.is_temp_furiten and not can_ron),
    )
    return obs, tuple(events for _, events in choices)


class LocalDecisions:
    """Shared decision handling for local single-seat and four-seat matches."""

    _state: Snapshot
    _events: tuple

    def _responses(self, offer, events):
        # Capture public actions before the engine reorders the hand. Private
        # passes and outstanding responses to a simultaneous win stay hidden.
        state = self._state
        if events and events[-1][0] == "defg":
            _, seat, tile, _ = events[-1]
            player = state.board.players[seat]
            kind = "riichi" if events[0][0] == "reach" else "discard"
            drawn = bool(player.last_tsumoed and player.hand[-1] == tile)
            state.history += (PublicMove(seat, kind, (int(tile),), drawn),)
        elif events and events[0][0] == "n":
            _, kind, seat, (source, called, tiles) = events[0]
            state.history += (
                PublicMove(seat, kind, tuple(map(int, tiles)), False, called, source),
            )
        # Collect every seat's ron decision before settling the discard.
        if offer[0] != "agari":
            return events
        state.accepted_wins += tuple(events)
        if state.game.events and state.game.events[0][0] == "agari":
            return []
        wins = state.accepted_wins
        state.accepted_wins = ()
        return wins

    def valid_action(self, action):
        return type(action) is int and 0 <= action < len(self._events)


class MahjongEnv(LocalDecisions):
    """A full match. Actions index the current observation's ordered choices.

    Opponent callbacks are pure functions of a seat view and the supplied RNG.
    One step advances through automatic events and other seats to our next offer.
    """

    def __init__(
        self,
        game_type=169,
        seat=0,
        opponent: Callable[[Observation, Random], int] = random_opponent,
        *,
        rules="tenhou",
    ):
        if seat not in range(4):
            raise ValueError("expected a seat from 0 to 3")
        self.rules = rules_for(rules).name
        self.game_type = game_type
        self.seat = seat
        self.opponent = opponent

    def reset(self, seed, *, previous=EMPTY):
        game = MahjongGame(self.game_type, seed=seed, rules=self.rules)
        self._state = Snapshot(
            game,
            game.get_init_board(),
            self.seat,
            None,
            Random(seed),
            previous=previous,
        )
        return self._advance([("init",)])

    def _decision(self, offer):
        self._state.offer = offer
        obs, self._events = decision_view(
            self._state.board,
            self.seat,
            offer,
            self._state.history,
            self._state.previous,
        )
        return obs

    def _other(self, seat, offer):
        obs, events = decision_view(
            self._state.board, seat, offer, self._state.history, self._state.previous
        )
        index = self.opponent(obs, self._state.opponent_rng)
        if type(index) is not int or not 0 <= index < len(events):
            raise ValueError("invalid opponent action")
        return events[index]

    def _advance(self, events):
        state = self._state
        while True:
            seat, _, offer = state.game.get_next_state(state.board, events)
            if seat == -2 or seat == self.seat:
                return self._decision(offer)
            if seat == -1:
                # Declaration is resolved jointly with its legal discard.
                if offer[0] in ("init", "owari"):
                    state.finish_hand()
                if offer[0] == "init":
                    state.history = ()
                events = [] if offer[0] == "reach" and offer[2] == 1 else [offer]
            else:
                events = self._responses(offer, self._other(seat, offer))

    def step(self, action):
        if not self.valid_action(action):
            raise ValueError("action must index an available choice")
        obs = self._advance(self._responses(self._state.offer, self._events[action]))
        points = self._state.board.owari_points
        return Outcome(
            obs,
            0.0 if points is None else float(points[self.seat]),
            terminated=points is not None,
        )

    def snapshot(self):
        return deepcopy(self._state)

    def restore(self, snapshot, *, seed=None):
        if (
            snapshot.seat != self.seat
            or snapshot.game.game_type != self.game_type
            or snapshot.game.rules != self.rules
        ):
            raise ValueError("snapshot belongs to another seat, game type or ruleset")
        self._state = deepcopy(snapshot)
        if seed is not None:
            game = self._state.game
            game.rng.seed(seed)
            game.rng.shuffle(game.mahjong_tiles[game.tile_index :])
            self._state.opponent_rng.seed(seed)
        return self._decision(self._state.offer)
