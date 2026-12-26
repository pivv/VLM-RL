"""Event protocol compatible with the four-seat game in japanese-mahjong-ai."""

import numpy as np

from .board import MahjongBoard
from .constants import NUM_STARTING_HAND_TILE, NUM_TILE, NUM_TILE_TYPE
from .rules import rules_for

MODES = frozenset(
    (
        "self_play",
        "virtual_play",
        "blind_play",
        "log_self_play",
        "log_debug_play",
        "log_play",
    )
)
AUTOMATIC = frozenset(("tuvw", "dora", "agari", "ryuukyoku"))
NOTIFICATIONS = frozenset(("un", "bye", "dora", "reach", "owari"))
EVENTS = AUTOMATIC | NOTIFICATIONS | {"init", "n", "defg"}


class MahjongGame:
    """Own one wall and an ordered queue of offered decisions.

    A declined offer consumes an empty input batch. An accepted transition
    supersedes the remaining offers, except for notifications and multiple wins.
    """

    def __init__(
        self,
        game_type=169,
        play_mode="self_play",
        *,
        seed=None,
        wall_transform=None,
        rules="tenhou",
    ):
        if play_mode not in MODES or game_type & 16:
            raise ValueError("expected a supported mode and a four-player game")
        self.rules = rules_for(rules).name
        self.game_type = game_type
        self.play_mode = play_mode
        # RandomState deliberately preserves the old numpy.random.shuffle stream.
        self.wall_transform = wall_transform
        self.rng = np.random.RandomState(seed)
        self._reset()

    def _reset(self):
        self.mahjong_tiles = (
            np.arange(NUM_TILE) if self.play_mode == "self_play" else None
        )
        self.tile_index = 0
        self.events = []
        self.event_agaris = []
        self.settlements = {}

    def get_init_board(self):
        self._reset()
        return MahjongBoard(
            self.game_type, self.play_mode, rng=self.rng, rules=self.rules
        )

    @staticmethod
    def get_game_ended(mahjong_board, iplayer):
        return mahjong_board.owari_points is not None

    def is_post_processing_event(self, event):
        if event[0] == "init":
            return self.play_mode == "self_play"
        return self.play_mode in ("self_play", "virtual_play") and event[0] in AUTOMATIC

    @staticmethod
    def is_no_output_event(event):
        return event[0] in NOTIFICATIONS

    @staticmethod
    def get_current_player_from_event(event):
        if event[0] in ("defg", "agari"):
            return event[1]
        if event[0] == "n" or event[:2] == ("ryuukyoku", "yao9"):
            return event[2]
        return -1

    def _draw(self, board):
        if self.play_mode == "virtual_play":
            return self.get_virtual_tile(board)
        tile = self.mahjong_tiles[self.tile_index]
        self.tile_index += 1
        return tile

    def post_process_event(self, mahjong_board, event):
        kind = event[0]
        if not self.is_post_processing_event(event):
            raise ValueError(f"{kind} is not automatic in {self.play_mode}")
        if kind == "init":
            shuffled = self.__dict__.pop("_shuffled", None)
            if shuffled is None:
                self.rng.shuffle(self.mahjong_tiles)
            else:
                self.mahjong_tiles[:] = shuffled
            if self.wall_transform is not None:
                self.wall_transform(self.mahjong_tiles, self.rng)
            self.tile_index = 1 + 4 * NUM_STARTING_HAND_TILE
            hands = self.mahjong_tiles[1 : self.tile_index].reshape(4, -1).tolist()
            return ("init", False, [self.mahjong_tiles[0]], hands, *(None,) * 7)
        if kind in ("tuvw", "dora"):
            return (*event, self._draw(mahjong_board))
        if kind == "agari":
            count = len(mahjong_board.dora_indicators)
            # All winners on the same discard see the same hidden indicators.
            if self.play_mode == "self_play":
                hidden = self.mahjong_tiles[
                    self.tile_index : self.tile_index + count
                ].tolist()
            else:
                hidden = [self._draw(mahjong_board) for _ in range(count)]
            return (*event, hidden)
        if self.play_mode == "virtual_play" and event == ("ryuukyoku", ""):
            ready = self.compute_virtual_tenpai_players(mahjong_board)
            return (
                *event,
                mahjong_board.compute_ryuukyoku_scores(ready),
                mahjong_board.oya in ready,
            )
        return (*event, *(None,) * (4 - len(event)))

    def _settle(self, board, transition=None):
        self.events = board.process_agari(
            self.event_agaris,
            settlements=self.settlements,
            native=transition.settlement if transition else None,
        )
        self.event_agaris.clear()

    def get_next_state(self, mahjong_board, events, *, transition=None):
        """Return (seat, board, offer). -1 is automatic or idle, -2 is terminal."""
        simulated = self.play_mode in ("self_play", "virtual_play")
        for raw in events:
            kind = raw[0]
            if kind not in EVENTS:
                raise ValueError(f"unknown event {kind!r}")
            event = (
                self.post_process_event(mahjong_board, raw)
                if self.is_post_processing_event(raw)
                else raw
            )
            if kind == "agari":
                self.event_agaris.append(event)
                self.events = []
                continue
            if self.event_agaris:
                if simulated:
                    raise ValueError("submit simultaneous wins in a separate batch")
                self._settle(mahjong_board)
            if kind == "owari":
                mahjong_board.process_owari()
                return -2, mahjong_board, None
            if kind == "init":
                self.settlements = {}
            if kind == "defg" and transition is not None:
                offers = mahjong_board.process_defg(event, transition=transition)
            elif kind == "n" and transition is not None and transition.meld is not None:
                offers = mahjong_board.process_n(event, meld=transition.meld)
            elif (
                kind == "tuvw"
                and transition is not None
                and transition.draw is not None
            ):
                offers = mahjong_board.process_tuvw(event, draw=transition.draw)
                from . import latency

                timer = latency.current()
                if timer and timer.phase:
                    timer.native["draws"] += 1
            else:
                offers = getattr(mahjong_board, "process_" + kind)(event)
            if kind not in NOTIFICATIONS:
                self.events = offers

        if simulated and self.event_agaris and not self.events:
            self._settle(mahjong_board, transition)
        if not self.events:
            return -1, mahjong_board, ("",)
        offer = self.events.pop(0)
        return self.get_current_player_from_event(offer), mahjong_board, offer

    def set_virtual_params(
        self, iplayer, remain_tile_type_nums, prob_tenpai_all, ypred_my_hand_all
    ):
        self.my_player = iplayer
        self.remain_tile_type_nums = remain_tile_type_nums
        self.prob_tenpai_all = prob_tenpai_all
        self.ypred_my_hand_all = ypred_my_hand_all

    def get_virtual_tile(self, mahjong_board):
        counts = np.copy(self.remain_tile_type_nums)
        for offset in (1, 2, 3):
            seat = (self.my_player + offset) % 4
            player = mahjong_board.players[seat]
            weights = self.ypred_my_hand_all[offset]
            probs = weights / np.sum(weights)
            melds = sum(
                map(
                    len,
                    (
                        player.chis,
                        player.pons,
                        player.daiminkans,
                        player.chakans,
                        player.ankans,
                    ),
                )
            )
            for _ in range(13 - 3 * melds):
                tile = self.rng.choice(NUM_TILE_TYPE, p=probs)
                if counts[tile] > 0:
                    counts[tile] -= 1
        return (
            self.rng.choice(
                NUM_TILE_TYPE, p=counts.astype("float32") / float(np.sum(counts))
            )
            * 4
            + 1
        )

    def compute_virtual_tenpai_players(self, mahjong_board):
        ready = []
        for seat in range(4):
            if seat == self.my_player:
                tenpai = mahjong_board.check_player_is_tenpai(seat)
            else:
                tenpai = (
                    self.rng.random_sample()
                    < self.prob_tenpai_all[(seat - self.my_player) % 4]
                )
            if tenpai:
                ready.append(seat)
        return ready
