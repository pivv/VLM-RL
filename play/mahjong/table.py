"""A turn-by-turn presentation adapter, independent of the PPO training loop."""

from dataclasses import asdict
from random import Random

import torch

from vlm_rl.envs.mahjong import MahjongGame
from vlm_rl.envs.mahjong.env import LocalDecisions, Snapshot, decision_view, public_seat
from vlm_rl.envs.mahjong.history import EMPTY


class Table(LocalDecisions):
    seats = 4
    _decision_view = staticmethod(decision_view)

    def __init__(
        self,
        models,
        seed,
        game_type=161,
        *,
        wall_transform=None,
        rules="tenhou",
        previous=EMPTY,
        player_history=None,
        defer_deal=False,
    ):
        self.game_type = game_type
        self.player_history = player_history
        game = MahjongGame(
            game_type, seed=seed, wall_transform=wall_transform, rules=rules
        )
        self._state = Snapshot(
            game, game.get_init_board(), 0, None, Random(seed), previous=previous
        )
        self.board = self._state.board
        self.models = models
        self.log = []
        if not defer_deal:
            self.deal()

    @property
    def previous(self):
        """Completed hands by absolute seat. A new match must explicitly remap players."""
        return self._state.previous

    def deal(self):
        self._state.history = ()
        self.phase = "play"
        self.result = None
        self.start_scores = self.scores()
        self.round = self.board.current_round
        self.dealer = self.board.oya
        self.honba = self.board.combo
        self.log = []
        self.advance([("init",)])
        if self.player_history is not None:
            self.player_history.begin(self.observation)

    def scores(self):
        return [int(s) * 100 for s in self.board.player_scores]

    def advance(self, events, *, transition=None):
        s = self._state
        draw = None
        while True:
            # Capture the actual settlement event. A last-discard ron can
            # supersede a queued draw even when the wall is empty.
            if events and events[0][0] == "ryuukyoku":
                draw = events[0][1] or "exhaustive"
            if transition is None:
                seat, _, offer = s.game.get_next_state(self.board, events)
            else:
                seat, _, offer = s.game.get_next_state(
                    self.board, events, transition=transition
                )
            if seat >= 0:
                self.turn = seat
                s.offer = offer
                self.observation, self._events = self._decision_view(
                    self.board,
                    seat,
                    offer,
                    s.history,
                    s.previous,
                    ready=transition.draw.ready
                    if transition is not None
                    and transition.draw is not None
                    and seat == transition.draw.seat
                    and offer[0] == "defg"
                    else None,
                )
                self.choices = self.observation.choices
                return
            if offer[0] in ("init", "owari"):
                s.finish_hand()
                self.turn = None
                if offer[0] == "owari":
                    s.game.get_next_state(self.board, [offer])
                    self.phase = "end"
                else:
                    self.phase = "round"
                wins = (
                    []
                    if draw
                    else [e for e in self.log if e["kind"] in ("ron", "tsumo")]
                )
                # Publish only after all responses have been collected. Never
                # attach concealed hands or ura to the in-progress action log.
                details = []
                for win in wins:
                    seat = win["seat"]
                    tile = win["tiles"][0]
                    concealed = [
                        int(t) for t in self.board.players[seat].hand if t != tile
                    ]
                    details.append(
                        win | s.game.settlements[seat] | {"concealed": concealed}
                    )
                self.result = {
                    "draw": draw,
                    "tenpai": self.board.compute_tenpai_players()
                    if draw in ("exhaustive", "nm")
                    else [],
                    "nagashi": self.board.compute_nm_players() if draw == "nm" else [],
                    "wins": details,
                    "next_round": None
                    if self.phase == "end"
                    else self.board.current_round,
                    "next_honba": self.board.combo,
                    "ura": list(map(int, self.board.uradora_indicators))
                    if any(self.board.players[w["seat"]].is_reached for w in wins)
                    else [],
                    "delta": [
                        v - p
                        for v, p in zip(self.scores(), self.start_scores, strict=True)
                    ],
                    "points": None
                    if self.phase == "round"
                    else [float(v) for v in self.board.owari_points],
                }
                return
            events = [] if offer[0] == "reach" and offer[2] == 1 else [offer]

    @torch.inference_mode()
    def suggest(self):
        from .model import make_player

        seat = self.turn
        bot = make_player(self.models)
        events = bot.play(seat, self.board, self._state.offer)
        if events not in self._events:
            raise RuntimeError("model proposed an illegal event")
        return self._events.index(events)

    def play(self, index, *, transition=None):
        if self.phase != "play" or not self.valid_action(index):
            raise ValueError("선택할 수 없는 행동입니다.")
        choice = self.choices[index]
        if choice.kind != "pass":
            event = {"seat": self.turn, **asdict(choice)}
            if choice.kind in ("discard", "riichi"):
                # Capture before advance() sorts the hand or draws another tile.
                # Two copies of the same face can have different physical IDs.
                player = self.board.players[self.turn]
                event["tsumogiri"] = bool(
                    player.last_tsumoed and player.hand[-1] == choice.tiles[0]
                )
            if choice.kind == "ron":
                event["from"] = int(self._state.offer[2][0])
            self.log.append(event)
        before = len(self._state.history)
        events = self._responses(self._state.offer, self._events[index])
        if self.player_history is not None:
            for move in self._state.history[before:]:
                self.player_history.action(
                    move, self.observation.remaining, self.observation.indicators
                )
        self.advance(events, transition=transition)
        if self.player_history is not None and self.result is not None:
            self.player_history.settle(
                self.result,
                {s: self.board.players[s].hand for s in self.result["tenpai"]},
                deposits={
                    s
                    for s, p in enumerate(self.board.players)
                    if p.is_reached and not p.is_ready_to_reach
                },
            )

    def describe(self, viewer):
        """None is restricted to dedicated all-model tables by the room."""
        players = []
        for seat, p in enumerate(self.board.players):
            public = asdict(public_seat(p))
            public["count"] = len(p.hand)
            revealed = self.result is not None and seat in self.result["tenpai"]
            if seat == viewer or viewer is None or revealed:
                public["hand"] = list(map(int, p.hand))
                public["drawn"] = bool(
                    p.last_tsumoed and self.phase == "play" and seat == self.turn
                )
            players.append(public)
        choices = []
        if self.phase == "play" and viewer == self.turn:
            choices = [asdict(c) for c in self.choices]
        turn = self.turn
        if (
            self.phase == "play"
            and viewer is not None
            and turn != viewer
            and self._state.offer[0] != "defg"
        ):
            # A pass on another seat's optional response is private.
            turn = None
        return {
            "phase": self.phase,
            "turn": turn,
            "players": players,
            "round": self.round,
            "dealer": self.dealer,
            "honba": self.honba,
            "sticks": int(self.board.reach_stick),
            "dora": list(map(int, self.board.dora_indicators)),
            "remaining": int(self.board.remain_tile_num),
            "scores": self.scores(),
            "choices": choices,
            "log": self.log[:],
            "result": self.result,
        }
