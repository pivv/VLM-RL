"""Session and turn coordination shared by turn-based web environments."""

from secrets import randbelow, token_urlsafe
from time import monotonic
from typing import Protocol

DISCONNECT_SECONDS = 45


class Playable(Protocol):
    seats: int
    phase: str
    turn: int | None

    def play(self, index: int): ...
    def describe(self, viewer: int | None) -> dict: ...
    def suggest(self) -> int: ...
    def deal(self): ...


class Room:
    def __init__(
        self, game: Playable, mode, name, avatar=None, *, randomize_solo=False
    ):
        if mode not in ("solo", "friends", "watch"):
            raise ValueError("잘못된 대국 방식입니다.")
        self.game = game
        self.mode = mode
        self.lobby = mode == "friends"
        self.host = token_urlsafe(24)
        # Draw once at room creation. Reconnects and subsequent deals keep the
        # same seat, independent of the game's wall or policy random stream.
        seat = randbelow(game.seats) if mode == "solo" and randomize_solo else 0
        self.members = {self.host: None if mode == "watch" else seat}
        self.names = [None] * game.seats
        self.avatars = list(range(game.seats))
        if mode != "watch":
            self.names[seat] = self.display_name(seat, name)
            if avatar is not None:
                self.avatars[seat] = avatar
        self.version = 0
        self.paused = False
        self.delay = 0.6 if mode == "watch" else 0.12
        self.updated = monotonic()
        self.due = self.updated + self.delay
        self.seen = {self.host: self.updated}

    def display_name(self, seat, name):
        base = name.strip()[:10] or f"플레이어 {seat + 1}"
        used = {n.casefold() for i, n in enumerate(self.names) if i != seat and n}
        candidate = base
        serial = 1
        while candidate.casefold() in used:
            serial += 1
            suffix = f" ({serial})"
            candidate = base[: 10 - len(suffix)] + suffix
        return candidate

    def join(self, name, avatar=None):
        if not self.lobby or None not in self.names:
            raise ValueError("이미 시작했거나 빈자리가 없습니다.")
        seat = self.names.index(None)
        token = token_urlsafe(24)
        self.members[token] = seat
        self.names[seat] = self.display_name(seat, name)
        self.avatars[seat] = seat if avatar is None else avatar
        self.seen[token] = monotonic()
        self.version += 1
        return token

    def profile(self, token, name, avatar):
        seat = self.authorize(token)
        if seat is None:
            raise ValueError("관전 중에는 프로필을 변경할 수 없습니다.")
        self.names[seat] = self.display_name(seat, name)
        if avatar is not None:
            self.avatars[seat] = avatar
        # Cosmetic updates leave action versions and AI timers intact.

    def authorize(self, token):
        if not isinstance(token, str) or token not in self.members:
            raise ValueError("입장 정보가 만료되었습니다.")
        self.updated = self.seen[token] = monotonic()
        if self.updated - self.seen[self.host] > DISCONNECT_SECONDS:
            self.host = token
            self.version += 1
        return self.members[token]

    def offline(self):
        if self.mode != "friends":
            return []
        cutoff = monotonic() - DISCONNECT_SECONDS
        return [
            seat for token, seat in self.members.items() if self.seen[token] < cutoff
        ]

    def view(self, token):
        seat = self.authorize(token)
        data = {
            "mode": self.mode,
            "host": token == self.host,
            "seat": seat,
            "names": self.names[:],
            "avatars": self.avatars[:],
            "version": self.version,
            "paused": self.paused,
            "delay": self.delay,
            "offline": self.offline(),
        }
        # The deal stays private until the host starts play.
        return data | ({"phase": "lobby"} if self.lobby else self.game.describe(seat))

    def tick(self, force=False):
        if self.lobby or (not force and (self.paused or monotonic() < self.due)):
            return
        # authorize() refreshes a returning player before tick(). AI moves are
        # committed once and never revoke a disconnected player's seat.
        if self.game.phase == "play" and (
            self.names[self.game.turn] is None or self.game.turn in self.offline()
        ):
            self.game.play(self.game.suggest())
        elif self.game.phase == "round" and self.mode == "watch":
            self.game.deal()
        else:
            return
        self.changed()

    def changed(self):
        self.version += 1
        self.due = monotonic() + (3.5 if self.game.phase == "round" else self.delay)

    def command(self, token, cmd, data):
        seat = self.authorize(token)
        owner = token == self.host
        if cmd == "view":
            self.tick()
            return
        if cmd == "leave":
            del self.members[token]
            del self.seen[token]
            if seat is not None:
                self.names[seat] = None
                self.avatars[seat] = seat
            if owner:
                self.host = max(self.members, key=self.seen.get, default=None)
        elif cmd == "start" and owner and self.lobby:
            self.lobby = False
        elif cmd == "ai" and owner and self.lobby:
            target = data.get("index")
            stale = [
                t
                for t, s in self.members.items()
                if s == target and monotonic() - self.seen[t] > DISCONNECT_SECONDS
            ]
            if type(target) is not int or not stale:
                raise ValueError("아직 연결된 플레이어입니다.")
            del self.members[stale[0]]
            del self.seen[stale[0]]
            self.names[target] = None
            self.avatars[target] = target
        elif cmd == "next" and owner and self.game.phase == "round":
            self.game.deal()
        elif (
            cmd in ("play", "hint")
            and not self.lobby
            and self.game.phase == "play"
            and seat == self.game.turn
        ):
            if data.get("version") != self.version:
                raise ValueError("이미 처리된 차례입니다.")
            if cmd == "hint":
                if self.mode != "solo":
                    raise ValueError("혼자 두기에서만 사용할 수 있습니다.")
                return self.game.suggest()
            self.game.play(data.get("index"))
        elif owner and self.mode == "watch":
            if cmd == "pause":
                self.paused = not self.paused
            elif cmd == "step" and self.paused:
                self.tick(force=True)
                return
            elif cmd == "speed" and data.get("delay") in (0.12, 0.6, 1.5):
                self.delay = data["delay"]
            else:
                raise ValueError("관전 설정을 확인하세요.")
        else:
            raise ValueError("현재 사용할 수 없는 동작입니다.")
        self.changed()
