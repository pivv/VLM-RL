"""Seat-private MJAI events for local, offline matches. No network play."""

import json
import os
import subprocess
import sys
from pathlib import Path
from threading import Lock

from play.mahjong.table import Table
from vlm_rl.envs.mahjong.constants import AKADORAS

ROOT = Path(__file__).resolve().parents[1]
ARTIFACTS = ROOT / "runs/refs/players"
MIAI_VERSION = "2613"
MIAI_BOT = "B"  # Equal steps between successive placement bonuses.
FACES = tuple(str(n) + s for s in "mps" for n in range(1, 10)) + tuple("ESWNPFC")


def pai(t):
    return FACES[t // 4] + ("r" if t in AKADORAS else "")


def events(move):
    tiles = move.tiles
    seat = move.seat
    kind = move.kind
    if kind in ("discard", "riichi"):
        if kind == "riichi":
            yield {"type": "reach", "actor": seat}
        yield {
            "type": "dahai",
            "actor": seat,
            "pai": pai(tiles[0]),
            "tsumogiri": move.drawn,
        }
    elif kind == "ankan":
        yield {"type": kind, "actor": seat, "consumed": list(map(pai, tiles))}
    elif kind == "chakan":
        yield {
            "type": "kakan",
            "actor": seat,
            "pai": pai(tiles[-1]),
            "consumed": list(map(pai, tiles[:-1])),
        }
    else:
        yield {
            "type": kind,
            "actor": seat,
            "target": move.source,
            "pai": pai(tiles[move.called]),
            "consumed": [pai(t) for j, t in enumerate(tiles) if j != move.called],
        }


class ArenaEvents:
    """The same private MJAI stream for scalar and native batched tables."""

    def close_sessions(self):
        # Separate caches for each seat, hand and table, including parallel games.
        for session, _, _ in getattr(self, "_mikiri", {}).values():
            session.close()
        self._mikiri = {}

    def start_events(self):
        self.close_sessions()
        self._dealt = [list(map(pai, p.hand[:13])) for p in self.board.players]
        self._start = {
            "type": "start_kyoku",
            "bakaze": "ESWN"[self.round // 4],
            "kyoku": self.round % 4 + 1,
            "honba": self.honba,
            "kyotaku": self.observation.sticks,
            "oya": self.dealer,
            "scores": self.start_scores,
            "dora_marker": pai(self.observation.indicators[0]),
        }
        self._stream = []
        self._reach = None
        self._indicators = 1
        self._remaining = None
        self._draw()

    def _accept(self):
        if self._reach is not None:
            self._stream.append({"type": "reach_accepted", "actor": self._reach})
            self._reach = None

    def _draw(self):
        o = self.observation
        new = o.drawn and self._remaining != o.remaining
        if new:
            self._accept()
        for t in o.indicators[self._indicators :]:
            self._stream.append({"type": "dora", "dora_marker": pai(t)})
        self._indicators = len(o.indicators)
        if new:
            self._stream.append(
                {"type": "tsumo", "actor": o.seat, "pai": pai(o.hand[-1])}
            )
            self._remaining = o.remaining

    def advance_events(self, n):
        if self.phase != "play":
            return
        for m in self.observation.history[n:]:
            self._accept()
            self._stream.extend(events(m))
            if m.kind == "riichi":
                self._reach = m.seat
        self._draw()

    def private_events(self, seat):
        yield self._start | {
            "tehais": [
                list(h) if i == seat else ["?"] * 13 for i, h in enumerate(self._dealt)
            ]
        }
        for row in self._stream:
            if row["type"] == "tsumo" and row["actor"] != seat:
                yield row | {"pai": "?"}
            else:
                yield row.copy()


class ArenaTable(ArenaEvents, Table):
    def deal(self):
        super().deal()
        self.start_events()

    def play(self, index):
        n = len(self.observation.history)
        super().play(index)
        self.advance_events(n)


def action_key(kind, tiles, drawn=False):
    if kind in ("discard", "riichi"):
        return f"{kind}/{tiles[0] // 4}/{int(tiles[0] in AKADORAS)}/{int(drawn)}"
    if kind in ("pon", "chi"):
        base = str(min(tiles) // 4) + "/" if kind == "chi" else ""
        return f"{kind}/{base}{int(any(t in AKADORAS for t in tiles))}"
    if kind in ("ankan", "chakan"):
        return f"{kind}/{tiles[0] // 4}"
    return kind


def local_key(o, c):
    tiles = c.tiles
    if c.kind in ("pon", "chi"):
        base = str(min(tiles) // 4) + "/" if c.kind == "chi" else ""
        red = any(t in AKADORAS and t in o.hand for t in tiles)
        return f"{c.kind}/{base}{int(red)}"
    return action_key(c.kind, tiles, bool(o.drawn and tiles and tiles[0] == o.hand[-1]))


def mortal_key(response):
    if response is None:
        return "pass"
    kind = response["type"]
    if kind == "dahai":
        n = response["pai"]
        return f"discard/{FACES.index(n.rstrip('r'))}/{int(n.endswith('r'))}/{int(response['tsumogiri'])}"
    if kind in ("chi", "pon"):
        red = int(any(n.endswith("r") for n in response["consumed"]))
        if kind == "pon":
            return f"pon/{red}"
        return f"chi/{min(FACES.index(n.rstrip('r')) for n in response['consumed'] + [response['pai']])}/{red}"
    if kind in ("ankan", "kakan"):
        return (
            ("ankan" if kind == "ankan" else "chakan")
            + "/"
            + str(FACES.index(response["consumed"][0].rstrip("r")))
        )
    if kind == "hora":
        return "tsumo" if response["actor"] == response["target"] else "ron"
    return {"none": "pass", "ryukyoku": "yao9", "daiminkan": "daiminkan"}[kind]


def miai_key(engine, table, seat, history, bot=MIAI_BOT):
    # The local table may ask for ron, pon and chi in separate phases of
    # the same MJAI event. Reuse the same decision across all these offers.
    if seat not in table._mikiri:
        session = engine.new_mjai_session(seat=seat, bot=bot, top_k=1)
        result = session.feed([{"type": "start_game"}, *history])
    else:
        session, consumed, key = table._mikiri[seat]
        if consumed == len(history):
            return key
        new = history[consumed:]
        result = session.feed(new)
        # A replacement draw can offer a win or another kan first. After
        # passing that offer the table reveals just the delayed kan dora.
        # Mikiri consumes the marker without emitting another decision frame.
        if (
            not result["acted"]
            and key.startswith(("discard/", "riichi/"))
            and history[consumed - 1]["type"] == "tsumo"
            and history[consumed - 1]["actor"] == seat
            and all(event["type"] == "dora" for event in new)
        ):
            table._mikiri[seat] = session, len(history), key
            return key
    key = "pass"
    if result["acted"]:
        # Live 'reply' splits reach into two events. The ranked candidate
        # carries the exact discard, including red five and tsumogiri flags.
        event = result["top_k"][0]["mjai"]
        if event["type"] == "reach_dahai":
            key = mortal_key(event | {"type": "dahai"}).replace("discard", "riichi")
        else:
            key = mortal_key(event)
    table._mikiri[seat] = session, len(history), key
    return key


def prism_events(history):
    # Our table can reveal an open-kan indicator before the actor discards.
    # Prism v760 assigns that marker to the next discard/kan in its timeline.
    # Delay only this observation, never the physical wall or settlement.
    kans = []
    markers = 0
    for i, e in enumerate(history):
        if e["type"] in ("kakan", "daiminkan", "ankan"):
            kans.append(i)
        if e["type"] == "dora":
            at = kans[markers]
            markers += 1
            if history[at]["type"] != "ankan" and not any(
                row.get("actor") == history[at]["actor"]
                and row["type"] in ("dahai", "kakan", "ankan")
                for row in history[at + 1 :]
            ):
                continue
        yield e


class External:
    def __init__(self, name):
        self.bot = MIAI_BOT
        if name in ("miai-a", "miai-b", "miai-c", "miai-h"):
            self.bot = name[-1].upper()
            name = "miai"
        self.name = name
        self.lock = Lock()
        if name == "mortal":
            sys.path.insert(0, str(ARTIFACTS / "Mortal-S42"))
            from inference import Session, load_engine

            self.engine = load_engine()
            self.session = Session
        elif name == "miai":
            root = ARTIFACTS / f"mikiri-{MIAI_VERSION}"
            sys.path.insert(0, str(root / "bindings/python"))
            from mikiri import MikiriLibrary

            self.lib = MikiriLibrary(root / "libmikiri_c.so")
            self.engine = self.lib.load_file(
                root
                / f"riichi-4p-{'H-' if self.bot == 'H' else ''}{MIAI_VERSION}.safetensors"
            )
        elif name == "epsilon":
            jar = "epsilon-prism-1.0-SNAPSHOT-all.jar"
            self.java = subprocess.Popen(
                [
                    "java",
                    "-XX:-UsePerfData",
                    "-Xmx512m",
                    "-XX:ActiveProcessorCount=2",
                    "-cp",
                    jar,
                    str(ROOT / "integrations/mahjong/PrismBridge.java"),
                    "epsilon-prism-v760",
                ],
                cwd=ARTIFACTS,
                env=dict(
                    os.environ,
                    DJL_CACHE_DIR=str(ARTIFACTS / "djl"),
                    PYTORCH_LIBRARY_PATH=str(ARTIFACTS / "prism-cpu"),
                    PYTORCH_VERSION="2.11.0",
                    PYTORCH_FLAVOR="cpu",
                    OMP_NUM_THREADS="1",
                    MKL_NUM_THREADS="1",
                ),
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                text=True,
            )
            line = self.java.stdout.readline().strip()
            if line != "ready":
                self.close()
                raise RuntimeError(f"Prism startup failed: {line!r}")
        else:
            raise ValueError(name)

    def close(self):
        if self.name == "miai":
            self.engine.close()
        if self.name == "epsilon":
            self.java.stdin.close()
            self.java.wait(timeout=30)
            self.java.stdout.close()

    def choose(self, t):
        o = t.observation
        history = list(t.private_events(o.seat))
        if self.name == "mortal":
            session = self.session(self.engine, o.seat)
            session.react({"type": "start_game", "names": list("abcd")})
            for event in history[:-1]:
                session.react(event | {"can_act": False})
            result = session.react(history[-1])
            if result and result["type"] == "reach":
                key = mortal_key(session.react(result)).replace("discard", "riichi")
            else:
                key = mortal_key(result)
        elif self.name == "miai":
            key = miai_key(self.engine, t, o.seat, history, self.bot)
        else:
            req = {
                "seat": o.seat,
                "events": [json.dumps(r) for r in prism_events(history)],
            }
            if o.choices[0].kind == "discard" and not o.drawn:
                req["discards"] = list(
                    {local_key(o, c): c.tiles[0] for c in o.choices}.values()
                )
            with self.lock:
                print(json.dumps(req), file=self.java.stdin, flush=True)
                key = self.java.stdout.readline().strip()
            if not key:
                raise RuntimeError("Prism stopped")
        available = [local_key(o, c) for c in o.choices]
        if key in available:
            return available.index(key)
        if available[0] == "pass":
            return 0  # separate offers before the actual action
        raise ValueError((self.name, key, available, history[-2:]))
