"""Shared local room API. Each game explicitly lists its public files."""

import json
import mimetypes
import secrets
import traceback
from http.server import BaseHTTPRequestHandler
from threading import Lock
from time import monotonic
from urllib.parse import urlsplit

from .room import Room


class Tables:
    randomize_solo = False

    def __init__(self, models):
        self.models = models
        self.rooms = {}
        self.lock = Lock()

    def make_game(self, data, seed):
        raise NotImplementedError

    def settings(self, game):
        return {}

    def dispatch(self, d):
        name = str(d.get("name", ""))
        cmd = d.get("cmd")
        token = d.get("token")
        code = str(d.get("code", "")).upper()
        avatar = d.get("avatar")
        if avatar is not None and (type(avatar) is not int or avatar not in range(5)):
            raise ValueError("캐릭터를 다시 선택하세요.")
        hint = None
        with self.lock:
            if cmd == "new":
                self.rooms = {
                    c: r
                    for c, r in self.rooms.items()
                    if monotonic() - r.updated < 7200
                }
                if len(self.rooms) >= 64:
                    raise ValueError("대국실이 가득 찼습니다.")
                while True:
                    code = "".join(
                        secrets.choice("ABCDEFGHJKLMNPQRSTUVWXYZ23456789")
                        for _ in range(6)
                    )
                    if code not in self.rooms:
                        break
                room = Room(
                    self.make_game(d, secrets.randbits(32)),
                    d.get("mode"),
                    name,
                    avatar,
                    randomize_solo=self.randomize_solo,
                )
                self.rooms[code] = room
                token = room.host
            else:
                room = self.rooms.get(code)
                if not room:
                    raise ValueError("대국실을 찾을 수 없습니다.")
                if cmd == "join":
                    if not isinstance(token, str) or token not in room.members:
                        token = room.join(name, avatar)
                elif cmd == "profile":
                    room.profile(token, name, avatar)
                else:
                    hint = room.command(token, cmd, d)
                    if cmd == "leave":
                        if not room.members:
                            del self.rooms[code]
                        return {}
            return room.view(token) | {
                "token": token,
                "code": code,
                **self.settings(room.game),
                "hint": hint,
            }


class Handler(BaseHTTPRequestHandler):
    def send_bytes(self, data, mime, status=200):
        self.send_response(status)
        self.send_header("Content-Type", mime)
        self.send_header("Content-Length", str(len(data)))
        self.send_header(
            "Cache-Control", "no-store" if mime == "application/json" else "no-cache"
        )
        self.send_header("X-Content-Type-Options", "nosniff")
        self.end_headers()
        try:
            self.wfile.write(data)
        except (BrokenPipeError, ConnectionResetError):
            # A tab can reload while inference is still in progress.
            pass

    def static_file(self, path):
        raise NotImplementedError

    def do_GET(self):
        path = urlsplit(self.path).path
        if path == "/api/status":
            models = self.server.tables.models
            device = str(next(models[0].parameters()).device) if models else "cpu"
            return self.send_bytes(
                json.dumps({"device": device}).encode(), "application/json"
            )
        file = self.static_file(path)
        if file is None:
            return self.send_error(404)
        if not file.is_file():
            return self.send_error(404)
        self.send_bytes(file.read_bytes(), mimetypes.guess_type(file)[0])

    def do_POST(self):
        if self.path != "/api" or self.headers.get_content_type() != "application/json":
            return self.send_error(400)
        if self.headers.get("Origin") and urlsplit(
            self.headers["Origin"]
        ).netloc != self.headers.get("Host"):
            return self.send_error(403)
        status = 200
        try:
            size = int(self.headers.get("Content-Length", "0"))
            if not 0 < size <= 4096:
                return self.send_error(400)
            data = json.loads(self.rfile.read(size))
            if not isinstance(data, dict):
                return self.send_error(400)
            result = self.server.tables.dispatch(data)
            body = json.dumps(result, default=int).encode()
        except ValueError as e:
            status = 400
            body = json.dumps({"error": str(e)}).encode()
        except (AssertionError, RuntimeError, IndexError, KeyError, TypeError):
            traceback.print_exc()
            status = 500
            body = json.dumps(
                {"error": "대국 처리에 실패했습니다. 서버 로그를 확인하세요."}
            ).encode()
        self.send_bytes(body, "application/json", status)

    def log_message(self, *args):
        pass
