"""Temporary link access to the two loopback game servers via an HTTPS tunnel."""

import argparse
import json
import re
import secrets
from http.client import HTTPConnection, HTTPException
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlsplit

ROOT = Path(__file__).resolve().parents[1] / "runs" / "table-share"
GAMES = {"mahjong": 8765, "dalmuti": 8770}
ASSETS = {"", "app.js", "app.css", "roomSession.js", "sky.svg", "api/status"}


class ShareHandler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        # URLs contain the share key.
        pass

    def send(self, status, data=b"", mime="text/plain"):
        self.send_response(status)
        self.send_header("Content-Type", mime)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "private, no-store")
        self.send_header("Referrer-Policy", "no-referrer")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("X-Frame-Options", "DENY")
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(data)

    def forward(self):
        server = self.server
        if (
            self.headers.get("Host") != server.public_host
            or self.headers.get("X-Forwarded-Proto") != "https"
        ):
            return self.send(403)
        path = self.path.split("?", 1)[0]
        _, game, key, asset = (path.split("/", 3) + [""] * 3)[:4]
        if game not in server.keys or not secrets.compare_digest(
            key.encode(), server.keys[game].encode()
        ):
            return self.send(404)
        if path.count("/") < 3:
            self.send_response(307)
            self.send_header("Location", path + "/")
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            return

        content = None
        headers = {}
        if self.command == "POST":
            if asset != "api":
                return self.send(404)
            if self.headers.get("Origin") != "https://" + server.public_host:
                return self.send(403)
            if self.headers.get_content_type() != "application/json":
                return self.send(415)
            size = self.headers.get("Content-Length", "")
            if not re.fullmatch(r"[0-9]{1,4}", size) or not 0 < int(size) <= 4096:
                return self.send(400)
            content = self.rfile.read(int(size))
            headers["Content-Type"] = "application/json"
        elif asset not in ASSETS and not re.fullmatch(
            r"tiles/[a-zA-Z0-9_-]+\.png", asset
        ):
            return self.send(404)

        # No caller-controlled destination, auth headers, cookies or redirects.
        connection = HTTPConnection("127.0.0.1", GAMES[game], timeout=15)
        try:
            method = "POST" if content is not None else "GET"
            connection.request(method, "/" + asset, content, headers)
            response = connection.getresponse()
            self.send(
                response.status,
                response.read(),
                response.getheader("Content-Type", "text/plain"),
            )
        except (OSError, HTTPException):
            self.send(502)
        finally:
            connection.close()

    do_GET = do_HEAD = do_POST = forward


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("origin", help="External HTTPS origin of the active tunnel")
    args = parser.parse_args()
    origin = urlsplit(args.origin)
    if (
        origin.scheme != "https"
        or not re.fullmatch("[a-z0-9.-]+", origin.netloc)
        or origin.path not in ("", "/")
    ):
        parser.error("expected an HTTPS hostname")
    ROOT.mkdir(mode=0o700, parents=True, exist_ok=True)
    links = ROOT / "links.json"
    with ThreadingHTTPServer(("127.0.0.1", 18765), ShareHandler) as server:
        server.public_host = origin.netloc
        server.keys = {game: secrets.token_urlsafe(24) for game in GAMES}
        server.timeout = 1
        data = {
            game: f"https://{origin.netloc}/{game}/{key}/"
            for game, key in server.keys.items()
        }
        temp = links.with_suffix(".tmp")
        temp.write_text(json.dumps(data, indent=2) + "\n")
        temp.chmod(0o600)
        temp.replace(links)
        print("Share links ready in", links, flush=True)
        try:
            while links.exists():
                server.handle_request()
        finally:
            links.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
