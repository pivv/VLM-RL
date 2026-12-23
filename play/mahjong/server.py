"""Local React table server. No API or credentials needed."""

import argparse
from http.server import ThreadingHTTPServer

import torch

from .. import server
from .model import ROOT, load_models
from .table import Table

WEB = ROOT / "web" / "mahjong"


class Tables(server.Tables):
    randomize_solo = True

    def make_game(self, data, seed):
        return Table(
            self.models,
            seed,
            169 if data.get("long") else 161,
            rules=data.get("rules", "tenhou"),
        )

    def settings(self, game):
        return {"long": game.game_type == 169, "rules": game.board.rules.name}


class Handler(server.Handler):
    def static_file(self, path):
        if path == "/":
            return WEB / "index.html"
        if path in ("/app.js", "/app.css"):
            return WEB / "dist" / path[1:]
        if path.startswith("/tiles/") and "/" not in path[7:] and path.endswith(".png"):
            return WEB / "public" / path[1:]
        return None


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--device", choices=["cpu", "cuda", "auto"], default="auto")
    parser.add_argument(
        "--check", action="store_true", help="Run one real model decision and exit"
    )
    args = parser.parse_args()
    if not (WEB / "dist/app.js").exists():
        parser.error("Build the client first with npm --prefix web/mahjong run build")
    torch.set_num_threads(2)
    models = load_models(device=args.device)
    warmup = Table(models, 12)
    warmup.suggest()
    print("Model inference OK:", next(models[0].parameters()).device, flush=True)
    if args.check:
        return
    server = ThreadingHTTPServer((args.host, args.port), Handler)
    server.tables = Tables(models)
    print(f"Mahjong ready at http://{args.host}:{args.port}", flush=True)
    server.serve_forever()


if __name__ == "__main__":
    main()
