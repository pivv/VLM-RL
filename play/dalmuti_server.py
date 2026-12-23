"""Local solo, friends and watch tables for Dalmuti."""

import argparse
from dataclasses import asdict
from http.server import ThreadingHTTPServer
from pathlib import Path
from random import Random

import torch

from experiments.dalmuti import load_policy
from vlm_rl.envs.dalmuti import DECLINE, DalmutiGame, random_opponent

from . import server

WEB = Path(__file__).resolve().parents[1] / "web/dalmuti"


class Table:
    def __init__(self, models, seed, players=6, hands=3):
        if type(hands) is not int or not 1 <= hands <= 20:
            raise ValueError("1~20판을 선택하세요.")
        self.game = DalmutiGame(players, hands=hands, seed=seed)
        self.seats = players
        self.models = models
        self.rng = Random(seed ^ 0xDA1)
        self.deal()

    def deal(self):
        self.phase = "play"
        self.turn = self.game.turn
        self.result = None
        self.start_scores = self.game.scores.copy()

    @torch.inference_mode()
    def suggest(self):
        obs = self.game.observe(self.turn)
        if self.models:
            return self.models[0].act(obs)[0]
        return random_opponent(obs, self.rng)

    def play(self, index):
        if self.phase != "play":
            raise ValueError("이미 종료된 판입니다.")
        game = self.game
        number = game.hand_number
        game.play(index)
        self.turn = game.turn
        if self.turn is None or game.hand_number != number:
            self.turn = None
            self.phase = "end" if game.turn is None else "round"
            self.result = {
                "order": game.finished if game.turn is None else game.order,
                "number": number,
                "delta": [
                    a - b for a, b in zip(game.scores, self.start_scores, strict=True)
                ],
            }

    def describe(self, viewer):
        game = self.game
        data = {
            "phase": self.phase,
            "scores": game.scores.copy(),
            "result": self.result,
        }
        if self.result:
            return data
        own = viewer == self.turn
        watch = viewer is None
        private = DECLINE in game.choices and not (own or watch)
        return data | {
            "turn": None if private else self.turn,
            "number": game.hand_number,
            "order": game.order,
            "counts": [len(h) for h in game.hands],
            "hands": [
                h if watch or viewer == s else None for s, h in enumerate(game.hands)
            ],
            "given": game.given[viewer] if not watch else (),
            "received": game.received[viewer] if not watch else (),
            "finished": game.finished.copy(),
            "table": game.table,
            "last": game.last_player,
            "history": [{"seat": e.player, **asdict(e.action)} for e in game.history],
            "choices": [asdict(a) for a in game.choices] if own else [],
            "setup": game.choices[0].kind in ("tax", "decline"),
        }


class Tables(server.Tables):
    def make_game(self, data, seed):
        return Table(self.models, seed, data.get("players", 6), data.get("hands", 3))

    def settings(self, game):
        return {
            "total": game.game.total_hands,
            "ai": "PPO" if self.models else "무작위",
        }


class Handler(server.Handler):
    def static_file(self, path):
        if path == "/roomSession.js":
            return WEB.parent / "roomSession.js"
        if path == "/":
            return WEB / "index.html"
        if path in ("/app.js", "/app.css", "/sky.svg"):
            return WEB / path[1:]
        return None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8770)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--model", type=Path)
    parser.add_argument("--device", choices=["cpu", "cuda", "auto"], default="auto")
    args = parser.parse_args()
    models = []
    if args.model:
        torch.set_num_threads(2)
        device = args.device
        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"
        models.append(load_policy(args.model, device))
    http = ThreadingHTTPServer((args.host, args.port), Handler)
    http.tables = Tables(models)
    print(
        f"Dalmuti ready at http://{args.host}:{args.port} ({args.model or 'random'})",
        flush=True,
    )
    http.serve_forever()


if __name__ == "__main__":
    main()
