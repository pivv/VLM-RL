"""Four-player Japanese mahjong."""

from .board import MahjongBoard
from .env import MahjongEnv
from .game import MahjongGame
from .hands import is_win, waits

__all__ = ["MahjongBoard", "MahjongEnv", "MahjongGame", "is_win", "waits"]
