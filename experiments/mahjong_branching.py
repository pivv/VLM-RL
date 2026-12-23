"""Measure decision widths from recorded red-five East matches, without model inference."""

import json
from collections import Counter
from pathlib import Path

from play.mahjong.table import Table
from vlm_rl.envs.mahjong.constants import AKADORAS
from vlm_rl.envs.mahjong.env import Choice

TRACES = Path(__file__).resolve().parents[1] / "tests/mahjong/data/web_moves.json"


def discard_key(choice: Choice, drawn: int | None):
    """Group equivalent discards for diagnostics, leaving the engine's IDs intact."""
    (tile,) = choice.tiles
    return choice.kind, tile // 4, tile in AKADORAS, tile == drawn


def measure(traces: dict[str, list[int]]) -> dict[str, int]:
    counts = Counter()
    for seed, actions in traces.items():
        table = Table((), int(seed))
        for index in actions:
            if table.phase == "round":
                table.deal()
            choices = table.choices
            counts["decisions"] += 1
            counts["forced"] += len(choices) == 1
            if choices[0].kind == "discard":
                player = table.board.players[table.turn]
                drawn = player.hand[-1] if player.last_tsumoed else None
                keys = {discard_key(choice, drawn) for choice in choices}
                counts["discard_decisions"] += 1
                counts["duplicate_decisions"] += len(keys) < len(choices)
                counts["raw_options"] += len(choices)
                counts["distinct_options"] += len(keys)
                counts["over_five"] += len(keys) > 5
                counts["riichi_available"] += any(c.kind == "riichi" for c in choices)
            table.play(index)
        if table.phase != "end":
            raise ValueError(f"incomplete match for seed {seed}")
    return dict(counts)


if __name__ == "__main__":
    print(json.dumps(measure(json.loads(TRACES.read_text())), indent=2))
