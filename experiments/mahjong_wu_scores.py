"""Small, optional WU decision records beside immutable arena games."""

from typing import NamedTuple
from zipfile import BadZipFile

import numpy as np
import torch

from experiments import mahjong_wu_audit as audit
from experiments import mahjong_wu_review as review


class Scores(NamedTuple):
    logits: torch.Tensor
    prob: np.ndarray
    shanten: np.ndarray
    # [rival, hold/reach, later deal-in / own ron / push-to-fold]
    personal: np.ndarray | None = None


def save(game, model, entries):
    """Keep the original policy's outputs for discards, never hidden hands."""
    if not entries:
        return
    moves, rows = zip(*entries, strict=True)
    # Variable legal action widths, including masked duplicate tile copies.
    n = len(rows)
    actor = np.full((n, max(len(x.logits) for x in rows)), -np.inf, np.float32)
    for i, row in enumerate(rows):
        actor[i, : len(row.logits)] = row.logits.numpy()
    audit.pack(
        game.parent / "decisions" / (game.stem + ".npz"),
        meta=audit.encoded(
            {"version": 1, "model": model, "game_sha256": review.digest(game)}
        ),
        moves=np.array(moves, np.int32),
        actor=actor,
        prob=np.stack([x.prob for x in rows]),
        shanten=np.stack([x.shanten for x in rows]),
        **(
            {"personal": np.stack([x.personal for x in rows])}
            if rows[0].personal is not None
            else {}
        ),
    )


def load(game, data, model):
    """Use only a complete record matching this checkpoint and exact game."""
    path = game.parent / "decisions" / (game.stem + ".npz")
    if not path.is_file():
        return {}
    try:
        with np.load(path, allow_pickle=False) as archive:
            meta = audit.read(archive, "meta")
            if meta != {
                "version": 1,
                "model": model,
                "game_sha256": review.digest(game),
            }:
                raise ValueError("checkpoint or game mismatch")
            moves, actor, prob, shanten = (
                archive[k] for k in ("moves", "actor", "prob", "shanten")
            )
            personal = archive.get("personal")
        n = len(moves)
        if (
            moves.shape != (n,)
            or moves.dtype != np.int32
            or actor.ndim != 2
            or len(actor) != n
            or prob.shape != (n, 3, 49)
            or shanten.shape != (n, 14)
            or (
                personal is not None
                and (
                    personal.shape != (n, 3, 2, 3)
                    or not np.all((personal >= 0) & (personal <= 1))
                )
            )
            or not np.all((prob >= 0) & (prob <= 1))
            or not np.isfinite(shanten).all()
            or not np.all(np.isfinite(actor) | np.isneginf(actor))
            or np.any(np.diff(moves) <= 0)
        ):
            raise ValueError("invalid WU decision records")
        result = {}
        for i, move in enumerate(moves):
            row = data["moves"][move]
            if move < 0 or row["forced"] or not np.isfinite(actor[i, row["index"]]):
                raise ValueError("invalid WU move")
            result[id(row)] = Scores(
                torch.from_numpy(actor[i]),
                prob[i],
                shanten[i],
                None if personal is None else personal[i],
            )
        return result
    except (
        OSError,
        BadZipFile,
        KeyError,
        IndexError,
        ValueError,
        TypeError,
        EOFError,
    ) as error:
        print(f"대국 예측 기록 제외  {path}  {error}")
        return {}


def archived(path, game, model, *, oracle=False):
    """Select only the needed columns from an existing arena-audit record."""
    if not path or not path.is_file():
        return {}
    with np.load(path, allow_pickle=False) as a:
        meta = audit.read(a, "meta")
        if (
            meta.get("version") != audit.VERSION
            or meta.get("model") != model
            or meta.get("game_sha256") != review.digest(game)
            or meta.get("opponent") != game.parent.name
            or f"{meta['seed']}-{meta['side']}" != game.stem
        ):
            raise ValueError(f"대결 패보·모델과 다른 분석 기록  {path}")
        if oracle and not meta["oracle"]:
            return {}
        positions = audit.read(a, "positions")
        actor = a["actor"]
        if oracle:
            q, greedy = a["q"], a["greedy"]
            return {
                p["move"]: (actor[i], q[i], greedy[i])
                for i, p in enumerate(positions)
                if p["wu"]
            }
        prob = torch.from_numpy(a["opponents"][:, :3, :49]).sigmoid().numpy()
        shanten = a["shanten"]
        return {
            p["move"]: Scores(torch.from_numpy(actor[i]), prob[i], shanten[i])
            for i, p in enumerate(positions)
            if p["wu"] and p["voluntary"]
        }
