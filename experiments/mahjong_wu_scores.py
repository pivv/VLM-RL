"""Small, optional WU decision records beside immutable arena games."""

from typing import NamedTuple
from zipfile import BadZipFile

import numpy as np
import torch

from experiments import mahjong_wu_audit as audit
from experiments import mahjong_wu_review as review
from vlm_rl.envs.mahjong import wu_interaction


class Scores(NamedTuple):
    logits: torch.Tensor
    prob: np.ndarray
    shanten: np.ndarray
    # [rival, hold/reach, later deal-in / own ron / push-to-fold]
    personal: np.ndarray | None = None


@torch.inference_mode()
def score_batch(policy, batch, views):
    """The same public readings for live play and recorded decisions."""
    inputs = policy._inputs(batch)
    public = getattr(policy, "public_interaction", False)
    personal = public or getattr(policy, "action_outcomes", False)
    logits, _, pred, *profiles = policy(
        inputs, actor_only=True, predictions=True, wait_predictions=personal
    )
    # These outputs are already used by the public Actor. No extra forward,
    # oracle inputs or per-table GPU synchronizations.
    width = logits.size(1)
    fields = [
        logits.float(),
        pred[:, :3, :49].float().sigmoid().flatten(1),
        inputs[4][:, :, 0],
    ]
    if public:
        fields.append(
            wu_interaction.arena_responses(profiles[0].interaction).flatten(1)
        )
    elif personal:
        raw = profiles[0].matchup_logits[:, :, :2, :]
        fields.append(raw[..., [0, 1, 22]].float().sigmoid().flatten(1))
    packed = torch.cat(fields, 1).cpu()

    end = width + 3 * 49
    scores = [
        Scores(
            row[: len(view.choices)],
            row[width:end].view(3, 49).numpy(),
            row[end : end + 14].numpy(),
            row[end + 14 :].view(3, 2, 3).numpy() if personal else None,
        )
        if view.choices[0].kind == "discard"
        else None
        for view, row in zip(views, packed, strict=True)
    ]
    return packed[:, :width], scores


def save(game, model, entries, *, directory=None):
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
        (directory or game.parent / "decisions") / (game.stem + ".npz"),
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


def load(game, data, model, *, directory=None):
    """Use only a complete record matching this checkpoint and exact game."""
    path = (directory or game.parent / "decisions") / (game.stem + ".npz")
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


def archived(path, game, model, *, oracle=False, personal=False):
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
        outcomes = None
        if personal and "wait.interaction" in a:
            outcomes = wu_interaction.arena_responses(
                torch.from_numpy(a["wait.interaction"])
            ).numpy()
        elif personal and "wait.matchup_logits" in a:
            raw = a["wait.matchup_logits"]
            if (
                raw.ndim == 4
                and raw.shape[1] == 3
                and raw.shape[2] >= 2
                and raw.shape[3] > 22
            ):
                outcomes = (
                    torch.from_numpy(raw[:, :, :2, :])[..., [0, 1, 22]]
                    .sigmoid()
                    .numpy()
                )
        return {
            p["move"]: Scores(
                torch.from_numpy(actor[i]),
                prob[i],
                shanten[i],
                None if outcomes is None else outcomes[i],
            )
            for i, p in enumerate(positions)
            if p["wu"] and p["voluntary"]
        }
