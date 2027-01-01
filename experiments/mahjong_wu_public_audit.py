"""Offline public predictions on rival seats and hybrid Actor input sensitivity."""

from collections import Counter, defaultdict
from contextlib import contextmanager
from copy import deepcopy

import numpy as np
import torch

from experiments import mahjong_wu_audit as audit
from experiments import mahjong_wu_draw_gate as gate
from experiments import mahjong_wu_review as review
from experiments.mahjong_pairs import play_match
from experiments.mahjong_vs_sl import choose_greedy
from experiments.mahjong_wu_diagnostics import Predictions
from experiments.mahjong_wu_rank_audit import read_game
from experiments.mahjong_wu_tenhou_rows import Cut, interactions
from play.mahjong.table import Table
from vlm_rl.envs.mahjong import discard_calls, hands, wu_interaction, wu_latent, wu_link
from vlm_rl.envs.mahjong.policy import FACE, PLAIN_FACE

VARIANTS = ("prob", "latent", "both")


@torch.no_grad()
def stripped(model):
    """Keep the trained latent projections, facts and previews in an isolated copy."""
    if not model.public_hybrid:
        raise ValueError("hybrid Actor 필요")
    copy = deepcopy(model).eval()
    copy.public_hybrid = False
    copy.latent_only = True
    wu_latent.remove_probabilities(copy)
    # The first three columns were trained on adjusted draw odds. Do not
    # substitute fresh odds here. Exact visible odds still enter via extra.
    copy.actions.outcomes.belief.weight[:, :3].zero_()
    return copy


@contextmanager
def masked(model, no_prob, variant):
    if variant not in VARIANTS:
        raise ValueError(variant)
    actor = model if variant == "latent" else no_prob
    if variant == "prob":
        yield actor
    else:
        with actor.actor_latent.register_forward_hook(
            lambda m, args, y: torch.zeros_like(y)
        ):
            yield actor


def observations(data, owners, keep_views):
    """Use every future cut, including forced ones, within its own deal only."""
    game = data["match"]
    cuts = defaultdict(list)
    samples, views = {}, {}
    moves = {id(row): i for i, row in enumerate(data["moves"])}

    def inspect(table, row):
        i, seat = moves[id(row)], row["seat"]
        kind, *tiles = row["action"]
        hand = cuts[row["deal"]]
        if kind in discard_calls.CALLS:
            hand[-1].call = seat, kind
        evaluate = owners[seat] and not row["forced"]
        if evaluate and keep_views:
            views[i] = table.observation
        if kind not in ("discard", "riichi"):
            return
        v = views.get(i) or table.observation
        if evaluate and not v.seats[seat].reached and v.choices[0].kind == "discard":
            held = [set(p.hand) for p in table.board.players]
            samples[i] = (row["deal"], len(hand), held)
        remaining = list(v.hand)
        remaining.remove(tiles[0])
        ready = hands.waits(
            np.bincount(np.asarray(remaining, dtype=int) // 4, minlength=34)
        )
        hand.append(Cut(v, tiles[0], kind == "riichi", bool(ready)))

    seed = game["seed"]
    result = play_match(
        Table((), seed, 169), seed, 0, data["moves"], None, None, inspect_move=inspect
    )
    if any(result[k] != game[k] for k in ("scores", "ranks")):
        raise ValueError(f"공개 예측 패보 재생 불일치 {seed}")
    links = np.full((len(samples), wu_link.WIDTH), -1, np.int16)
    rivals = []
    for link, (deal, index, held) in zip(links, samples.values(), strict=True):
        end = game["rounds"][deal]
        # Only presence and payer matter. Price heads are not evaluated here.
        wins = [(w["seat"], w.get("from", w["seat"]), 0) for w in end["wins"]]
        interactions(link, cuts[deal], index, held, end["scores"], wins)
        observer = cuts[deal][index].view.seat
        rivals.append([not owners[(observer + j) % 4] for j in range(4)])
    return (
        views,
        list(samples),
        torch.from_numpy(links),
        torch.tensor(rivals, dtype=torch.bool),
    )


def measure(stats, logits, links, rivals):
    """Seat heads use rival sources. Directed heads split recipients by model."""
    z, y, p, t, released = wu_interaction.observed(logits, links)
    closed = z[..., :3].softmax(-1)
    stance = p[..., :5].softmax(-1)

    def event(truth, match):
        return match.short().masked_fill(truth < 0, -1)

    for key, prob, truth in (
        ("release", z[..., wu_interaction.FIELDS :].sigmoid(), released),
        ("riichi", closed[..., 1], event(y[..., 0], y[..., 0] == 1)),
        ("dama", closed[..., 2], event(y[..., 0], y[..., 0] == 2)),
        ("draw", z[..., 3].sigmoid(), y[..., 1]),
    ):
        stats.binary(key, prob[rivals], truth[rivals])
    target = (torch.arange(4)[:, None] + torch.arange(1, 4)) % 4
    dest = rivals[:, target]
    for key, prob, truth in (
        ("push", stance[..., :2].sum(-1), event(t[..., 0], t[..., 0] <= 1)),
        ("fold", stance[..., 2], event(t[..., 0], t[..., 0] == 2)),
        ("switch", p[..., 5].sigmoid(), t[..., 1]),
        ("hit", p[..., 6].sigmoid(), t[..., 2]),
        ("reversal", p[..., 8].sigmoid(), t[..., 4]),
        ("call", p[..., 9].sigmoid(), t[..., 5]),
    ):
        for prefix, mask in (
            ("", rivals[..., None] & ~dest),
            ("other_", rivals[..., None] & dest),
            ("wu_", ~rivals[..., None] & dest),
        ):
            stats.binary(prefix + key, prob[mask], truth[mask])


def compare(groups, view, actual, normal, changed, model, labels):
    gate.record(groups, view, actual, normal, changed, model)
    if view.choices[0].kind != "discard":
        return
    risk = (labels[:3, 35:49] == 1).any(0)
    # discard_targets labels only the first legal physical copy per face.
    codes = PLAIN_FACE if view.game_type & 2 else FACE
    slots = {}
    for choice in view.choices:
        if choice.kind == "discard":
            tile = choice.tiles[0]
            slots.setdefault(codes[tile], view.hand.index(tile))
    exposure = [bool(risk[slots[codes[c.tiles[0]]]]) for c in view.choices]
    if not any(exposure) or all(exposure):
        return
    a, b = [
        choose_greedy(view.choices, x[: len(exposure)], model)
        for x in (normal, changed)
    ]
    groups["전체"].update(mixed=1, on_ron=int(exposure[a]), off_ron=int(exposure[b]))


@torch.inference_mode()
def evaluate(jobs, model, batch):
    """Original logits are archived. Only counterfactual Actor inputs require a GPU."""
    stats = Predictions()
    no_prob = stripped(model) if model is not None else None
    groups = {k: defaultdict(Counter) for k in VARIANTS} if model is not None else {}
    for number, job in enumerate(jobs, 1):
        data, owners = read_game(job)
        game, path, identity, _ = job
        with np.load(path, allow_pickle=False) as z:
            meta = audit.read(z, "meta")
            if any(
                meta.get(k) != v for k, v in identity.items() if k != "oracle"
            ) or meta["game_sha256"] != review.digest(game):
                raise ValueError(f"공개 예측과 패보 불일치 {path}")
            if "wait.interaction" not in z:
                raise ValueError(f"공개 상호작용 기록 누락 {path}")
            rows = {
                p["move"]: i
                for i, p in enumerate(audit.read(z, "positions"))
                if p["wu"]
            }
            views, moves, links, rivals = observations(data, owners, bool(groups))
            if moves:
                logits = torch.from_numpy(
                    z["wait.interaction"][[rows[i] for i in moves]]
                )
                measure(stats, logits, links, rivals)
            if groups:
                if list(views) != list(rows):
                    raise ValueError(f"hybrid 행동 순서 불일치 {path}")
                normal = torch.from_numpy(z["actor"]).float()
                labels = z["labels"]
                indices = list(views)
                for start in range(0, len(indices), batch):
                    ids = indices[start : start + batch]
                    part = [views[i] for i in ids]
                    for key, counters in groups.items():
                        with masked(model, no_prob, key) as actor:
                            changed = actor.action_logits(part).float().cpu()
                        for i, scores in zip(ids, changed, strict=True):
                            pos = rows[i]
                            compare(
                                counters,
                                views[i],
                                data["moves"][i]["index"],
                                normal[pos],
                                scores,
                                model,
                                labels[pos],
                            )
        if number == 1 or number % 8 == 0 or number == len(jobs):
            print(f"  공개 예측·입력 대조  {number}/{len(jobs)}반장", flush=True)
    return {
        "response": stats.report(),
        "inputs": {k: dict(v) for k, v in groups.items()},
    }
