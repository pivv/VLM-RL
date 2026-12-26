"""Can the WQ hand decoder recover public facts from a frozen input?

This probe fits only a disposable decoder copy and a linear readout. No
actions, outcomes, private opponent hands or policy weights are targets.
"""

import argparse
import json
from copy import deepcopy
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from experiments.mahjong_mixed import policy_from_config
from experiments.mahjong_observer_data import wk_config
from experiments.mahjong_observer_fit import samples
from experiments.mahjong_opponent_probe import auc
from vlm_rl.envs.mahjong.constants import PAD_HAND

LABELS = (
    "last_or_extension",
    "ahead_of_all",
    "own_open",
    "leading_rival_open",
    "leading_rival_riichi",
)
RELATIONS = ("leader_river", "leader_three_apart", "last_unseen", "dora")
CONTEXT = (
    "late_wall",
    "any_rival_riichi",
    "ahead_of_all",
    *[f"seen_two_{i}" for i in range(34)],
)


def context_targets(state):
    """Use one label per face. Pooled accuracy would conflate tile frequencies."""
    return torch.cat(
        (
            (state[:, 19:20] <= 0.5),
            (state[:, 5:8].amax(1, keepdim=True) > 0),
            (state[:, :1] > state[:, 1:4].amax(1, keepdim=True)),
            (state[:, 54:88] >= 0.5),
        ),
        1,
    ).float()


def decoder_for(model, tower):
    return model.critic_decoder if tower == "critic" else model.actor_decoder.decoder


def include_seats(module, args, kwargs):
    # Let the first decoder self-attention see the five contextualized rows.
    # Remove those rows immediately afterwards, before any action pointers.
    tiles, memory = args
    kwargs["tgt_key_padding_mask"] = F.pad(kwargs["tgt_key_padding_mask"], (0, 5))
    return (torch.cat((tiles, memory[:, :5]), 1), memory), kwargs


def hand_relations(state, tokens, reader):
    """Current public facts at each free hand tile. No future or chosen action."""
    rival = 1 + state[:, 1:4].argmax(-1)
    events = tokens[:, PAD_HAND:]
    kinds, seat = events[..., 0], events[..., 5]
    throws = (kinds == reader.riichi) | (kinds == reader.discard)
    river = throws & (seat == rival[:, None])
    faces = (events[..., 1] - 1) % 34
    tile = (tokens[:, :PAD_HAND, 1] - 1) % 34
    same = tile[..., None] == faces[:, None]
    three = (tile[..., None] - faces[:, None]).abs() == 3
    suited = (tile[..., None] // 9 == faces[:, None] // 9) & (tile[..., None] < 27)
    dora = (tile[..., None] == reader.dora[faces][:, None]) & (kinds[:, None] == 2)
    labels = torch.stack(
        (
            (same & river[:, None]).any(-1),
            (three & suited & river[:, None]).any(-1),
            state[:, 54:88].gather(1, tile) == 0.75,
            dora.any(-1),
        ),
        -1,
    ).float()
    return labels.masked_fill(tokens[:, :PAD_HAND, :1] == 0, -1)


def targets(state, tokens, reader):
    # For a tie between rivals pick the first in relative seat order.
    rival = 1 + state[:, 1:4].argmax(-1)
    b = torch.arange(len(state))
    events = tokens[:, PAD_HAND:]
    open_event = (events[..., 0] >= reader.chi) & (events[..., 0] <= reader.daiminkan)
    return torch.stack(
        (
            (12 * state[:, 16]).round() >= 3 + 4 * state[:, 88],
            state[:, 0] > state[b, rival],
            (open_event & (events[..., 5] == 0)).any(1),
            (open_event & (events[..., 5] == rival[:, None])).any(1),
            state[b, 4 + rival] > 0,
        ),
        -1,
    ).float()


def norm_input(module, args):
    x = args[0]
    return (F.layer_norm(x, (x.size(-1),)), *args[1:])


@torch.no_grad()
def features(model, batches, norm, relations=False, tower="actor", context=False):
    saved = []

    def capture(module, args, kwargs):
        saved.append((args, kwargs))

    with decoder_for(model, tower).register_forward_pre_hook(capture, with_kwargs=True):
        for obs in batches:
            x = model._inputs(obs)
            if norm:
                with model.encoder.register_forward_pre_hook(norm_input):
                    model(x, actor_only=tower == "actor")
            else:
                model(x, actor_only=tower == "actor")
            labels = hand_relations if relations else targets
            y = (
                context_targets(x[0])
                if context
                else labels(x[0], x[1], model.opponents.tiles)
            )
            yield (*saved.pop(), y)


def fit(decoder, train, test, seed, epochs, *, early=False, context=False):
    torch.manual_seed(seed)
    decoder = deepcopy(decoder).train()
    if early:
        decoder.layers[0].register_forward_pre_hook(include_seats, with_kwargs=True)
        decoder.layers[0].register_forward_hook(
            lambda module, args, result: result[:, :-5]
        )
    relations = train[0][-1].ndim == 3
    names = CONTEXT if context else RELATIONS if relations else LABELS
    head = nn.Linear(decoder.norm.normalized_shape[0], len(names))

    def select(encoded, labels):
        if relations:
            return encoded[:, 1 : PAD_HAND + 1][labels[..., 0] >= 0]
        return encoded[:, 0]

    def valid(y):
        return y[y[..., 0] >= 0] if relations else y

    opt = torch.optim.AdamW([*decoder.parameters(), *head.parameters()], lr=0.001)
    y = valid(torch.cat([row[-1] for row in train]))
    pos = (1 - y.mean(0)) / y.mean(0).clamp_min(0.01)
    start = perf_counter()
    for _ in range(epochs):
        for i in torch.randperm(len(train)):
            args, kwargs, y = train[i]
            x = select(decoder(*args, **kwargs)[0], y)
            loss = F.binary_cross_entropy_with_logits(head(x), valid(y), pos_weight=pos)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
    elapsed = perf_counter() - start
    decoder.eval()
    with torch.no_grad():
        logits = torch.cat(
            [head(select(decoder(*args, **kwargs)[0], y)) for args, kwargs, y in test]
        )
    actual = valid(torch.cat([row[-1] for row in test]))
    return {
        "seconds": round(elapsed, 2),
        "auc": {
            k: round(auc(a.numpy(), p.numpy()), 4) if a.min() != a.max() else None
            for k, a, p in zip(names, actual.T, logits.T, strict=True)
        },
    }


def run(
    folder,
    train,
    test,
    epochs,
    seed,
    variants=None,
    relations=False,
    tower="actor",
    context=False,
):
    rng = np.random.default_rng(seed)
    batches = []
    for valid, n in ((False, train), (True, test)):
        data = samples(folder, valid)
        chosen = rng.choice(len(data), n, replace=False)
        batches.extend(
            [[data[i][0] for i in chosen[lo : lo + 32]] for lo in range(0, n, 32)]
        )
        del data
    n = (train + 31) // 32
    report = {
        "train": train,
        "test": test,
        "epochs": epochs,
        "seed": seed,
        "results": {},
    }
    cfg = wk_config("WQ")
    cfg["hand_table"] = relations or context
    if context or tower != "actor":
        report.update(tower=tower, context=context)
    cfg.pop("table_self", None)
    cfg.pop("table_reads", None)
    cfg.pop("draw_recovery", None)  # Archived observations precede the draw audit.
    for details, norm in [(True, False), (False, False), (True, True)]:
        torch.manual_seed(seed)
        modes = [
            "reads_1",
            "reads_2",
            "reads_self",
            "reads_both",
            "reads_self2",
            "reads_self2_both",
            "blank",
        ]
        if context:
            modes = ["reads_both", "early_both", "blank_both", "joint_readout"]
        if not details:
            modes = [] if context else ["no_details"]
        elif norm:
            modes = [] if context else ["extra_norm"]
        if variants:
            modes = [m for m in modes if m in variants]
        if not modes:
            continue
        p = policy_from_config(dict(cfg, table_details=details)).eval()
        rows = list(features(p, batches, norm, relations, tower, context))
        labels = torch.cat([r[-1] for r in rows[n:]])
        if relations:
            labels = labels[labels[..., 0] >= 0]
            report["free_tiles"] = len(labels)
        report["test_positives"] = labels.sum(0).int().tolist()
        for key in modes:
            reads = 2 if key == "reads_2" or key.endswith("_both") else 1
            torch.manual_seed(seed)
            model = policy_from_config(
                dict(
                    cfg,
                    table_reads=reads,
                    table_fusion="joint_readout" if key == "joint_readout" else "cross",
                    table_details=details,
                    table_self=2
                    if key.startswith("reads_self2")
                    else int(key == "reads_self" or key.endswith("_both")),
                )
            )
            inp = rows
            if key in ("blank", "blank_both"):
                # Same hand and parameter budget, but the direct table keys
                # carry no information. Local features and forecasts remain.
                inp = []
                for args, kwargs, y in rows:
                    h, mask, board, *tail = args
                    board = board._replace(memory=torch.zeros_like(board.memory))
                    inp.append(((h, mask, board, *tail), kwargs, y))
            result = fit(
                decoder_for(model, tower),
                inp[:n],
                inp[n:],
                seed,
                epochs,
                early=key == "early_both",
                context=context,
            )
            report["results"][key] = dict(
                params=sum(a.numel() for a in model.parameters()), **result
            )
        del rows
    return report


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("folder", type=Path)
    ap.add_argument(
        "--variants",
        nargs="+",
        choices=(
            "reads_1",
            "reads_2",
            "reads_self",
            "reads_both",
            "reads_self2",
            "reads_self2_both",
            "blank",
            "blank_both",
            "early_both",
            "joint_readout",
            "no_details",
            "extra_norm",
        ),
    )
    ap.add_argument("--train", type=int, default=1024)
    ap.add_argument("--test", type=int, default=512)
    ap.add_argument("--epochs", type=int, default=5)
    ap.add_argument("--tower", choices=("actor", "critic"), default="actor")
    target = ap.add_mutually_exclusive_group()
    target.add_argument("--relations", action="store_true")
    target.add_argument("--context", action="store_true")
    ap.add_argument("--seed", type=int, default=1222)
    torch.set_num_threads(1)
    print(json.dumps(run(**vars(ap.parse_args())), indent=2))
