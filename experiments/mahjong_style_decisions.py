"""Probe-only public features from WN. Private hands are used to define eligibility."""

import argparse
from dataclasses import replace
import gzip
import json
from pathlib import Path
from random import Random
from types import SimpleNamespace

import numpy as np
import torch

from experiments.mahjong_tenhou_archive import public_events
from experiments.mahjong_tenhou_probe import load
from vlm_rl.envs.mahjong.calls import Calls
from vlm_rl.envs.mahjong.constants import PAD_HAND
from vlm_rl.envs.mahjong.env import Choice, Observation, PublicSeat
from vlm_rl.envs.mahjong.policy import FACE, encode
from vlm_rl.envs.mahjong.response_decoder import expand_events


def offers(board, source, tile, seats):
    """Only for filtering and labels. Never give the predictor the legal options."""
    for j in (1, 2, 3):
        target = (source + j) % 4
        if seats[target].reached:
            continue
        if board.compute_pon_availables(target, source, tile) or (
            j == 1 and board.compute_chi_availables(target, source, tile)
        ):
            yield target


def decisions(events, rng, fraction, *, labels_only=False):
    """Before the next draw a call by another seat censors our response."""
    _, _, indicators, hands, _, _, dealer, round_id, honba, sticks, points = events[0]
    scores = list(points)
    board = Calls()
    board.players = [SimpleNamespace(hand=list(h)) for h in hands]
    seats = [PublicSeat((), (), (), (), False) for _ in range(4)]
    history = []
    remaining = 70
    dora = list(indicators)
    for i, (event, m) in enumerate(public_events(events)):
        tag = event[0]
        if tag == "tuvw":
            board.players[event[1]].hand.append(event[2])
            remaining -= 1
        elif tag == "dora":
            dora.append(event[1])
        elif tag == "reach" and event[2] == 2:
            scores[event[1]] -= 10
            sticks += 1
        if m is None:
            continue
        s = m.seat
        hand = board.players[s].hand
        seat = seats[s]
        if tag == "n":
            removed = (
                m.tiles[-1:]
                if m.kind == "chakan"
                else tuple(tile for j, tile in enumerate(m.tiles) if j != m.called)
            )
            for tile in removed:
                hand.remove(tile)
            seats = [replace(p, ippatsu=False) if p.ippatsu else p for p in seats]
            history.append(m)
            continue
        tile = m.tiles[0]
        declaration = m.kind == "riichi"
        seats[s] = replace(
            seat,
            discards=seat.discards + (tile,),
            reach_discards=seat.reach_discards + (declaration,),
            reached=seat.reached or declaration,
            ippatsu=declaration,
            double_riichi=seat.double_riichi
            or (
                declaration
                and not seat.discards
                and all(x.kind in ("discard", "riichi") for x in history)
            ),
        )
        hand.remove(tile)
        history.append(m)
        if not remaining or rng.random() >= fraction:
            continue
        j = i + 1
        while j < len(events) and events[j][0] in ("reach", "dora"):
            j += 1
        if j == len(events):  # terminal ron, abort or draw
            continue
        response = events[j]
        caller = response[2] if response[0] == "n" else None
        if caller is not None and response[1] not in ("chi", "pon", "daiminkan"):
            raise ValueError("unexpected response")
        if caller is None and response[0] != "tuvw":
            raise ValueError("no following draw")
        eligible = list(offers(board, s, tile, seats))
        if caller is not None and caller not in eligible:
            raise ValueError("historical call unavailable under engine rules")
        for target in eligible:
            if caller is not None and caller != target:
                continue
            if labels_only:
                yield target, (target - s) % 4, int(caller == target)
                continue
            # Only public state up to and including the offer. No player's
            # private tiles, observed response, or legal mask enters WN.
            view = Observation(
                s,
                169,
                round_id,
                dealer,
                honba,
                sticks,
                tuple(scores),
                remaining,
                tuple(dora),
                tuple(seats),
                (),
                (Choice("discard", (tile,)),),
                history=tuple(history),
            )
            obs = encode(view, riichi_context=True)
            tokens = expand_events(obs.tokens, view.history)
            yield (
                target,
                (target - s) % 4,
                obs.state,
                tokens,
                obs.riichi,
                FACE[tile],
                int(caller == target),
            )


@torch.no_grad()
def embed(policy, batch):
    targets, rel, state, tokens, flags, face, label = zip(*batch, strict=True)
    n = len(batch)
    pad = np.zeros((n, max(map(len, tokens)), tokens[0].shape[-1]), np.int64)
    for i, t in enumerate(tokens):
        pad[i, : len(t)] = t
    t = torch.from_numpy(pad)
    state = torch.from_numpy(np.stack(state))
    flags = torch.from_numpy(np.stack(flags))
    previous = torch.zeros(n, 4, 16, 12)
    memory = policy._public_memory(state, t, previous=previous, flags=flags)
    seats = policy.opponents.public_queries(state, t, memory, previous, flags)
    who = torch.tensor(rel)
    # A shared, frozen current-hand context in all variants.
    context = torch.cat(
        (
            seats[torch.arange(n), who],
            memory[
                torch.arange(n), torch.tensor(list(map(len, tokens))) - PAD_HAND + 4
            ],
            policy.public_inputs.face(torch.tensor(face)),
            torch.nn.functional.one_hot(who - 1, 3).float(),
        ),
        -1,
    )
    return context.float().numpy()


def collect(directory, checkpoint, cohort, limit, fraction):
    policy, variant = load(checkpoint)
    if variant != "wn":
        raise ValueError("expected WN public encoder")
    rng = Random(1222)
    rows = []
    contexts = []
    people = []
    histories = []
    batch = []
    with gzip.open(directory / (cohort + ".jsonl.gz"), "rt") as f:
        for i, line in enumerate(f):
            if i >= limit:
                break
            sample = json.loads(line)
            if not sample["probe_only"]:
                raise ValueError("separate probe corpus required")
            people.append(sample["users"])
            prior = np.zeros((4, 128, 12), np.uint8)
            for s, h in enumerate(sample["previous"]):
                if h:
                    prior[s, : len(h)] = h
            histories.append(prior)
            for events in sample["rounds"]:
                for r in decisions(events, rng, fraction):
                    rows.append((i, r[0], r[1], r[-1]))
                    batch.append(r)
                    if len(batch) == 64:
                        contexts.append(embed(policy, batch))
                        batch.clear()
            if i % 100 == 0:
                print(cohort, i, len(rows), flush=True)
    if batch:
        contexts.append(embed(policy, batch))
    np.savez(
        directory / f"{cohort}.npz",
        context=np.concatenate(contexts),
        history=np.stack(histories),
        users=np.asarray(people),
        rows=np.asarray(rows),
        probe_only=True,
    )
    print(cohort, len(rows), len(people), len(set(np.ravel(people))))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("cohort", choices=("fit", "test"))
    parser.add_argument("--limit", type=int, default=1024)
    parser.add_argument("--fraction", type=float, default=0.25)
    collect(**vars(parser.parse_args()))
