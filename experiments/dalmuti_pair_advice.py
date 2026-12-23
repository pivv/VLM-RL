"""Blinded single and paired Astra decisions on previously audited opening hands."""

import argparse
import json
from pathlib import Path

import torch

from experiments.astra_cost import cost
from experiments.astra_options import STR, Advisor, payload
from experiments.astra_selected import read_log
from experiments.dalmuti_goal_eval import load
from experiments.dalmuti_joker_pairs import leads
from experiments.dalmuti_prompt import CONTEXT, RULES

SEEDS = (274877907007, 274877907156)
PROMPT = """You play for expected placement score in each independent game.
Five opponents and the player who takes over after your first move use the same frozen PPO.
Choose your strongest first action from ALL legal moves. Give one short Korean sentence
naming the observable fact supporting your strategy. Also report a separate preference
if restricted to playing all natural 12s alone (keep) or with one J (spend).
That comparison is diagnostic only and must not restrict your main action.
Do not assume hidden cards, imply guaranteed outcomes or force different answers.
One result per id."""


def build(kind, items):
    instructions = PROMPT
    if len(items) == 2:
        instructions += """ Compare the two hands. Identify any strategically relevant
observable difference or explain why a shared choice applies. They share no deck."""
    if "pilot" in items[0]["plan"]:
        instructions += """ Reconsider your previous joint answer using the pilot
summaries. They cover only two opening alternatives followed by PPO, not a change
in the rules or proof of an optimal strategy. Mean place is better when lower.
You can retain your strategy. Never assume a particular opponent hand."""
    return payload(
        kind,
        items,
        rules=RULES,
        instructions=instructions,
        fields={
            "action": {
                "type": "string",
                "enum": sorted({m for i in items for m in i["state"]["legal"]}),
            },
            "evidence": STR,
            "preference": {"type": "string", "enum": ["keep", "spend"]},
        },
    )


def request(obs, position, total):
    # Context and order belong to the cache key. Never reuse a single answer for a pair.
    return {
        "plan": {"position": position, "tables": total},
        "state": CONTEXT.handoff(obs, []),
    }


def pilot(row, varied):
    # Equal budget. Neither the 256 fresh deals nor their scores enter a request.
    if min(len(row[k]) for k in ("keep", "spend")) < 32:
        raise ValueError("incomplete pilot")
    return {
        "paired_trials": 32,
        "opponents": "32 different compatible hidden deals"
        if varied
        else "one hidden deal repeated 32 times with fresh policy draws",
        "mean_place": {k: sum(row[k][:32]) / 32 for k in ("keep", "spend")},
    }


def compare(model, out, budget, source=None):
    games = dict(leads(model, SEEDS))
    tables = {s: games[s].observe(games[s].turn) for s in SEEDS}
    answers = {}
    logs = []
    for label, order in (
        ("A", SEEDS[:1]),
        ("B", SEEDS[1:]),
        ("AB", SEEDS),
        ("BA", SEEDS[::-1]),
    ):
        path = out / f"blind-{label}.jsonl"
        advisor = Advisor(path, max(0, budget - len(logs)), build=build)
        items = [request(tables[s], i, len(order)) for i, s in enumerate(order)]
        result = advisor.get("play", items, len(items))
        if any(x["preference"] not in ("keep", "spend") for x in result):
            raise ValueError("missing preference")
        answers[label] = dict(zip(label, result, strict=True))
        logs.extend(read_log(path))
    if source:
        for label, prefix in (("fixed", ""), ("varied", "hidden-")):
            trial = {
                r["seed"]: r
                for i in (0, 192)
                for r in read_log(source / f"joker-{prefix}{i}.jsonl")
            }
            items = [request(tables[s], i, 2) for i, s in enumerate(SEEDS)]
            for item, key, seed in zip(items, "AB", SEEDS, strict=True):
                if tuple(trial[seed]["hand"]) != tables[seed].hand:
                    raise ValueError("pilot hand changed")
                item["plan"].update(
                    previous=answers["AB"][key],
                    pilot=pilot(trial[seed], label == "varied"),
                )
            path = out / f"review-{label}.jsonl"
            advisor = Advisor(path, max(0, budget - len(logs)), build=build)
            result = advisor.get("play", items, 2)
            answers[label] = dict(zip("AB", result, strict=True))
            logs.extend(read_log(path))
    record = {"choices": answers, "usage": cost(logs)}
    (out / ("feedback.json" if source else "blind.json")).write_text(
        json.dumps(record, indent=2, ensure_ascii=False)
    )
    return record


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--calls", type=int, default=0, choices=range(7))
    parser.add_argument("--pilot", type=Path)
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    torch.set_num_threads(1)
    print(compare(load(args.checkpoint), args.out, args.calls, args.pilot))
