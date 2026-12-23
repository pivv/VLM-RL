"""Query Astra once per distinct public request in the frozen selector audit."""

import argparse
import csv
import hashlib
import json
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from vlm_rl.envs.blackjack import DECLINE, INSURE, NAMES, Blackjack
from vlm_rl.intervention import Request
from vlm_rl.rollout import PolicyStep

from .blackjack_prompt import make_guide

DATA = Path("docs/blackjack")


def recover(row):
    """All selected prefixes are empty or one insurance decision."""
    env = Blackjack()
    seed = int(row["seed"]) + 1000000 + 512 * int(row["batch"]) + int(row["episode"])
    obs = env.reset(seed)
    history = ()
    if int(row["step"]):
        action = INSURE if int(row["insured"]) else DECLINE
        result = env.step(action)
        history = (PolicyStep(obs, action, result.reward, 0.0, 0.0),)
        obs = result.observation
    if (
        len(history) != int(row["step"])
        or len(obs.legal) < 2
        or obs.upcard != int(row["dealer"])
        or obs.insured != bool(int(row["insured"]))
        or obs.active != int(row["active"])
        or obs.hands != (tuple(map(int, row["hands"].split("+"))),)
    ):
        raise ValueError("public state mismatch")
    return Request(obs, history, 1)


def selected():
    guide = make_guide(True, 1)
    with (DATA / "picks.csv").open() as f:
        for row in csv.DictReader(f):
            if row["method"] != "diverse_untried":
                continue
            request = recover(row)
            payload = json.dumps(guide.payload(request), sort_keys=True)
            yield row, request, hashlib.sha256(payload.encode()).hexdigest()


def read_log(path):
    return (
        [json.loads(line) for line in path.read_text().splitlines()]
        if path.exists()
        else []
    )


def query(key, request):
    guide = make_guide(True, 1)
    record = {"key": key, "model": guide.model}
    try:
        plan = guide(request)
        action = plan.actions[0]
        if action not in request.observation.legal:
            raise ValueError("illegal response")
        record.update(action=NAMES[action], strategy=plan.strategy)
    except ValueError as e:
        record.update(error=str(e))
    record.update(
        input_tokens=guide.input_tokens,
        output_tokens=guide.output_tokens,
        cached_tokens=guide.cached_tokens,
    )
    return record


def fetch(path, budget):
    requests = {key: req for _, req, key in selected()}
    log = read_log(path)
    for item in log:
        if "action" in item:
            requests.pop(item["key"], None)
    limit = max(0, min(budget, 120) - len(log))
    print(f"{len(requests)} remaining prompts, up to {limit} new requests", flush=True)
    if not requests or not limit:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(max_workers=4) as pool, path.open("a") as f:
        jobs = list(requests.items())[:limit]
        for i in range(0, len(jobs), 4):
            pending = [pool.submit(query, k, r) for k, r in jobs[i : i + 4]]
            failures = 0
            for future in as_completed(pending):
                result = future.result()
                print(json.dumps(result), file=f, flush=True)
                if "error" in result:
                    print(result["error"], flush=True)
                    failures += 1
            print(f"{min(i + 4, len(jobs))} of {len(jobs)} attempted", flush=True)
            if failures == len(pending):
                break


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--log", type=Path, default=Path("runs/astra-selected.jsonl"))
    p.add_argument(
        "--calls", type=int, default=0, help="Total attempts including saved calls"
    )
    args = p.parse_args()
    fetch(args.log, args.calls)
