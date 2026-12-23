"""CPU table shards and a single batched inference owner (CPU or CUDA).

Workers own the Python rules, features and target labels. Neither parameters
nor CUDA contexts cross process boundaries. Only the learner samples actions
from the frozen policy and optional historical opponent for each update.
"""

import multiprocessing as mp
from collections import Counter, defaultdict
from traceback import format_exc
from types import SimpleNamespace

import torch

from experiments.mahjong_recipe import FORECAST_METRICS
from vlm_rl.envs.mahjong import hand_forecast
from vlm_rl.envs.mahjong.policy import MahjongPolicy


@torch.no_grad()
def infer(model, obs, uniforms, forecast):
    output = model(
        model._inputs(obs), **({"forecast_predictions": True} if forecast else {})
    )
    logits, values = output[:2]
    lp = logits.log_softmax(-1)
    u = lp.new_tensor(uniforms, dtype=torch.float64)
    cdf = lp.double().softmax(-1).cumsum(-1)
    actions = (cdf < (u * cdf[:, -1])[:, None]).sum(-1)
    log_probs = lp.gather(1, actions[:, None]).flatten()
    pred = hand_forecast.selected(output[2], obs, actions) if forecast else {}
    return list(
        zip(
            actions.tolist(),
            log_probs.tolist(),
            values.tolist(),
            [pred.get(id(o)) for o in obs],
            strict=True,
        )
    )


class View:
    """Only metadata needed for MahjongPolicy.encode and auxiliary labels."""

    encode = MahjongPolicy.encode

    def __init__(self, p):
        for key in (
            "structured_aux",
            "public_players",
            "riichi_context",
            "opponent_history",
            "yaku_features",
            "plans",
            "match_format",
            "has_forecast",
        ):
            setattr(self, key, getattr(p, key))
        for key in ("actions", "shape_projection", "open_hand"):
            setattr(self, key, True if getattr(p, key) is not None else None)
        self.opponents = None
        if p.opponents is not None:
            self.opponents = SimpleNamespace(
                **{
                    k: True if getattr(p.opponents, k) is not None else None
                    for k in ("points", "calls")
                }
            )


def keys(obs):
    return id(obs), ("open", id(obs)), ("forecast", id(obs))


def _work(pipe, view):
    from experiments.mahjong_ppo import play

    torch.set_num_threads(1)

    def remote(model, obs, u, forecast):
        pipe.send(("infer", model is not view, obs, u, forecast))
        return pipe.recv()

    try:
        while (request := pipe.recv()) is not None:
            seeds, kwargs, league, labels = request
            supervision = {} if labels else None
            paths, stats = play(
                view,
                seeds,
                **kwargs,
                supervision=supervision,
                rival=View(view) if league else None,
                predict=remote,
            )
            # id() only has meaning within this process. Send labels in the
            # exact same order as the steps and re-key them in the parent.
            rows = (
                [
                    tuple(supervision.get(k) for k in keys(s.obs))
                    for p in paths
                    for s in p.steps
                ]
                if labels
                else []
            )
            pipe.send(("done", paths, stats, rows))
            del paths, rows, supervision
    except EOFError:
        return
    except Exception:  # noqa: BLE001 - propagate the worker traceback across the pipe
        pipe.send(("error", format_exc()))
    finally:
        pipe.close()


def merge(stats):
    total = Counter()
    denom = {
        "forecast_" + metric: "forecast_" + key
        for key, names in FORECAST_METRICS.items()
        for metric in names
    }
    for shard in stats:
        for key in shard:
            if key.startswith("forecast.") and key.endswith((".mean", ".brier")):
                denom[key] = "forecast_samples"
        total.update(
            {k: v for k, v in shard.items() if k not in denom and v is not None}
        )
    for key, d in denom.items():
        if total[d] and any(key in s for s in stats):
            total[key] = sum(s.get(key, 0) * s.get(d, 0) for s in stats) / total[d]
    for key, n, d in (
        ("win_rate", "wins", "seat_rounds"),
        ("deal_in_rate", "dealt_in", "seat_rounds"),
        ("tenpai_rate", "tenpai", "draw_seats"),
        ("tie_rate", "ties", "matches"),
    ):
        total[key] = total[n] / total[d] if total[d] else None
    return dict(total)


class ParallelTables:
    def __init__(self, policy, workers):
        ctx = mp.get_context("spawn")
        self.jobs = []
        for _ in range(workers):
            client, server = ctx.Pipe()
            p = ctx.Process(target=_work, args=(server, View(policy)), daemon=True)
            p.start()
            server.close()
            self.jobs.append((client, p))

    def __enter__(self):
        return self

    def __exit__(self, kind, *_):
        for pipe, p in self.jobs:
            if p.is_alive():
                if kind is None:
                    pipe.send(None)
                else:
                    p.terminate()
            pipe.close()
            p.join()

    def collect(self, policy, seeds, *, supervision=None, rival=None, **kwargs):
        active = [c for c, _ in self.jobs[: len(seeds)]]
        for i, c in enumerate(active):
            c.send(
                (
                    seeds[i :: len(active)],
                    kwargs,
                    rival is not None,
                    supervision is not None,
                )
            )
        results = {}
        while active:
            groups = defaultdict(list)
            for c in active:
                kind, *row = c.recv()
                if kind == "error":
                    raise RuntimeError(row[0])
                if kind == "done":
                    results[c] = row
                else:
                    other, obs, u, forecast = row
                    groups[other, forecast].append((c, obs, u))
            active = [c for c in active if c not in results]
            for (other, forecast), rows in groups.items():
                predictions = infer(
                    rival if other else policy,
                    [o for _, obs, _ in rows for o in obs],
                    [u for _, _, us in rows for u in us],
                    forecast,
                )
                offset = 0
                for c, obs, _ in rows:
                    c.send(predictions[offset : offset + len(obs)])
                    offset += len(obs)
        paths = []
        stats = []
        for c, _ in self.jobs[: len(seeds)]:
            batch, counts, labels = results[c]
            paths.extend(batch)
            stats.append(counts)
            if supervision is not None:
                for s, row in zip(
                    (s for p in batch for s in p.steps), labels, strict=True
                ):
                    for k, v in zip(keys(s.obs), row, strict=True):
                        if v is not None:
                            supervision[k] = v
        return paths, merge(stats)
