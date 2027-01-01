"""CPU table shards and a single batched inference owner (CPU or CUDA).

Workers own the Python rules, features and target labels. Neither parameters
nor CUDA contexts cross process boundaries. Only the learner samples actions
from the frozen policy and optional historical opponent for each update.
"""

import multiprocessing as mp
from collections import Counter, defaultdict
from traceback import format_exc
from types import SimpleNamespace

import numpy as np
import torch

from experiments.mahjong_recipe import CALIBRATED_METRICS, FORECAST_METRICS
from vlm_rl.envs.mahjong import (
    hand_forecast,
    latency,
    opponents,
    oracle_forecast,
    preview_reuse,
    vrpo,
    wu_review,
)
from vlm_rl.envs.mahjong.policy import MahjongPolicy


@latency.timed("inference")
@torch.no_grad()
def policy_forward(model, obs, forecast, dispatch=None):
    """Only the frozen forward can run before the last host turn commits."""
    inputs = model._inputs(obs)
    central = getattr(dispatch, "central", False)
    practice = getattr(dispatch, "practice", False)
    if central or practice:
        inputs = (*inputs, vrpo.hands(dispatch, model.oracle_forecast))
    output = model(
        inputs,
        **({"practice": True} if practice else {}),
        **(
            {
                "vector_q": True,
                "action_values": True,
                "forecast_predictions": bool(forecast),
                "predictions": forecast in ("risk", "defense"),
            }
            if central
            else {
                "forecast_predictions": True,
                "predictions": forecast in ("risk", "defense"),
                **({"action_values": True} if forecast == "defense" else {}),
            }
            if forecast
            else {}
        ),
    )
    return inputs, output


def sample_actions(logits, uniforms):
    lp = logits.log_softmax(-1)
    u = uniforms.to(lp.device, non_blocking=True)
    cdf = lp.double().softmax(-1).cumsum(-1)
    return (cdf < (u * cdf[:, -1])[:, None]).sum(-1), lp


@latency.timed("inference")
@torch.no_grad()
def infer(
    model, obs, uniforms, forecast, *, actor_only=False, dispatch=None, capture=None
):
    # Queue the frozen-policy sampling variates before the forward pass.
    # new_tensor() here used to block until the whole actor had finished.
    u = torch.as_tensor(uniforms, dtype=torch.float64)
    if getattr(getattr(dispatch, "pool", None), "cuda", False):
        u = u.to(dispatch.pool.states.device, non_blocking=True)
    if actor_only:
        trace = getattr(getattr(dispatch, "pool", None), "trials", None) is not None
        logits = getattr(dispatch, "joint_logits", None)
        if logits is not None:
            dispatch.joint_logits = None
        elif trace or getattr(dispatch, "rollin", None) is not None:
            inputs = model._inputs(obs)
            dispatch.rollin_inputs = inputs
            logits = model(inputs, actor_only=True)[0]
        else:
            logits = model.action_logits(obs)
    else:
        ready = getattr(dispatch, "prepared_forward", None)
        if ready is None:
            inputs, output = policy_forward(model, obs, forecast, dispatch)
        else:
            dispatch.prepared_forward = None
            inputs, output = ready
        logits, values = output[:2]
    actions, lp = sample_actions(logits, u)
    if actor_only:
        if dispatch is not None:
            if trace and dispatch.specs is not None:
                from vlm_rl.envs.mahjong import wu_link

                wu_link.trial_reply(
                    dispatch.pool, dispatch.specs, actions, dispatch.rollin_inputs
                )
            if getattr(dispatch, "rollin", None) is not None:
                wave, take, index = dispatch.rollin
                wave.record(dispatch.rollin_inputs, actions, lp, take, index)
                dispatch.rollin_inputs = dispatch.rollin = None
            # PRISM never appends to the normal PPO trajectory.
            dispatch.preview = None
            dispatch.submit(actions)
            if actions.is_cuda:
                if getattr(dispatch, "pipeline", False):
                    ready, host = _copy_results(
                        (actions, *dispatch.fields()), deferred=True
                    )

                    def finish_branch():
                        wu_review.wait_report(ready, "prism_report_wait_ns")
                        dispatch.receive(host[1:])
                        return [(a,) for a in host[0].tolist()]

                    return finish_branch
                actions, *side = _copy_results((actions, *dispatch.fields()))
                dispatch.receive(side)
        return [(a,) for a in actions.tolist()]
    log_probs = lp.gather(1, actions[:, None]).flatten()
    central = getattr(dispatch, "central", False)
    if central:
        vectors = output[-1]
        baselines, chosen = vrpo.snapshot(logits, vectors, actions)
        if dispatch.prism:
            dispatch.oracle_review = vrpo.contrasts(
                logits, vectors, actions, baselines, chosen
            )
        output = output[:-1]
        if forecast == "defense":
            output = (*output, vectors[..., 0])
    forecast_rows = (
        hand_forecast.selected_tensor(
            output[-2 if forecast == "defense" else -1], obs, actions
        )
        if forecast
        else None
    )
    risk = policy_best = q_best = None
    if forecast in ("risk", "defense"):
        p = output[2]
        danger = (
            p[:, :, :1].sigmoid()
            * p[:, :, 1 + opponents.FACES : opponents.TARGET_SHAPE[1]].sigmoid()
        )
        if forecast == "defense":
            if getattr(model, "decision_tokens", False) and getattr(
                model, "tile_safety", False
            ):
                safe = inputs[8].transpose(1, 2)
            else:
                safe = torch.as_tensor(
                    np.stack([o.safety.T for o in obs]), device=p.device
                )
            danger = danger.masked_fill(safe != 0, 0)
            q = output[-1].masked_fill(~logits.isfinite(), -torch.inf)
            policy_best = logits.argmax(-1)
            q_best = q.argmax(-1)
            special = getattr(getattr(dispatch, "reservoir", None), "special", None)
            if special is not None and (special.prediction or special.coverage):
                from experiments.mahjong_wu_special import readings

                dispatch.prediction_reviews = readings(p, output[-2].players)
        risk = danger.sum(1)
    if dispatch is not None:
        if getattr(dispatch, "preview", None) is not None and capture is not None:
            dispatch.preview.capture = capture[0]
        if getattr(dispatch, "standing_source", None) is not None:
            oracle_forecast.remember(dispatch, inputs, actions)
        if getattr(dispatch, "ranked", False):
            dispatch.prism_logits = logits
            dispatch.prism_q = output[-1] if forecast == "defense" else None
        dispatch.submit(
            actions,
            inputs[:21] if central or getattr(dispatch, "practice", False) else inputs,
            risk,
            log_probs,
            policy_best,
            q_best,
        )
    result = _host_results(
        obs,
        actions,
        log_probs,
        values,
        forecast_rows,
        risk,
        policy_best,
        q_best,
        dispatch,
    )
    if capture is not None:
        cache, lanes = capture
        decision = getattr(dispatch, "decisions", None)
        if decision is None:
            cache.append(obs, inputs, lanes)
        else:
            selected, tags = decision
            records = torch.stack(
                (actions.double(), log_probs.double(), values.double()), 1
            )
            if central:
                records = torch.cat((records, baselines.double(), chosen.double()), 1)
            cache.append(
                obs,
                inputs,
                lanes,
                (selected, tags, records.index_select(0, selected)),
                review=(logits, vectors) if central and dispatch.prism else None,
            )
    return result


def _copy_results(fields, *, deferred=False):
    # Start with wider elements for correct alignment even on odd-sized batches.
    order = sorted(
        (i for i, x in enumerate(fields) if x is not None),
        key=lambda i: fields[i].element_size(),
        reverse=True,
    )
    # A one-element strided column is already "contiguous" to PyTorch.
    # Append a unit-stride axis before the dtype view for final single-table batches.
    raw = torch.cat(
        [fields[i].reshape(-1).unsqueeze(-1).view(torch.uint8).flatten() for i in order]
    )
    if deferred:
        ready, raw = wu_review.stage_report(raw)
    else:
        raw = raw.cpu()
    host = [None] * len(fields)
    offset = 0
    for i in order:
        x = fields[i]
        n = x.numel() * x.element_size()
        host[i] = raw[offset : offset + n].view(x.dtype).reshape(x.shape)
        offset += n
    return (ready, host) if deferred else host


def _host_results(
    obs, actions, log_probs, values, forecasts, risk, policy_best, q_best, dispatch=None
):
    # One batched copy for the CPU event/label consumer. Keep the source
    # precision and integer indices, including when AMP or double is enabled.
    fields = (actions, log_probs, values, forecasts, risk, policy_best, q_best)
    if actions.is_cuda:
        if getattr(dispatch, "pipeline", False):
            ready, host = _copy_results((*fields, *dispatch.fields()), deferred=True)

            def consume():
                wu_review.wait_report(ready, "report_wait_ns")
                dispatch.receive(host[7:])
                if host[3] is not None:
                    host[3] = host[3].clone()
                return _host_results(obs, *host[:7])

            return consume
        if dispatch is not None:
            results = _copy_results((*fields, *dispatch.fields()))
            dispatch.receive(results[len(fields) :])
            fields = results[: len(fields)]
            # A retained forecast must not pin an entire batch of private
            # targets, transition reports and PRISM metadata in host RAM.
            if fields[3] is not None:
                fields[3] = fields[3].clone()
        else:
            fields = _copy_results(fields)
    actions, log_probs, values, forecasts, risk, policy_best, q_best = fields
    forecasts = forecasts.numpy() if forecasts is not None else None
    risk = risk.numpy() if risk is not None else None
    if policy_best is not None:
        policy_best, q_best = policy_best.tolist(), q_best.tolist()
    rows = []
    for i, o in enumerate(obs):
        row = None
        if forecasts is not None:
            chosen = o.decision if hasattr(o, "decision") else len(o.choices) > 1
            if chosen:
                row = forecasts[i]
        if risk is not None:
            signal = (
                risk[i] if policy_best is None else (risk[i], policy_best[i], q_best[i])
            )
            row = (row, signal)
        rows.append(row)
    return list(
        zip(actions.tolist(), log_probs.tolist(), values.tolist(), rows, strict=True)
    )


class View:
    """Only metadata needed for MahjongPolicy.encode and auxiliary labels."""

    encode = MahjongPolicy.encode

    def __init__(self, p, *, remote=False):
        self.call_head = getattr(p, "call_head", None)
        self.rank_changes = getattr(p, "rank_changes", False)
        self.wait_profiles = getattr(p, "wait_profiles", False)
        self.opponent_shanten = getattr(p, "opponent_shanten", False)
        self.whole_waits = getattr(p, "whole_waits", False)
        self.action_payments = getattr(p, "action_payments", False)
        self.score_routes = getattr(p, "score_routes", False)
        self.turn_forecasts = getattr(p, "turn_forecasts", False)
        self.draw_recovery = getattr(p, "draw_recovery", False)
        self.decision_tokens = getattr(p, "decision_tokens", False)
        self.greedy_previews = (
            None if remote or not self.decision_tokens else p.greedy_previews
        )
        self.calculated_hand = getattr(p, "calculated_hand", False)
        self.independent_hand = getattr(p, "independent_hand", False)
        self.placement_outcomes = getattr(p, "placement_outcomes", False)
        self.public_interaction = getattr(p, "public_interaction", False)
        self.all_seat_ranks = getattr(p, "all_seat_ranks", False)
        for key in (
            "structured_aux",
            "public_players",
            "riichi_context",
            "opponent_history",
            "yaku_features",
            "plans",
            "yaku_widths",
            "discard_context",
            "call_routes",
            "opponent_tiles",
            "match_format",
            "has_forecast",
            "rank_forecast",
            "rank_utility",
            "extended_plans",
            "grouped_responses",
            "tile_safety",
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
    return (
        id(obs),
        ("open", id(obs)),
        ("forecast", id(obs)),
        ("branch", id(obs)),
        ("rank", id(obs)),
        ("risk_error", id(obs)),
        ("hand_rank", id(obs)),
        ("rival_final", id(obs)),
        ("rival_hand", id(obs)),
    )


def _work(pipe, view, driver=None):
    if driver is None:
        from experiments.mahjong_ppo import play as driver

    torch.set_num_threads(1)

    def remote(model, obs, u, forecast, *, actor_only=False):
        pipe.send(("infer", model is not view, obs, u, forecast, actor_only))
        return pipe.recv()

    def preview(other, rows):
        pipe.send(("preview", other, rows))
        return pipe.recv()

    try:
        while (request := pipe.recv()) is not None:
            seeds, kwargs, league, labels = request
            supervision = {} if labels else None
            rival = View(view, remote=True) if league else None
            if view.decision_tokens:
                view.greedy_previews = lambda rows: preview(False, rows)
                if rival is not None:
                    rival.greedy_previews = lambda rows: preview(True, rows)
            paths, stats = driver(
                view,
                seeds,
                **kwargs,
                supervision=supervision,
                rival=rival,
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
    metrics = (
        CALIBRATED_METRICS
        if any("forecast_calibration_samples" in shard for shard in stats)
        else FORECAST_METRICS
    )
    denom = {
        "forecast_" + metric: "forecast_" + key
        for key, names in metrics.items()
        for metric in names
    }
    for shard in stats:
        for key in shard:
            if key.startswith("forecast.") and key.endswith((".mean", ".brier")):
                denom[key] = "forecast_samples"
        total.update(
            {
                k: v
                for k, v in shard.items()
                if k not in denom and v is not None and k not in ("grp", "yaku_samples")
            }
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
    if any("yaku_samples" in s for s in stats):
        total["yaku_samples"] = [
            row for s in stats for row in s.get("yaku_samples", ())
        ]
    games = [g for shard in stats for g in shard.get("grp", ())]
    if games:
        total["grp"] = sorted(games, key=lambda g: g["seed"])
    return dict(total)


class ParallelTables:
    def __init__(self, policy, workers, *, driver=None):
        ctx = mp.get_context("spawn")
        self.jobs = []
        for _ in range(workers):
            client, server = ctx.Pipe()
            p = ctx.Process(
                target=_work,
                args=(server, View(policy, remote=True), driver),
                daemon=True,
            )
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

    def collect(
        self, policy, seeds, *, supervision=None, rival=None, predict=infer, **kwargs
    ):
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
        pending = {}
        while active:
            groups = defaultdict(list)
            previews = defaultdict(list)
            for c in active:
                kind, *row = c.recv()
                if kind == "error":
                    raise RuntimeError(row[0])
                if kind == "preview":
                    other, rows = row
                    previews[other].append((c, rows))
                elif kind == "done":
                    results[c] = row
                else:
                    other, obs, u, forecast, actor_only = row
                    groups[other, forecast, actor_only].append((c, obs, u))
            active = [c for c in active if c not in results]
            # Each worker sends its decision immediately after previewing.
            # Only the owner holds tensors, for one round-trip on this pipe.
            previous, pending = pending, {}
            for other, requests in previews.items():
                owner = rival if other else policy
                jobs = preview_reuse.Batch([], [])
                for _, rows in requests:
                    jobs.links.extend(getattr(rows, "links", ()))
                    jobs.extend(rows)
                cuts = owner.greedy_previews(jobs)
                offset = 0
                for c, rows in requests:
                    if jobs.predictions is not None and getattr(rows, "links", None):
                        pending[c] = (offset, jobs.predictions)
                    c.send(cuts[offset : offset + len(rows)])
                    offset += len(rows)
            for (other, forecast, actor_only), rows in groups.items():
                combined, links, source = [], [], None
                for c, obs, _ in rows:
                    if c in previous and getattr(obs, "links", None):
                        start, source = previous[c]
                        links.extend(
                            (len(combined) + i, start + j, same)
                            for i, j, same in obs.links
                        )
                    combined.extend(obs)
                if links:
                    combined = preview_reuse.Batch(combined, links, source)
                predictions = predict(
                    rival if other else policy,
                    combined,
                    [u for _, _, us in rows for u in us],
                    forecast,
                    actor_only=actor_only,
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
