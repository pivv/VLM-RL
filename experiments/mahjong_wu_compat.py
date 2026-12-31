"""Standalone WU equivalence check. No training, opponents, or checkpoint writes."""

import argparse
import faulthandler
import hashlib
import json
import os
import time
from collections import Counter
from random import Random
from types import SimpleNamespace

import torch

from experiments import mahjong_changes as changes
from experiments import mahjong_counterfactual as cf
from experiments import mahjong_rare as rare
from experiments import mahjong_tactics as tactics
from experiments import mahjong_yaku_review as yaku
from experiments.mahjong_arena_speed import model_for
from experiments.mahjong_call_drills import call_table
from experiments.mahjong_decision_drills import DRILLS, decision_table
from experiments.mahjong_defense import DefenseReview
from experiments.mahjong_parallel import infer
from experiments.mahjong_yaku_drills import exercise
from play.mahjong.table import Table
from vlm_rl.envs.mahjong import (
    latency,
    preview_reuse,
    wt_batch,
    wt_kernels,
    wu_front,
    wu_jobs,
    wu_resident,
    wu_review,
    wu_table,
    wu_turn,
    wu_wall,
)

_COMPAT_U = 0.37


def _actor_audit(x, y):
    """Bound the policy change, including the exact draw used by infer below."""
    if x.shape != y.shape or x.dtype != y.dtype or x.ndim != 2:
        raise AssertionError("actor layout changed")
    mask = x.isneginf()
    if not torch.equal(mask, y.isneginf()) or mask.all(1).any():
        raise AssertionError("actor legal mask changed or no legal action")
    if not (torch.isfinite(x[~mask]).all() and torch.isfinite(y[~mask]).all()):
        raise AssertionError("non-finite legal logit")

    def policy(logits):
        probs = logits.log_softmax(-1).double().softmax(-1)
        cdf = probs.cumsum(-1)
        sampled = (cdf < (_COMPAT_U * cdf[:, -1])[:, None]).sum(-1)
        return probs, sampled

    p, a = policy(x)
    q, b = policy(y)
    delta = (x - y).masked_fill(mask, 0).abs()
    tv = (p - q).abs().sum(-1) / 2
    greedy = x.argmax(-1) != y.argmax(-1)
    summary = (
        f"logit_max={delta.max().item():.7g} tv_max={tv.max().item():.7g} "
        f"greedy_changed={greedy.sum().item()} sampled_changed={(a != b).sum().item()}"
    )
    # For a binary decision, the maximum sigmoid slope is 1/4. Also
    # require total variation <= 1e-5 directly for *every* action set.
    if delta.max() > 4e-5 or tv.max() > 1e-5 or greedy.any() or not torch.equal(a, b):
        raise AssertionError(summary)
    return summary


def _compare_front_outputs(model, resident, reference):
    """Compare the same prediction workload on both input implementations."""
    # Inputs carries one-shot predictions. tuple() discards them and changes
    # the observer batch (and potentially CUDA's floating-point reductions).
    cached = isinstance(resident, preview_reuse.Inputs)
    if cached != isinstance(reference, preview_reuse.Inputs):
        raise ValueError(
            "WU preview reuse differs between resident and reference inputs"
        )
    modes = []
    if cached:
        modes.append(("reuse", resident, reference))
    modes.append(("recompute", tuple(resident), tuple(reference)))

    def forward(inputs):
        capture = SimpleNamespace()
        options = {"_capture": capture} if len(inputs) == 21 else {}
        return model(inputs, action_values=True, **options), capture

    # Report both modes even on failure. A cache-only discrepancy needs a
    # different fix from one that survives a full observer recomputation.
    errors, reports = [], []
    for mode, left, right in modes:
        lhs, first = forward(left)
        rhs, second = forward(right)
        deltas = []
        if mode == "reuse" and len(left) == 21:
            # An unchanged current river is a precondition for reusing
            # the preview's seat predictions, independent of logit drift.
            for path, capture, batch in (
                ("resident", first, left),
                ("reference", second, right),
            ):
                profile = capture.opponents[0][-2]
                wrong = (profile.river_codes != batch[14]).nonzero()
                if len(wrong):
                    idx = tuple(wrong[0].tolist())
                    errors.append(
                        f"WU {path} {len(wrong)} wrong preview river codes. "
                        f"First (lane, seat, face)={idx} "
                        f"preview={profile.river_codes[idx].item()} parent={batch[14][idx].item()}"
                    )
            try:
                torch.testing.assert_close(
                    first.opponents, second.opponents, rtol=1e-5, atol=1e-5
                )
                # The resident bank can have extra zero-padded quotes.
                if not model.public_latent:
                    torch.testing.assert_close(
                        first.visibility[:, : second.visibility.size(1)],
                        second.visibility,
                        rtol=1e-5,
                        atol=1e-5,
                    )
            except AssertionError as exc:
                errors.append(f"WU {mode} predictions {exc}")
        for head, x, y in zip(("actor", "value", "Q"), lhs, rhs, strict=True):
            if x.shape == y.shape:
                diff = torch.where(x == y, 0.0, (x - y).abs())
                deltas.append(f"{head}={diff.max().item():.7g}")
            try:
                torch.testing.assert_close(x, y, rtol=1e-5, atol=1e-5)
            except AssertionError as exc:
                errors.append(f"WU {mode} {head} {exc}")
                if head == "actor" and x.ndim == 2:
                    try:
                        deltas.append(_actor_audit(x, y))
                    except AssertionError as detail:
                        errors.append(str(detail))
        reports.append(f"{mode} " + " ".join(deltas))
    if resident[0].is_cuda:
        risk = (resident[15] - reference[15]).abs().max().item()
        print(
            f"WU CUDA 최대 오차  후속 위험도={risk:.7g}  " + "  ".join(reports),
            flush=True,
        )
    if errors:
        raise AssertionError("\n".join(errors))


def _compare(a, b, where):
    if (a.phase, a.turn, a.result, a.scores(), a.log) != (
        b.phase,
        b.turn,
        b.result,
        b.scores(),
        b.log,
    ):
        raise ValueError(f"{where} settlement, log, turn or score mismatch")
    resident = isinstance(b, wu_table.Lane)
    if a.phase == "play" and (
        a.observation != b.observation or (not resident and a._events != b._events)
    ):
        raise ValueError(f"{where} observation or ordered legal action mismatch")
    if a._state.game.tile_index != b._state.game.tile_index or (
        not resident and a._state.game.events != b._state.game.events
    ):
        raise ValueError(f"{where} wall cursor or queue mismatch")
    for p, q in zip(a.board.players, b.board.players, strict=True):
        if resident:
            for name in (
                "hand",
                "waiting_type",
                *wu_table._FLAGS,
                "pao_who",
                "chis",
                "pons",
                "daiminkans",
                "ankans",
                "chakans",
            ):
                if getattr(p, name) != getattr(q, name):
                    raise ValueError(f"{where} private state mismatch in {name}")
            continue
        for name in (
            "hand",
            "waiting_type",
            "waiting_score",
            "waiting_limit",
            "safe_tile_types",
            "is_first",
            "is_ready_to_reach",
            "is_furiten",
            "is_temp_furiten",
            "is_ippatsu",
            "is_reached",
            "tiles_cannot_be_thrown",
        ):
            if getattr(p, name) != getattr(q, name):
                raise ValueError(f"{where} private state mismatch in {name}")


def fixtures():
    for i in range(6):
        yield call_table(782 + i, 169, i)[0]
    for name in DRILLS:
        yield decision_table(8200, 169, name, 8200)[0]
    for k in (1, 7, 18, 39, 47):
        yield exercise(8600 + k, 169, k)[0]


def response_views():
    """A deterministic small sample with repeated physical meld choices."""
    rng = Random(1972)
    for i in range(2):
        table = Table((), 724 + i, 169, rules="majsoul" if i else "tenhou")
        for _ in range(100):
            if table.phase == "end":
                break
            if table.phase == "round":
                table.deal()
            if table.choices[0].kind == "pass":
                yield table.observation
            table.play(rng.randrange(len(table.choices)))


def paired_turns(device, *, resident=False):
    """Restore the same public position under two different unseen futures."""
    t = Table((), 1222, 169)
    actions = tuple(i for i, c in enumerate(t.choices) if c.kind == "discard")[:2]
    if len(actions) != 2:
        raise ValueError("paired fixture has no two discards")
    root = cf.Root(1222, 0, "discard", actions, t, 1322)
    pool = wu_wall.WallPool()
    original = t._state.game.mahjong_tiles.copy()
    reference, actual = [], []
    with wt_batch.feature_backend(device, check=True):
        if resident:
            source = wu_table.Lane.from_table(t)
            original_pool = wu_wall.WallPool()
            original_pool.reset([source])
            wu_table.Engine([source], original_pool)
            snapshot = source.fork()
        trials = cf._paired([root], 2, pool)
        for j, (wall, seed) in enumerate(trials):
            expected, key = cf.trial_wall(root, j)
            if key != seed or not (wall == expected).all():
                raise ValueError("PRISM trial wall mismatch")
            for action in actions:
                a, b = cf.fork_table(t), cf.fork_table(snapshot if resident else t)
                a._state.game.mahjong_tiles[:] = expected
                b._state.game.mahjong_tiles[:] = wall
                pool.slot[b._state.game] = j
                a.play(action)
                reference.append(a)
                actual.append((b, action))
        if resident:
            wu_table.Engine((b for b, _ in actual), pool)
        wu_turn.play_batch(actual, walls=pool, roots={id(b): 0 for b, _ in actual})
        for i, (a, (b, _)) in enumerate(zip(reference, actual, strict=True)):
            _compare(a, b, f"PRISM fork {i}")
    if resident:
        _compare(t, source, "PRISM source")
    if not (t._state.game.mahjong_tiles == original).all() or t.log:
        raise ValueError("PRISM mutated the root table")


def probe_tables(device, seed):
    """Test a fresh deal and a second step on each resident table before training."""
    with wt_batch.feature_backend(device, check=True):
        ref = [Table((), seed + i, 169) for i in range(8)]
        lanes = [wu_table.Lane(seed + i, 169) for i in range(8)]
        wu_wall.deal(lanes)
        walls = wu_wall.WallPool()
        walls.reset(lanes)
        engine = wu_table.Engine(lanes, walls)
        engine.deal(lanes)
        for n in range(3):
            for a, b in zip(ref, lanes, strict=True):
                _compare(a, b, f"preflight step {n}")
            if n < 2:
                wu_turn.play_batch([(b, 0) for b in lanes], walls=walls)
                for a in ref:
                    a.play(0)


def check_review(t, o, a, proposal, risk, labels):
    """Compare decisions, including seeded tie breaks, without playing a branch."""
    tests = [
        (cf.contrast, (t.observation, o, a)),
        (cf.risk_contrast, (t.observation, o, a, risk)),
        (rare.contrast, (t, o, a)),
        (yaku.route_pairs, (t, o, a, yaku.GOALS)),
    ]
    if t.choices[a].kind == "discard":
        tests.extend(
            [
                (changes.switches, (t.observation, o, a)),
                (changes.break_pair, (t, o, a)),
                (tactics.width_pair, (t, o, a)),
            ]
        )
    for func, args in tests:

        def evaluate(prop, fn=func, params=args):
            val = fn(
                *params, *([Random(97)] if fn == cf.contrast else []), proposal=prop
            )
            return list(val) if fn in (changes.switches, yaku.route_pairs) else val

        expected, actual = evaluate(None), evaluate(proposal)
        if expected != actual:
            raise ValueError(
                f"PRISM {func.__module__}.{func.__name__} {expected} != {actual} for {t.choices[a]}"
            )
    if labels is None:
        return

    def summarize(prop):
        review = DefenseReview(73, 3, risk_errors=True, contrast=True)
        counts = Counter()
        review.observe(t, o, a, (risk, 0, a), {id(o): labels}, counts, proposal=prop)
        row = review.recent[t.turn][-1]
        pairs = [(kind, v[0][1]) for kind, v in review.pools.items() if v]
        return counts, (row.safer, row.push, row.attack) if row else None, pairs

    if summarize(None) != summarize(proposal):
        raise ValueError(f"defense review mismatch for {t.choices[a]}")


def check_joint(model, lanes):
    """Compare mixed live + PRISM calls with the same three separate batches."""
    from experiments import mahjong_wu_joint as joint
    from experiments.mahjong_parallel import policy_forward

    requests, expected = [], []
    for i, group in enumerate((lanes[:2], lanes[2:8], lanes[8:])):

        def encode(merge, group=group):
            dispatch = wu_resident.Dispatch(group)
            dispatch.device_inputs = True
            dispatch.joint = merge
            return wt_batch.encode_batch(
                model, group, tables=group, dispatch=dispatch
            ), dispatch

        obs, _ = encode(False)
        live = i == 0
        expected.append(
            policy_forward(model, obs, "defense")[1]
            if live
            else (model.action_logits(obs),)
        )
        requests.append(
            joint.Request(model, *encode(True), live, "defense" if live else False)
        )
    joint.resolve(requests)
    for request, target in zip(requests, expected, strict=True):
        dispatch = request.dispatch
        if request.live:
            output = dispatch.prepared_forward[1]
            torch.testing.assert_close(output[1], target[1], rtol=1e-5, atol=1e-5)
            torch.testing.assert_close(output[-1], target[-1], rtol=1e-5, atol=1e-5)
            logits = output[0]
        else:
            logits = dispatch.joint_logits
        _actor_audit(logits, target[0])


@torch.inference_mode()
def run(device, seed, tables, steps, compare_reviews=False):
    start = time.monotonic()

    def progress(stage):
        print(f"[WU 호환성 +{time.monotonic() - start:.0f}s] {stage}", flush=True)
        # Native driver calls can hold the GIL, blocking Python heartbeats.
        if __name__ == "__main__":
            faulthandler.dump_traceback_later(90)

    progress(f"{device} 장치 확인  PID {os.getpid()}")
    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable. GPU compatibility has NOT been tested.")
    torch.manual_seed(seed)
    torch.set_num_threads(1)
    progress("WU 모델 생성")
    model = model_for(SimpleNamespace(experiment="WU", checkpoint=None))
    progress(f"모델을 {device}에 배치")
    model = model.to(device)
    print(
        f"WU {torch.cuda.get_device_name() if device == 'cuda' else 'CPU'}  seed {seed}, {tables} tables × {steps} turns",
        flush=True,
    )
    rng = Random(seed)
    counts = Counter()

    # Separate streams from the games. Match identity survives changes in
    # batch width, seat and which bank contains the pre-action state.
    selectors, reference_selectors = {}, {}
    active_pool = reservoir = archive = None

    def check_front(lanes, expected, labels):
        # Exercise the actual fixed-capacity CUDA path as well as the
        # exact-sized reference, including sparse scores and private targets.
        pool = lanes[0].pool
        if not wu_front.enabled(pool) and device == "cuda":
            return
        slots = torch.tensor([t.slot for t in lanes], device=device)
        walls = torch.tensor(
            [pool.walls.slot[t._state.game] for t in lanes], device=device
        )
        # Model two retired lanes. Their table rows must never be projected.
        groups = torch.zeros(len(lanes) + 2, device=device, dtype=torch.long)
        groups[-2:] = 1
        plan = wu_jobs.Scheduled(
            pool,
            torch.cat((slots, slots.new_zeros(2))),
            torch.cat((walls, walls.new_zeros(2))),
            groups,
            1,
            None,
        )
        plan.enqueue([0], len(lanes) + 2, labels=True, utilities=[model.rank_utility])
        plan.receive(plan.attach(groups[:0]).cpu())
        targets = wu_resident.Targets()
        dispatch = wu_resident.Dispatch(lanes, targets)
        dispatch.device_inputs = True
        dispatch.front = plan.fronts.pop(0, None)
        dispatch.routes, dispatch.planned = plan.take(
            0, torch.arange(len(lanes), device=device)
        )
        with wt_batch.feature_backend(device, check=False):
            wt_batch.prefetch_inputs(model, dispatch)
            encoded = wt_batch.encode_batch(
                model, lanes, tables=lanes, targets=targets, dispatch=dispatch
            )
            got = model._inputs(encoded)
        for i, (x, y) in enumerate(zip(got, expected, strict=True)):
            # The GPU reserves the maximum number of price rows over legal
            # continuations. Excess rows must be entirely zero after selection.
            if i in (7, 20) and x.size(1) > y.size(1):
                tail = x[:, y.size(1) :]
                torch.testing.assert_close(tail, torch.zeros_like(tail))
                x = x[:, : y.size(1)]
            torch.testing.assert_close(
                x,
                y,
                rtol=0,
                atol=1e-6 if i == 15 else 0,
                msg=lambda m, i=i: f"resident WU input {i} {m}",
            )
        truth = torch.as_tensor(labels.read()).clone()
        mask = expected[2][:, :, 0].cpu() == 0
        truth[:, 820:].view(len(lanes), 53, 2)[:, : mask.size(1)].masked_fill_(
            mask[..., None], -1
        )
        torch.testing.assert_close(
            torch.as_tensor(targets.read()), truth, rtol=0, atol=0
        )
        _compare_front_outputs(model, got, expected)
        counts["checked_device_inputs"] += len(lanes)
        if device == "cuda":
            counts["checked_fixed_inputs"] += len(lanes)

    def inputs(views, lanes=None):
        # check=True compares each encoded field, including the greedy follow-up
        # discards. Compare the assembled inputs and all three heads as well.
        with wt_batch.feature_backend(device, check=True):
            targets = wu_resident.Targets(check=True) if lanes else None
            nonlocal active_pool, reservoir, archive, selectors, reference_selectors
            dispatch = None
            if lanes:
                if lanes[0].pool is not active_pool:
                    active_pool = lanes[0].pool
                    index = {(seed + i, None): t for i, t in enumerate(lanes)}
                    selectors = {k: cf.Selector(k, 2, prism=True) for k, _ in index}
                    reference_selectors = {
                        k: cf.Selector(k, 2, prism=True) for k, _ in index
                    }
                    reservoir = wu_resident.Reservoir(
                        active_pool, index, selectors, risk=True
                    )
                    archive = wu_review.Snapshots(active_pool, len(lanes))
                dispatch = wu_resident.Dispatch(
                    lanes, targets, prism=True, defer=True, reservoir=reservoir
                )
            encoded = wt_batch.encode_batch(
                model, views, tables=lanes, targets=targets, dispatch=dispatch
            )
            actual = model._inputs(encoded)
            if lanes:
                check_front(lanes, actual, targets)
                samples = infer(
                    model,
                    encoded,
                    [_COMPAT_U] * len(lanes),
                    "defense",
                    dispatch=dispatch,
                )
                reports = dispatch.finish(samples)
                saved = archive.capture(lanes, dispatch.specs)
                if device == "cuda" and dispatch.sidecar is None:
                    raise ValueError("missing private PRISM transfer")

                def receive():
                    if dispatch.sidecar:
                        dispatch.review = dispatch.sidecar.receive()

                with wu_review.Reviews(True) as worker:
                    worker.submit(receive)
                for j, (t, o, (action, logp, _, forecast)) in enumerate(
                    zip(lanes, encoded, samples, strict=True)
                ):
                    labels = None
                    if t.choices[0].kind == "discard" and len(t.choices) > 1:
                        labels = targets.discard(j, t)
                    targets.opened(j, t, o)
                    risk = forecast[1][0]
                    proposal = dispatch.review[j, :32] if len(t.choices) <= 28 else None
                    if proposal is not None:
                        check_review(t, o, action, proposal, risk, labels)
                    before = t.for_review(saved[j])
                    if device == "cuda":
                        torch.testing.assert_close(
                            saved[j].read(), active_pool.states[t.slot], rtol=0, atol=0
                        )
                    elif not (saved[j].read() == active_pool.states[t.slot]).all():
                        raise ValueError("PRISM fork differs from pre-action bank")
                    if len(t.choices) > 1:
                        k = seed + t.slot // 2
                        ref, actual_selector = reference_selectors[k], selectors[k]
                        ref.observe(
                            before, o, action, logp, risk=risk, proposal=proposal
                        )
                        actual_selector.apply_pick(
                            before, o, action, dispatch.review[j, 32:]
                        )

                        def signature(obj):
                            return [
                                (r.obs_id, r.kind, r.actions, r.nonce)
                                for r in ([row for _, row in obj.saved] + obj.finals)
                            ]

                        if signature(ref) != signature(actual_selector):
                            raise ValueError(f"PRISM reservoir mismatch in lane {k}")
                        counts["checked_reservoir"] += 1
                    if reports[id(t)][38] != t._row[38] + 1:
                        raise ValueError(f"sampled transition in lane {j}")
                    counts["checked_reviews"] += 1
                if device == "cuda" and dispatch.report is None:
                    raise ValueError("sampled action did not reach the device table")
        with wt_batch.feature_backend(None):
            reference = model._inputs(views, fused_upload=False)
        if len(actual) != 21 or len(reference) != len(actual):
            raise ValueError("unexpected WU input layout")
        for x, y in zip(actual, reference, strict=True):
            torch.testing.assert_close(x, y, rtol=0, atol=0)
        left = model(tuple(actual), action_values=True)
        right = model(tuple(reference), action_values=True)
        for x, y in zip(left, right, strict=True):
            if x.isnan().any():
                raise ValueError("NaN in WU outputs")
            torch.testing.assert_close(x, y, rtol=1e-5, atol=1e-6)
        counts["checked_inputs"] += len(views)

    walls = wu_wall.WallPool()

    def advance(pairs, actions, stage):
        with wt_batch.feature_backend(device, check=True):
            wu_turn.play_batch(
                [(b, i) for (_, b), i in zip(pairs, actions, strict=True)], walls=walls
            )
        for lane, ((a, b), i) in enumerate(zip(pairs, actions, strict=True)):
            counts[a.choices[i].kind] += 1
            a.play(i)
            _compare(a, b, f"{stage} lane={lane} action={i}")

    def report(name):
        if "컴파일" in name or name.startswith(("CUDA 피처", "CUDA 모듈")):
            progress(name)

    with latency.collect() as timer, wt_kernels.trace(report):
        timer.start("compat")
        progress("커널 준비 및 PRISM 패산·분기 대조")
        paired_turns(device, resident=True)
        progress("특수 행동과 후속 타패 대조")
        pairs = [(a, wu_table.Lane.from_table(a)) for a in fixtures()]
        walls.reset([b for _, b in pairs], device)
        wu_table.Engine((b for _, b in pairs), walls)
        inputs([b.observation for _, b in pairs], [b for _, b in pairs])
        if os.environ.get("WU_JOINT_INFERENCE", "1") != "0":
            progress("본 추론과 후속 타패 동시 처리 대조")
            with wt_batch.feature_backend(device, check=False):
                check_joint(model, [b for _, b in pairs])
            counts["checked_joint_inputs"] += len(pairs)
        progress("실제 대국의 패스·중복 부로와 선택한 후속 타패 대조")
        inputs(list(response_views()))
        if not timer.native["replies"]:
            raise RuntimeError("no native response input was exercised")
        advance(
            pairs,
            [
                next(
                    (
                        i
                        for i, c in enumerate(a.choices)
                        if c.kind
                        in (
                            "riichi",
                            "ron",
                            "tsumo",
                            "chi",
                            "pon",
                            "ankan",
                            "chakan",
                            "daiminkan",
                            "yao9",
                        )
                    ),
                    0,
                )
                for a, _ in pairs
            ],
            "drill",
        )

        def games():
            return [
                Table(
                    (),
                    seed + i,
                    169,
                    rules="majsoul" if i % 2 else "tenhou",
                )
                for i in range(tables)
            ]

        pairs = [
            (a, wu_table.Lane(seed + i, 169, rules=a.board.rules.name))
            for i, a in enumerate(games())
        ]
        for step in range(steps):
            pairs = [(a, b) for a, b in pairs if a.phase != "end"]
            if not pairs:
                break
            starts = [(a, b) for a, b in pairs if step == 0 or a.phase == "round"]
            if starts:
                with wt_batch.feature_backend(device, check=True):
                    wu_wall.deal([b for _, b in starts])
                    if step:
                        walls.refresh([b for _, b in starts])
                    else:
                        walls.reset([b for _, b in starts])
                        engine = wu_table.Engine((b for _, b in starts), walls)
                    engine.deal([b for _, b in starts])
                    # Include a protected tail and a seed larger than uint32.
                    wu_wall.pairs(
                        [
                            (g.mahjong_tiles, g.tile_index, 130, (1 << 48) + i)
                            for i, (_, b) in enumerate(starts)
                            for g in [b._state.game]
                        ]
                    )
                for a, b in starts:
                    if step:
                        a.deal()
                    _compare(a, b, f"deal {step}")
            if step in (0, steps // 2, steps - 1):
                inputs([b.observation for _, b in pairs], [b for _, b in pairs])
            actions = [
                next(
                    (
                        i
                        for i, c in enumerate(a.choices)
                        if c.kind
                        in ("ron", "tsumo", "riichi", "daiminkan", "ankan", "chakan")
                    ),
                    rng.randrange(len(a.choices)),
                )
                for a, _ in pairs
            ]
            advance(pairs, actions, step)
            if step % 32 == 0 or step + 1 == steps:
                progress(f"대국 전이 {step + 1}/{steps}")
        if timer.native["resident_retry"]:
            raise RuntimeError("incomplete resident inputs")
        if device == "cuda":
            torch.cuda.synchronize()
            if not timer.native["direct"]:
                raise RuntimeError("no direct GPU input was exercised")
        if (
            not timer.native["turns"]
            or not timer.native["melds"]
            or not timer.native["table_steps"]
        ):
            raise RuntimeError("missing native turn coverage")
        summary = {
            "result": "PASS",
            "device": device,
            "actions": dict(counts),
            "native": dict(timer.native),
            "training": False,
        }

    if compare_reviews:
        summary["modes"] = compare_selection(model, device, seed, tables)
    return summary


def _signature(paths, labels):
    # IDs change between runs. Recover the path order and include branch
    # wall seeds and trial returns as well as per-seat training targets.
    result = {}
    estimates = []
    positions = {}
    for i, path in enumerate(paths):
        result["path", i] = repr((len(path.steps), path.bootstrap))
        for j, step in enumerate(path.steps):
            positions[id(step.obs)] = (i, j)
            result["step", i, j] = repr((step.action, step.reward))
            estimates.append((step.log_prob, step.value))
    for key, value in labels.items():
        tag, oid = key if isinstance(key, tuple) else ("discard", key)
        if hasattr(value, "tobytes"):
            data = repr(
                (
                    value.dtype.str,
                    value.shape,
                    hashlib.sha256(value.tobytes()).hexdigest(),
                )
            )
        else:
            data = repr(value)
            if len(data) > 512:
                data = (
                    data[:240]
                    + "... sha256="
                    + hashlib.sha256(data.encode()).hexdigest()
                )
        result[tag, *positions[oid]] = data
    return result, torch.tensor(estimates, dtype=torch.float64, device="cpu").reshape(
        -1, 2
    )


def _compare_signature(baseline, current, name):
    expected, old = baseline
    actual, new = current
    if expected == actual:
        # Compare all discrete gameplay, rewards, targets, paired walls and
        # trial returns exactly. Report neural roundoff separately so that
        # even a one-ULP difference can be localized with strict mode.
        tol = 0.0 if os.environ.get("WU_STRICT_FLOATS") == "1" else 1e-6
        torch.testing.assert_close(
            new,
            old,
            atol=tol,
            rtol=tol,
            msg=lambda m: f"PRISM {name} (log_prob, value) mismatch {m}",
        )
        delta = (new - old).abs()
        lp, v = delta.amax(0).tolist() if len(delta) else (0.0, 0.0)
        return {
            "log_prob_max_abs": lp,
            "value_max_abs": v,
            "changed_floats": int((delta != 0).sum()),
        }
    missing = "<missing>"
    changed = [k for k, v in expected.items() if actual.get(k) != v]
    changed.extend(k for k in actual if k not in expected)
    counts = Counter(k[0] for k in changed)
    key = changed[0]
    raise ValueError(
        f"PRISM {name} mismatch {dict(counts)}. First (field, path, step) {key!r} "
        f"expected {expected.get(key, missing)} got {actual.get(key, missing)}"
    )


def compare_selection(model, device, seed, tables, *, branches_only=False):
    """Compare both selectors and trial scheduling with one frozen policy."""
    from experiments import mahjong_grp, mahjong_ppo

    rows = {}
    expected = None
    modes = (
        ("serial", False, False),
        ("worker", True, False),
        ("native_worker", True, True),
        ("interleaved", True, True),
    )
    for name, background, native in modes[2:] if branches_only else modes:
        print(f"PRISM {name}  일반 {tables}반장과 분기 평가 중", flush=True)
        labels = {}
        if device == "cuda":
            torch.cuda.synchronize()
        started = time.perf_counter()
        # The interleaved collector uses two half-width waves. Compare
        # scheduling at the same inference width, including the 2-table run.
        width = min(1024, max(8, tables * 4))
        if branches_only and name == "native_worker":
            width = width // 2
        with wt_batch.feature_backend(device), latency.collect() as timer:
            paths, stats = mahjong_ppo.play(
                model,
                range(seed, seed + tables),
                game_type=169,
                branches_per_match=2,
                grp_branches=True,
                grp_checkpoint=mahjong_grp.PROGRESS,
                rank_only=True,
                round_rewards=True,
                prism_selection=True,
                paired_walls=True,
                risk_branches=True,
                defense_prism=True,
                tactics_prism=True,
                rare_prism=True,
                review_contrasts=True,
                yaku_focus={"honitsu": "weak"},
                compact=True,
                supervision=labels,
                timer=timer,
                async_review=background,
                native_prism=native,
                # Serial Python has no device-only prediction reservoir.
                # Compare its historical families separately from native scheduling.
                prediction_prism=branches_only,
                guard_prism=branches_only,
                prism_pipeline=name == "interleaved",
                prism_batch=width,
            )
        if device == "cuda":
            torch.cuda.synchronize()
        total = time.perf_counter() - started
        signature = _signature(paths, labels)
        if expected is None:
            expected = signature
            differences = {}
        else:
            differences = _compare_signature(expected, signature, name)
        phase = timer.completed["normal"]
        counters = phase["native"]
        if native and not counters.get("reservoir_rows"):
            raise ValueError("PRISM reservoir not exercised")
        if (
            native
            and os.getenv("WU_SPECIAL_PRISM", "1") != "0"
            and counters.get("special_matches") != tables
        ):
            raise ValueError("PRISM special branch finalization not exercised")
        elapsed = phase["seconds"]
        rows[name] = {
            **differences,
            "special_rows": counters.get("special_rows", 0),
            "special_matches": counters.get("special_matches", 0),
            "collection_seconds": round(total, 3),
            "branch_steps": stats.get("branch_steps", 0),
            "branch_steps_during_play": stats.get("prism_live_steps", 0),
            **{
                k: sum(p["native"].get(k, 0) for p in timer.completed.values())
                for k in (
                    "joint_preview_saved",
                    "joint_main_saved",
                    "joint_live_prism_rows",
                )
            },
            "steps": stats["env_steps"],
            "normal_steps_s": round(phase["steps"] / elapsed, 2),
            "normal_seconds": round(elapsed, 3),
            "p95_ms": round(phase["p95_ms"], 2),
            "wait_percent": round(counters.get("async_wait_ns", 0) * 1e-7 / elapsed, 3),
            "selector_cpu_ms": round(counters.get("selector_cpu_ns", 0) * 1e-6, 3),
            "special_cpu_ms": round(counters.get("special_cpu_ns", 0) * 1e-6, 3),
            "finalize_cpu_ms": round(counters.get("finalize_cpu_ns", 0) * 1e-6, 3),
            "branch_pairs": stats.get("branch_pairs", 0),
            "branch_rollouts": stats.get("branch_rollouts", 0),
            "branch_extra_actions": stats.get("branch_extra_actions", 0),
            "branch_wide_roots": stats.get("branch_wide_roots", 0),
            "prism_seconds": round(
                timer.completed.get("prism", {}).get("seconds", 0), 3
            ),
            "labels": len(labels),
        }
        print(name, json.dumps(rows[name]), flush=True)
        del paths, labels
    return rows


class _TraceLearner(torch.nn.Module):
    """Isolate deferred CUDA failures inside each DataParallel worker thread."""

    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, inputs, **kwargs):
        from torch.utils._python_dispatch import TorchDispatchMode
        from torch.utils._pytree import tree_leaves

        device = inputs[0].device

        class Trace(TorchDispatchMode):
            def __torch_dispatch__(self, func, types, args=(), kwargs=None):
                try:
                    out = func(*args, **(kwargs or {}))
                    if device.type == "cuda":
                        torch.cuda.current_stream(device).synchronize()
                    return out
                except RuntimeError:
                    tensors = [
                        f"{tuple(t.shape)} {t.dtype} stride={t.stride()} offset16={t.data_ptr() % 16}"
                        for t in tree_leaves((args, kwargs))
                        if isinstance(t, torch.Tensor)
                    ]
                    print(f"WU FAIL {device} {func} {tensors[:8]}", flush=True)
                    raise

        if device.type == "cuda":
            torch.cuda.current_stream(device).synchronize()
        with Trace():
            return self.model(inputs, **kwargs)


@torch.no_grad()
def _check_learner_inputs(forward, inputs, expected, ids):
    """Check the exact IPC inputs before launching either replica path."""
    from vlm_rl.envs.mahjong.wu_minibatch import LocalInputs

    local = isinstance(inputs, LocalInputs)
    chunks = inputs if local else (inputs,)
    reference = tuple(field.index_select(0, ids) for field in expected)
    for j, (parts, ref) in enumerate(
        zip(zip(*chunks, strict=True), reference, strict=True)
    ):
        for part in parts:
            if part.numel() and (not part.is_contiguous() or part.data_ptr() % 16):
                raise AssertionError(
                    f"WU input {j} on {part.device} not dense and aligned"
                )
        actual = torch.cat([x.to(ref.device) for x in parts]) if local else parts[0]
        torch.testing.assert_close(
            actual, ref, rtol=0, atol=0, msg=lambda m, j=j: f"WU learner field {j} {m}"
        )

    def run(name, batch):
        print(f"WU {name} 순전파  {len(ids)}행", flush=True)
        try:
            result = forward(batch, action_values=True)
        finally:
            if hasattr(forward, "realigned"):
                print(f"WU GPU별 가중치·버퍼 재정렬 {forward.realigned}", flush=True)
        if ids.is_cuda:
            for i in getattr(forward, "device_ids", (ids.device,)):
                torch.cuda.synchronize(i)
        return result

    actual = run("GPU별 입력" if local else "묶음 입력", inputs)
    ref = run("기준 입력", reference)
    for head, x, y in zip(("actor", "value", "Q"), actual, ref, strict=True):
        torch.testing.assert_close(
            x,
            y,
            rtol=1e-5,
            atol=1e-5,
            msg=lambda m, head=head: f"WU learner {head} {m}",
        )


@torch.no_grad()
def check_replicas(device, seed, workers, *, trace=False):
    """Replay a small WU bank on each device without waiting for a match."""
    from vlm_rl.envs.mahjong import wu_rollout
    from vlm_rl.envs.mahjong.wu_minibatch import DeviceBatches, LocalParallel

    if workers < 1 or (device == "cuda" and workers > torch.cuda.device_count()):
        raise ValueError("requested devices unavailable")
    torch.manual_seed(seed)
    torch.set_num_threads(1)
    policy = model_for(SimpleNamespace(experiment="WU", checkpoint=None))
    # Prepare real observations once on the scalar path. No rollout worker
    # or custom CUDA kernel is involved in the isolated learner test.
    hands = [Table((), seed + i, 169).observation for i in range(4)]
    batches = []
    with wt_batch.feature_backend(None):
        for views in (hands[:1], hands, [t.observation for t in fixtures()]):
            rows = wt_batch.encode_batch(policy, views)
            batches.append((rows, tuple(policy._inputs(rows, fused_upload=False))))
    policy.to(device)
    if trace:
        policy = _TraceLearner(policy)
    forward = (
        LocalParallel(policy, device_ids=list(range(workers)))
        if device == "cuda" and workers > 1
        else policy
    )
    total = local = 0
    for rows, tensors in batches:
        steps = []
        for i in range(workers):
            target = (
                torch.device("cuda", i) if device == "cuda" else torch.device("cpu")
            )
            capture = wu_rollout.Capture(check=True)
            capture.append(
                rows, tuple(x.to(target) for x in tensors), list(range(len(rows)))
            )
            path = SimpleNamespace(steps=[SimpleNamespace(obs=o) for o in rows])
            bank = capture.finish([path])
            steps.extend(
                SimpleNamespace(obs=wu_rollout.Row(bank, j)) for j in range(len(rows))
            )
        plan = DeviceBatches(steps, device, labels=False, forward=forward)
        expected = tuple(torch.cat([x] * workers).to(device) for x in tensors)
        for ids, _, _, _, inputs, _ in plan.epoch(len(steps), 0):
            _check_learner_inputs(forward, inputs, expected, ids)
        total += len(steps)
        local += plan.local_rows
    return {
        "result": "PASS",
        "device": device,
        "workers": workers,
        "training": False,
        "rows": total,
        "local_forward_rows": local,
    }


def _probe_ddp_update(runtime, probe, rows, args, cfg, workers):
    from experiments import mahjong_ppo as ppo

    return ppo.minibatch_update(
        probe,
        torch.optim.Adam(probe.parameters(), lr=0.0),
        rows,
        1,
        512 * workers,
        args.gae_lambda,
        supervision={},
        aux_weight=args.opponent_aux,
        call_weight=args.call_aux,
        q_weight=args.q_weight,
        microbatch=128 * workers,
        # DeviceBatches gets the learner device IDs from LocalParallel.
        # DDP itself runs the probe weights on each rank, never the wrapper.
        forward=runtime.forward,
        ddp_config=cfg,
    )


def check_pipeline(device, seed, workers):
    """Audit real collection. WU_DDP additionally checks a disposable zero-LR learner."""
    from pathlib import Path
    from tempfile import TemporaryDirectory
    from unittest.mock import patch

    from experiments import mahjong_fleet as fleet
    from experiments import mahjong_grp
    from experiments import mahjong_ppo as ppo
    from experiments import mahjong_recipe as recipe
    from experiments.mahjong_mixed import policy_from_config
    from vlm_rl.envs.mahjong import wu_rollout

    if workers < 1 or (device == "cuda" and workers > torch.cuda.device_count()):
        raise ValueError("requested devices unavailable")
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    cmd = recipe.command(
        "public_players_forecast_critic",
        "train",
        experiment="WU",
        device=device,
        workers=1,
        batch_features=device,
    )
    args = ppo.parse_args(
        cmd[4:] + ["--wu-tables", str(workers * 256), "--aux-replay", "0"]
    )[1]
    cfg = ppo.training_config(args)
    policy = policy_from_config(cfg).to(device).eval()
    settings = {"WU_CHECK_LINKS": "1", "WU_GPU_ROLLOUT": "1", "WU_PREFETCH": "1"}
    if device == "cpu" and os.getenv("WU_DDP") == "1":
        # Gloo needs the same resident minibatch path used by CUDA DDP.
        settings["WU_DEVICE_MINIBATCH"] = "1"
    with (
        TemporaryDirectory(prefix="wu-check-") as folder,
        patch.dict("os.environ", settings),
    ):
        opts = SimpleNamespace(
            device=device,
            workers=workers,
            shards=workers,
            learner_gpus=workers,
            out=Path(folder),
            lease=120,
            timeout=1200,
            until=None,
            check_features=False,
            wu_tables=workers * 256,
        )
        with fleet.local_workers(opts) as poll:
            runtime = fleet.Runtime(opts, poll)
            runtime.configure(policy, cfg, 1)
            if not runtime.device_rows:
                raise RuntimeError("device transport unavailable, check peer access")
            print(
                f"WU {device} × {workers}  일반 대국 라벨 대조 및 수집 입력 전송",
                flush=True,
            )
            params = {
                "game_type": 169,
                "round_rewards": True,
                "compact": True,
                "grp_checkpoint": mahjong_grp.PROGRESS,
                "rank_only": True,
                "record_grp": True,
                "async_review": True,
            }
            rows, stats = runtime.collect(
                policy,
                range(seed, seed + workers),
                supervision={},
                rival=None,
                start="normal",
                **params,
            )
            from vlm_rl.envs.mahjong.wu_minibatch import DeviceBatches

            sample = [p.steps[0] for p in rows if p.steps]
            groups = [step.obs for step in sample]
            truth = wu_rollout.targets(groups, device) if groups else None
            if truth is None:
                raise ValueError("missing natural labels")
            device_batches = DeviceBatches(
                sample, device, labels=True, forward=runtime.forward
            )
            expected = policy._inputs(groups)
            seen = []
            for ids, _, _, _, inputs, labels in device_batches.epoch(len(sample), 0):
                seen.append(ids)
                _check_learner_inputs(runtime.forward or policy, inputs, expected, ids)
                torch.testing.assert_close(
                    labels, truth.index_select(0, ids), rtol=0, atol=0
                )
            torch.testing.assert_close(
                torch.cat(seen).sort().values, torch.arange(len(sample), device=device)
            )

            def verify_payments(paths):
                steps = [s for p in paths for s in p.steps]
                decisions = wu_rollout.decisions(steps, device)
                if decisions is None:
                    raise ValueError("missing WU device decisions")
                torch.testing.assert_close(
                    decisions,
                    decisions.new_tensor(
                        [(s.action, s.log_prob, s.value) for s in steps]
                    ),
                    atol=1e-6,
                    rtol=0,
                )
                actual = wu_rollout.payments(steps, device)
                if actual is None:
                    raise ValueError("missing WU device payments")
                torch.testing.assert_close(
                    actual,
                    actual.new_tensor([s.reward for s in steps]),
                    rtol=0,
                    atol=1e-7,
                )
                return len(steps)

            paid = verify_payments(rows)
            history = wu_rollout.placement_rows(rows, device)
            if history is None:
                raise ValueError("missing natural GRP examples")
            for x, y in zip(
                mahjong_grp.device_examples(history),
                mahjong_grp.examples(stats["grp"]),
                strict=True,
            ):
                torch.testing.assert_close(x.cpu(), y)

            drills = list(range(seed + 1000, seed + 1000 + workers))
            options = dict(
                params,
                start="yao9_drill",
                single_round=True,
                focus_only=True,
                shuffle_opening=True,
                suit_swap=True,
                drill_block=drills[0],
                call_offset=None,
                coverage=None,
                contexts=None,
            )
            runtime.queue_practice((drills, options, False))
            with torch.no_grad():
                print("WU 연습 준비 중 학습기 순전파", flush=True)
                logits, values = (runtime.forward or policy)(policy._inputs(groups))[:2]
                if (
                    not torch.isfinite(values).all()
                    or not torch.isfinite(logits).any(-1).all()
                ):
                    raise ValueError("invalid learner minibatch")
            practice, second = runtime.collect(
                policy, drills, supervision={}, rival=None, **options
            )
            if second.get("prefetch_hits") != workers or any(
                s.obs.bank.truth is not None for p in practice for s in p.steps
            ):
                raise ValueError("prefetch missed or practice targets leaked")
            if device == "cuda" and second.get("prefetch_gpu_tables") != workers:
                raise ValueError("GPU opening prefetch missed")
            for block in (stats, second):
                if len(block["workers_timing"]) != workers or any(
                    w["live_ticks"] < 1 for w in block["workers_timing"]
                ):
                    raise ValueError("incomplete WU worker timings")
            # The natural game intentionally uses the scalar label audit.
            # The practice game must exercise the production device path.
            joins = Counter()
            for phases_by_worker in second["collector_latency"]:
                joins.update(phases_by_worker["practice"]["native"])
            if (
                device == "cuda"
                and os.getenv("WU_DEVICE_INPUTS", "1") != "0"
                and os.getenv("WU_DEVICE_JOBS", "1") != "0"
            ):
                if (
                    not joins["device_inputs"]
                    or joins["archive_bytes"]
                    or joins["layout_handle_download"]
                ):
                    raise ValueError("WU training inputs fell back to the host archive")
                if (
                    joins["fixed_inputs"]
                    and not joins["capacity_reissues"]
                    and (
                        joins["input_shape_bytes"] or not joins["scheduled_input_rows"]
                    )
                ):
                    raise ValueError("WU input sizes were not included in the schedule")
            phases = [p["normal"] for p in stats["collector_latency"]]
            native = Counter()
            gaps = Counter()
            for phase in phases:
                native.update(phase["native"])
                gaps.update(
                    {k: v for k, v in phase["towers"].items() if k.startswith("gap_")}
                )
            if (
                device == "cuda"
                and os.getenv("WU_DEVICE_JOBS", "1") != "0"
                and os.getenv("WU_LAYOUT_AHEAD", "1") != "0"
            ):
                if (
                    native["layout_size_download"]
                    or native["scheduled_layouts"] != native["planned_lanes"]
                ):
                    raise RuntimeError("unexpected size readback in the WU schedule")
                if (
                    os.getenv("WU_NEXT_INPUTS", "1") != "0"
                    and os.getenv("WU_PIPELINE", "1") != "0"
                ) and (not native["ahead_inputs"] or not native["auto_deals"]):
                    raise RuntimeError(
                        "the WU input or redeal pipeline was not exercised"
                    )
                if (
                    native["ahead_inputs"]
                    and os.getenv("WU_FIXED_INPUTS", "1") != "0"
                    and not native["fixed_inputs"]
                ):
                    raise RuntimeError("the fixed WU projection was not exercised")
            ddp_rows = []
            if os.getenv("WU_DDP") == "1" and workers > 1:
                # Exercise the actual transfer, optimizer and rank rendezvous on
                # fresh IPC banks. No experiment weights or generation are written.
                print(
                    "WU DDP 장치별 수집 입력과 역전파 검사 (임시 모델, LR 0)",
                    flush=True,
                )
                probe = policy_from_config(cfg).to(device).eval()
                probe.load_state_dict(policy.state_dict())
                result = _probe_ddp_update(runtime, probe, rows, args, cfg, workers)
                ddp_rows = result["ppo_timing"]["rank_rows"]
                if sum(ddp_rows) != sum(len(p.steps) for p in rows):
                    raise RuntimeError("missing WU DDP decisions")
                for old, after in zip(
                    policy.parameters(), probe.parameters(), strict=True
                ):
                    torch.testing.assert_close(old, after, rtol=0, atol=0)
            return {
                "result": "PASS",
                "device": device,
                "ddp_probe_rows": ddp_rows,
                "device_practice_rows": joins["device_inputs"],
                "practice_ahead_forward_rows": joins["ahead_forward_rows"],
                "practice_preview_rows": joins["preview_rows"],
                "practice_archive_bytes": joins["archive_bytes"],
                "practice_extra_shape_bytes": joins["input_shape_bytes"],
                "minibatch_rows": len(sample),
                "local_forward_rows": device_batches.local_rows,
                "ahead_price_views": native["ahead_price_views"],
                "fixed_inputs": native["fixed_inputs"],
                "capacity_reissues": native["capacity_reissues"],
                "auto_deals": native["auto_deals"],
                "scheduled_layouts": native["scheduled_layouts"],
                "layout_size_download": native["layout_size_download"],
                "ahead_inputs": native["ahead_inputs"],
                "linked_previews": native["linked_previews"],
                "stream_gaps_ms": {k: round(v * 1000, 3) for k, v in gaps.items()},
                "workers": workers,
                "prefetch_max_seconds": second["prefetch_max_seconds"],
                "prefetch_late_max_seconds": second["prefetch_late_max_seconds"],
                "training": False,
                "labels": stats["device_rows"],
                "payments": paid + verify_payments(practice),
                "grp_boards": len(history),
                "mib": stats["device_mib"],
                "prefetched": second["prefetch_hits"],
                "prefetch_gpu_tables": second.get("prefetch_gpu_tables", 0),
                "prefetch_gpu_copy_ms": second.get("prefetch_gpu_copy_ms"),
                "prefetch_gpu_wait_ms": second.get("prefetch_gpu_wait_ms"),
            }


@torch.no_grad()
def check_rollin(device, seed, tables):
    """Replay every retained decision through the actor, without training."""
    from experiments.mahjong_wu_review import prism_metrics
    from experiments.mahjong_wu_speed import example
    from vlm_rl.envs.mahjong.wu_minibatch import DeviceBatches

    if tables < 1:
        raise ValueError("at least one match is required")
    print(f"WU VRPO {device} 일반 {tables}반장 및 PRISM 롤인 대조", flush=True)
    stats = {}
    from experiments import mahjong_wu_graph, mahjong_wu_profile

    with latency.collect() as timer:
        model, _, paths, bank, labels = example(
            seed,
            tables,
            "vrpo",
            device=device,
            rollin=True,
            stats_out=stats,
            timer=timer,
            # Exercise arrivals and retirements even with just two matches.
            prism_batch=32 if mahjong_wu_graph.enabled("JOIN_PRISM") else 1024,
        )
    acceleration = mahjong_wu_profile.acceleration(timer.completed.values())
    if mahjong_wu_graph.enabled("JOIN_PRISM"):
        if not acceleration.get("prism_joined_ticks"):
            raise RuntimeError(
                "no joined PRISM ticks in --rollin. Check WU_ROLLING_PREVIEW and WU_DEVICE_RNG"
            )
        if acceleration.get("prism_device_steps") != stats["branch_steps"]:
            raise RuntimeError("lost PRISM steps in joined schedule")
        print(mahjong_wu_profile.acceleration_text(acceleration), flush=True)
    extra = bank.rollin
    if extra is None or len(extra.rows) != stats["prism_rollin_rows"]:
        raise RuntimeError("no usable roll-ins or row count mismatch")
    for tensor in (bank.data, bank.frozen, extra.data, extra.frozen):
        if tensor.device.type != device:
            raise RuntimeError("rollout left the requested device")
    if len(extra.schema) != 21 or len(bank.schema) != 22:
        raise RuntimeError("unexpected actor or oracle inputs")
    batches = DeviceBatches([], torch.device(device), labels=False, banks=[extra])
    actions, old, delta = extra.frozen.unbind(1)
    if not torch.isfinite(extra.frozen).all():
        raise RuntimeError("nonfinite PRISM data")
    seen = torch.zeros_like(actions, dtype=torch.int32)
    errors = []
    for ids, _, _, _, inputs, _ in batches.epoch(128, 64):
        logits = model(inputs, actor_only=True)[0]
        logp = (
            logits.float()
            .log_softmax(-1)
            .gather(1, actions[ids, None].long())
            .flatten()
        )
        expected = old.index_select(0, ids)
        torch.testing.assert_close(logp, expected, atol=5e-5, rtol=1e-5)
        errors.append((logp - expected).abs().max())
        seen.index_add_(0, ids, torch.ones_like(ids, dtype=seen.dtype))
    torch.testing.assert_close(seen, torch.ones_like(seen))
    stats.update(
        ppo_steps=sum(len(s.steps) for s in paths),
        ppo_prism_pairs=sum("branch" in x for x in labels.values()),
        rollin_nonzero_rows=int(delta.count_nonzero()),
    )
    return {
        "result": "PASS",
        "device": device,
        "training": False,
        "max_logp_error": float(torch.stack(errors).max()),
        "collection": acceleration,
        "prism": prism_metrics([stats]),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--seed", type=int, default=1222)
    parser.add_argument(
        "--rollin",
        action="store_true",
        help="verify VRPO inputs and all same-hand PRISM actor rows",
    )
    parser.add_argument("--steps", type=int, default=320)
    parser.add_argument("--tables", type=int, default=8)
    parser.add_argument(
        "--compare-reviews",
        action="store_true",
        help="after compat, compare selection and branch scheduling in four modes",
    )
    parser.add_argument(
        "--compare-prism",
        action="store_true",
        help="compare sequential and interleaved paired rollouts only, without training",
    )
    parser.add_argument(
        "--pipeline",
        type=int,
        metavar="DEVICES",
        help="check WU workers, delayed labels, IPC and practice prefetch",
    )
    parser.add_argument(
        "--replicas",
        type=int,
        metavar="DEVICES",
        help="check learner minibatches and replicas without playing a match",
    )
    parser.add_argument(
        "--trace-ops",
        action="store_true",
        help="synchronize each PyTorch operation in --replicas only",
    )
    args = parser.parse_args()
    if vars(args).pop("rollin"):
        os.environ.setdefault("WU_DEVICE_INPUTS", "1")
        os.environ.setdefault("WU_PRISM_ACTIONS", "seven")
        print(json.dumps(check_rollin(args.device, args.seed, args.tables)))
        return
    trace = vars(args).pop("trace_ops")
    replicas = vars(args).pop("replicas")
    if replicas is not None:
        print(json.dumps(check_replicas(args.device, args.seed, replicas, trace=trace)))
        return
    if trace:
        parser.error("--trace-ops requires --replicas")
    compare_prism = vars(args).pop("compare_prism")
    count = vars(args).pop("pipeline")
    if count is not None:
        print(json.dumps(check_pipeline(args.device, args.seed, count)))
        return
    if min(args.steps, args.tables) <= 0:
        parser.error("steps and tables must be positive")
    if compare_prism:
        os.environ.setdefault("WU_CHECK_SPECIAL", "1")
        torch.set_num_threads(1)
        torch.manual_seed(args.seed)
        model = model_for(SimpleNamespace(experiment="WU", checkpoint=None)).to(
            args.device
        )
        rows = compare_selection(
            model, args.device, args.seed, args.tables, branches_only=True
        )
        print(json.dumps({"result": "PASS", "training": False, "modes": rows}))
        return
    print(json.dumps(run(**vars(args)), ensure_ascii=False))


if __name__ == "__main__":
    try:
        main()
    finally:
        faulthandler.cancel_dump_traceback_later()
