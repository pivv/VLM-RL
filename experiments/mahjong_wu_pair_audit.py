"""Paired hanchans with a single focal WU intervention."""

import argparse
from collections import Counter, defaultdict
from contextlib import ExitStack, contextmanager
from pathlib import Path

import numpy as np
import torch

from experiments import mahjong_arena as arena
from experiments import mahjong_arena_batch as batch
from experiments import mahjong_wu_evaluation as evaluation
from experiments import mahjong_wu_review as review
from experiments.mahjong_arena_stats import CALLS
from experiments.mahjong_vs_sl import choose_greedy
from experiments.mahjong_wu_discard_check import label
from experiments.mahjong_wu_display import cells
from experiments.mahjong_wu_gap_check import _committed_policy
from experiments.mahjong_wu_sensitivity import check_model, remove_forecasts
from experiments.mahjong_wu_study import LOOKAHEAD
from experiments.rollout_pool import lock
from experiments.run_storage import write_json
from vlm_rl.envs.mahjong.constants import PAD_HAND
from vlm_rl.envs.mahjong.opponents import Responses
from vlm_rl.envs.mahjong.policy import FACE


def checkpoint(out, step):
    if step == "latest":
        return _committed_policy(out)
    step = int(step)
    commit = review.latest(out)
    if not commit or review.read(commit)["step"] < step:
        raise ValueError(f"{step}회 저장 전입니다.")
    stages = evaluation.plan_for_run(review.read(out / "run.json"), out)
    paths = [out / "models" / s.model for s in stages if s.step == step]
    paths.append(out / "arena-progress" / f"{step:04}" / "model.pt")
    for path in paths:
        if path.is_file():
            return step, review.digest(path), arena.load(path)
    if review.read(commit)["step"] == step:
        actual, digest, model = _committed_policy(out)
        if actual == step:
            return step, digest, model
    raise ValueError(
        f"{step}회 가중치가 없습니다. 보관된 아레나 회차나 latest를 지정하세요."
    )


@contextmanager
def rival(name, model, workers):
    # The same frozen model may play all four seats. Only the focal inference
    # callback installs hooks. Opponent batches always run outside that scope.
    policies, external, bridges = {"wu": model}, {}, []
    try:
        if name == "self":
            policies[name] = model
        elif name == "mahjax":
            from experiments.mahjong_mahjax import choose, official, public_inputs
            from play.mahjong.table import Table

            infer = official(Path("runs/mahjax-weights"))
            infer(
                public_inputs(Table((), 0, 169).observation, False)
            ).block_until_ready()
            external[name] = lambda t: choose(t, infer)
        else:
            external[name] = arena.external_player(name, workers, bridges)
        yield policies, external, bool(bridges)
    finally:
        for bridge in bridges:
            bridge.close()


def _key(choice):
    # Ignore physical copies of the same face. Red fives remain different.
    return choice.kind, tuple(sorted(FACE[t] for t in choice.tiles))


def observe(c, table, on, off, modes):
    """Two independent policy outputs on one live, unmodified baseline state."""
    choices = table.choices
    a, b = choices[on], choices[off]
    changed = _key(a) != _key(b)
    c["decisions"] += 1
    c["changed"] += changed
    if changed:
        c[f"move.{a.kind}>{b.kind}"] += 1
    if any(x.kind in CALLS for x in choices):
        c["calls"] += 1
        c["call_changed"] += changed
        c["on_call"] += a.kind in CALLS
        c["off_call"] += b.kind in CALLS
    if choices[0].kind != "discard":
        return
    # Only now look at hidden hands to score immediate legal ron exposure.
    info = label(table.board, table.observation)
    ra, rb = a.kind == "riichi", b.kind == "riichi"
    tile_changed = info["tiles"][on] != info["tiles"][off]
    ca, cb = bool(info["winners"][on]), bool(info["winners"][off])
    c["cuts"] += 1
    c["tile_changed"] += tile_changed
    c["declaration_only"] += ra != rb and not tile_changed
    if info["offer"]:
        c["offers"] += 1
        c["on_declare"] += ra
        c["off_declare"] += rb
        c["stop_declare"] += ra and not rb
        c["start_declare"] += rb and not ra
    if info["threat"] == "reach":
        c["chased"] += 1
        c["push_fold"] += modes[on] == 1 and modes[off] == 2 and not (ra or rb)
        c["fold_push"] += modes[on] == 2 and modes[off] == 1 and not (ra or rb)
    if info["mixed"]:
        c["mixed"] += 1
        c["mixed_changed"] += tile_changed
        c["on_ron"] += ca
        c["off_ron"] += cb
        c["on_avoid"] += not ca and cb
        c["off_avoid"] += ca and not cb


@contextmanager
def mask_lookahead(model, variant):
    """Ablate Actor projections only. Preserve legal moves, tile IDs and public risk."""
    from experiments.mahjong_wu_draw_gate import mask_forecast
    from vlm_rl.envs.mahjong import calculated_hand as calc

    if variant not in LOOKAHEAD or not (model.public_hybrid and model.actor_placement):
        raise ValueError("전망 대조는 Actor 순위 보조가 있는 hybrid에서 지원합니다")
    if not model.decision_tokens or model.call_head == "followup":
        raise ValueError("전망 대조에는 WU 행동 토큰 모델이 필요합니다")
    hand = variant in ("hand", "hand-draw")
    draw = variant in ("draw", "hand-draw")
    cut = None
    draw_calls = 0

    def hide_draw(gate, args):
        nonlocal draw_calls
        draw_calls += 1
        return mask_forecast(gate, args)

    def hide_quotes(module, args, kwargs):
        # Called on every preview as well as the resolved batch. This projection
        # feeds both the hand tiles and the riichi / decline option tokens.
        nonlocal cut
        values, ranks, opened, choices, inventory = args
        cut = choices[..., 0:1] == 1
        masked = values.masked_fill(cut, 0)
        # calc.calculate packs 11 shape fields followed by board, retained
        # dora and a valid-discard flag. Keep the directly observed facts.
        masked[..., 1:4] = values[..., 1:4]  # closed, riichi, yakuhai
        masked[..., 11 : len(calc.SCALES) + 1] = values[..., 11 : len(calc.SCALES) + 1]
        masked[..., calc.EXPOSURE] = values[..., calc.EXPOSURE]
        if kwargs.get("settlement") is not None:
            kwargs = dict(
                kwargs, settlement=kwargs["settlement"].masked_fill(cut[..., None], 0)
            )
        return (masked, ranks, opened, choices, inventory), kwargs

    def fixed_draw(module, args, output):
        # The first 14 entries are populated by plain discards only. The
        # remaining action slots also include calls and actual win offers.
        return torch.cat(
            (
                torch.zeros_like(output[:, :PAD_HAND]),
                output[:, PAD_HAND:].masked_fill(cut, 0),
            ),
            dim=1,
        )

    def discard_rows(module, args, output):
        return output.masked_fill(cut, 0)

    def zero(module, args, output):
        return torch.zeros_like(output)

    actions = model.actions
    with ExitStack() as hooks:
        if hand:
            hooks.enter_context(
                model.actor_decoder.forecast.register_forward_pre_hook(
                    hide_quotes, with_kwargs=True
                )
            )
            hooks.enter_context(
                model.actor_fixed_draw.register_forward_hook(fixed_draw)
            )
            for layer in (model.shape_projection, model.actor_frontier):
                hooks.enter_context(layer.register_forward_hook(zero))
            for layer in (
                actions.outcomes,
                actions.widths,
                actions.route_widths,
                actions.riichi_delta,
            ):
                hooks.enter_context(layer.register_forward_hook(discard_rows))
        if draw:
            hooks.enter_context(
                actions.draw_encoder.register_forward_pre_hook(hide_draw)
            )
        yield
    if (hand and cut is None) or (draw and not draw_calls):
        raise ValueError(f"Actor 전망 경로 미실행 {variant}")


class Probe:
    def __init__(self, variant=None, no_prob=None):
        self.variant = variant
        self.no_prob = no_prob
        self.counts = defaultdict(Counter)
        self.first_change = {}

    def normal(self, model, tables, jobs):
        # Match policy.action_logits, retaining the encoded actions for the
        # same push/fold labels that supervise the prediction head.
        x = model._inputs(batch.encode(model, tables))
        logits = model(x, actor_only=True)[0].float().cpu()
        modes = Responses.discard_modes(
            x[2], x[7], x[8], x[0], x[1][:, :PAD_HAND, 7]
        ).tolist()
        on = [
            choose_greedy(t.choices, row[: len(t.choices)], model)
            for t, row in zip(tables, logits, strict=True)
        ]
        off = self.masked(model, tables, jobs)
        for job, t, a, b, m in zip(jobs, tables, on, off, modes, strict=True):
            if a != b and job not in self.first_change:
                self.first_change[job] = (self.counts[job]["decisions"], b)
            observe(self.counts[job], t, a, b, m)
        return on

    def masked(self, model, tables, jobs):
        # Encode again inside the intervention so the chi/pon and declaration
        # follow-up discard proposals can change as well.
        if self.variant in LOOKAHEAD:
            with mask_lookahead(model, self.variant):
                return batch.decisions(model, tables)
        if self.variant:
            from experiments.mahjong_wu_public_audit import masked

            with masked(model, self.no_prob, self.variant) as actor:
                return batch.decisions(actor, tables)
        with remove_forecasts(model, "no_pair"):
            return batch.decisions(model, tables)


def outcome(data):
    game = data["match"]
    s = game["focal"]
    stats = data["behavior"][s]
    summary = arena.Summary()
    summary.add(game)
    return dict(
        rank=game["ranks"][s],
        last=int(game["ranks"][s] == 4),
        score=summary.net_score,
        hands=summary.hands,
        win=summary.agari,
        deal_in=summary.deal_in,
        riichi=stats["riichi_hands"],
        open=stats["open_hands"],
        later=stats["riichi.later"],
        passed=stats["riichi_hands"] - stats["riichi.direct"],
    )


def prefix_matches(moves, other, seat, expected):
    """Before the first intervention both games should replay identically."""
    count = 0
    for a, b in zip(moves, other):
        if a["seat"] != b["seat"] or a["wall"] != b["wall"]:
            return False
        if a["index"] != b["index"]:
            return a["seat"] == seat and expected == (count, b["index"])
        count += int(a["seat"] == seat and not a["forced"])
    return expected is None and len(moves) == len(other)


def play_block(args, name, players, jobs):
    policies, external, events = players
    variant = getattr(args, "variant", None)
    probe = Probe(variant, getattr(args, "no_prob", None))
    original = {}
    rows = {}

    def collect(job, data):
        original[job] = (data["match"], data["moves"], outcome(data))

    def compare(job, data):
        game, moves, on = original.pop(job)
        identity = arena.pair_row(game, data["match"])
        rows[job] = dict(
            seed=identity["seed"],
            seat=identity["focal"],
            prefix_ok=prefix_matches(
                moves, data["moves"], identity["focal"], probe.first_change.get(job)
            ),
            on=on,
            off=outcome(data),
            actions=dict(probe.counts[job]),
        )

    for title, decide, publish in (
        ("사용", probe.normal, collect),
        ("제거", probe.masked, compare),
    ):
        print(f"{name}  {variant or '나 vs 상대'} {title}  {len(jobs)}반장", flush=True)
        batch.play(
            jobs,
            "wu",
            name,
            policies,
            external,
            start=args.start,
            device=args.device,
            tables=args.tables,
            workers=args.workers,
            publish=publish,
            events=events,
            candidate_decisions=decide,
        )
    if original or len(rows) != len(jobs):
        raise ValueError("검증된 대결 쌍 수 불일치")
    return [rows[j] for j in jobs]


METRICS = {
    "rank": ("평균순위", None),
    "dan": ("7단 pt", None),
    "last": ("4위율", None),
    "score": ("반장 순점수", None),
    "win": ("화료율", "hands"),
    "deal_in": ("방총률", "hands"),
    "riichi": ("리치율", "hands"),
    "open": ("부로율", "hands"),
    "later": ("선언 통과 후 방총률", "passed"),
    "mixed": ("같은 국면 론 노출률", "mixed"),
}


def summarize(rows):
    n = len(rows)
    if not n or len({r["seed"] for r in rows}) != n:
        raise ValueError("서로 다른 시드의 대결 쌍이 필요합니다.")
    counts = Counter()
    for row in rows:
        counts.update(row["actions"])
    better = sum(r["off"]["rank"] > r["on"]["rank"] for r in rows)
    worse = sum(r["off"]["rank"] < r["on"]["rank"] for r in rows)
    stats = dict(
        pairs=n,
        actions=dict(counts),
        on_better=better,
        off_better=worse,
        tie=n - better - worse,
        changed_games=sum(bool(r["actions"].get("changed")) for r in rows),
        unexpected=sum(not r["prefix_ok"] for r in rows),
    )
    # Within one seed the two trajectories can differ in length. Pool the
    # denominators independently on every resample, keeping the seed paired.
    rng = np.random.default_rng(1222)
    weights = rng.multinomial(n, np.full(n, 1 / n), size=2000).astype(float)
    for key, (_, denominator) in METRICS.items():

        def values(row, side, key=key, denominator=denominator):
            if key == "mixed":
                return [
                    row["actions"].get(side + "_ron", 0),
                    row["actions"].get("mixed", 0),
                ]
            game = row[side]
            if key == "dan":
                return [arena.DAN[game["rank"] - 1], 1]
            return [game[key], game[denominator] if denominator else 1]

        data = np.asarray(
            [[values(r, s) for s in ("on", "off")] for r in rows], dtype=float
        )
        scale = 1 if key in ("rank", "score", "dan") else 100
        num, den = data.sum(axis=0).T
        if not den.all():
            continue
        on, off = (num / den * scale).tolist()
        ci = None
        if n >= 2:
            resampled = (weights @ data.reshape(n, 4)).reshape(-1, 2, 2)
            valid = resampled[:, :, 1].min(axis=1) > 0
            if valid.all():
                means = resampled[:, :, 0] / resampled[:, :, 1] * scale
                ci = np.quantile(means[:, 1] - means[:, 0], [0.025, 0.975]).tolist()
        stats[key] = dict(
            on=on, off=off, delta=off - on, ci=ci, samples=den.astype(int).tolist()
        )
    return stats


def display(name, stats, variant=None):
    def fraction(k, total):
        return (
            f"{c[k]:,}/{c[total]:,} ({100 * c[k] / c[total]:.2f}%)" if c[total] else "-"
        )

    c = Counter(stats["actions"])
    print(
        f"\n{name}  {stats['pairs']:,}쌍  WU 한 자리의 {variant or '나 vs 상대'} 입력만 변경"
    )
    print(
        f"같은 국면  선택 변경 {fraction('changed', 'decisions')}  타패 변경 {fraction('tile_changed', 'cuts')}  선언만 변경 {c['declaration_only']:,}"
    )
    print(
        f"리치 기회 {c['offers']:,}  선언 {c['on_declare']:,}→{c['off_declare']:,}  선언→미선언 {c['stop_declare']:,}  미선언→선언 {c['start_declare']:,}"
    )
    print(
        f"울기 기회 선택 변경 {fraction('call_changed', 'calls')}  치·퐁·대명깡 선택 {c['on_call']:,}→{c['off_call']:,}"
    )
    print(
        f"상대 리치 중 {c['chased']:,}타  밀기→내리기 {c['push_fold']:,}  내리기→밀기 {c['fold_push']:,}"
    )
    print(
        f"론패·회피패 공존 {c['mixed']:,}타  패 변경 {c['mixed_changed']:,}  사용만 회피 {c['on_avoid']:,}  제거만 회피 {c['off_avoid']:,}"
    )
    print(
        f"종국  사용 쪽 순위 우세/동률/열세 {stats['on_better']}/{stats['tie']}/{stats['off_better']}  정상 경로 중 선택이 바뀐 반장 {stats['changed_games']:,}"
    )
    if stats["unexpected"]:
        print(
            f"주의  첫 행동 차이가 같은 국면의 대조와 다른 쌍 {stats['unexpected']}개 포함. 종국 차이에 다른 변동이 섞일 수 있음."
        )
    print("지표                      사용       제거   제거−사용  시드 쌍 95% CI")
    for key, (title, _) in METRICS.items():
        if key not in stats:
            continue
        m = stats[key]
        width = 22 - cells(title)
        d = 3 if key == "rank" else 0 if key == "score" else 2
        ci = m["ci"]
        interval = f"[{ci[0]:+,.{d}f}, {ci[1]:+,.{d}f}]" if ci else "-"
        print(
            f"{title}{' ' * width}{m['on']:8,.{d}f}  {m['off']:9,.{d}f}  {m['delta']:+10,.{d}f}  {interval}"
        )
    print(
        "순위·4위율·방총률 차이가 양수면 사용 우세. 7단 pt는 음수면 사용 우세. 비율은 %, 차이는 %p. 론 노출은 즉시 론 가능 여부."
    )
    print(
        "변경은 정상 경로의 같은 국면에서 비교. 종국은 같은 시드·좌석에서 각각 끝까지 대국."
    )


def evaluate(args, step, digest, model, name):
    folder = args.out / "pair-audit" / f"{step:04}-{digest[:10]}" / name
    folder.mkdir(parents=True, exist_ok=True)
    variant = getattr(args, "variant", None)
    suffix = f"-no-{variant}" if variant else ""
    report = folder / f"{args.start}-{args.device}{suffix}.json"
    config = dict(
        version=2,
        step=step,
        sha256=digest,
        opponent=name,
        start=args.start,
        device=args.device,
    )
    if variant:
        config["variant"] = variant
    with lock(report.with_suffix(".lock"), wait=False):
        data = review.read(report) if report.exists() else dict(config=config, rows=[])
        if data["config"] != config:
            raise ValueError(f"기존 비교 설정이 다릅니다  {report}")
        rows = data["rows"]
        if any(
            (r["seed"], r["seat"]) != (args.start + i, i % 4)
            for i, r in enumerate(rows)
        ):
            raise ValueError(f"저장된 대결 시드·좌석 불일치  {report}")
        if len(rows) < args.pairs:
            with rival(
                name, model, min(args.workers, args.tables, args.pairs)
            ) as players:
                while len(rows) < args.pairs:
                    end = min(args.pairs, len(rows) + args.tables)
                    jobs = [(i, "wu") for i in range(len(rows), end)]
                    print(
                        f"{name}  시드 쌍 {len(rows) + 1}~{end}/{args.pairs}",
                        flush=True,
                    )
                    rows.extend(play_block(args, name, players, jobs))
                    data["summary"] = summarize(rows)
                    write_json(report, data)
                    print(
                        f"{name}  완료 {len(rows)}/{args.pairs}쌍  {report}", flush=True
                    )
        result = (
            data["summary"]
            if len(rows) == args.pairs
            else summarize(rows[: args.pairs])
        )
        display(name, result, variant)
        print(f"결과 {report}  누적 {len(rows)}쌍")


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    source = p.add_mutually_exclusive_group(required=True)
    source.add_argument("--out", type=Path)
    source.add_argument("--from-report", type=Path, help="저장된 누적 결과만 조회")
    p.add_argument("--step", default="latest", help="저장된 아레나 회차 혹은 latest")
    p.add_argument(
        "--opponents",
        nargs="+",
        choices=("self", "mahjax", "epsilon", "miai-c"),
        default=["self"],
    )
    p.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    p.add_argument(
        "--remove",
        choices=("prob", "latent", "both", "all", *LOOKAHEAD),
        help="기본·all은 공개 예측 세 조건. hand 타패 직후, draw 34종 계산값, hand-draw 둘 다",
    )
    p.add_argument("--pairs", type=int, default=32)
    p.add_argument("--start", type=int, default=1000870000)
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--tables", "--arena-tables", type=int, default=32)
    args = p.parse_args(argv)
    if args.from_report:
        data = review.read(args.from_report)
        config = data["config"]
        print(f"WU 저장 {config['step']}회 {config['sha256'][:10]}  {config['device']}")
        display(config["opponent"], data["summary"], config.get("variant"))
        return
    if (
        min(args.pairs, args.workers, args.tables) < 1
        or not 0 <= args.start <= 2**32 - args.pairs
    ):
        p.error("시드 범위와 쌍·워커·탁 수 확인 필요")
    if args.step != "latest" and (not args.step.isdecimal() or int(args.step) < 1):
        p.error("--step은 저장 회차 또는 latest")
    if args.device == "cuda" and not torch.cuda.is_available():
        p.error("CUDA를 사용할 수 없습니다.")
    if args.pairs % 4:
        print("시작 좌석을 균등하게 하려면 --pairs를 4의 배수로 지정하세요.")
    torch.set_num_threads(1)
    step, digest, model = checkpoint(args.out, args.step)
    if not getattr(model, "public_hybrid", False):
        if args.remove:
            p.error("--remove는 hybrid 저장본에서만 사용할 수 있습니다.")
        check_model(model)
    model.to(args.device)
    print(
        f"WU 저장 {step}회 {digest[:10]}  {args.device}  상대당 {args.pairs}쌍  상대 세 자리 고정"
    )
    variants = [None]
    if getattr(model, "public_hybrid", False):
        from experiments.mahjong_wu_public_audit import VARIANTS, stripped

        variants = VARIANTS if args.remove in (None, "all") else [args.remove]
        args.no_prob = (
            stripped(model) if "prob" in variants or "both" in variants else None
        )
    for name in dict.fromkeys(args.opponents):
        for args.variant in variants:
            evaluate(args, step, digest, model, name)


if __name__ == "__main__":
    main()
