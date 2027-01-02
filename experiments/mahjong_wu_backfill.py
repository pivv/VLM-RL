"""Rebuild completed WU arena reports without touching the live arena or trainer."""

import argparse
from collections import Counter, defaultdict
from contextlib import redirect_stdout
from io import StringIO
from itertools import islice
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from experiments import mahjong_arena as arena
from experiments import mahjong_arena_forecast as forecast
from experiments import mahjong_wu_analysis as analysis
from experiments import mahjong_wu_arena_report as report
from experiments import mahjong_wu_audit as audit
from experiments import mahjong_wu_review as review
from experiments import mahjong_wu_scores as scores
from experiments.mahjong_arena_stats import Behavior
from experiments.rollout_pool import lock
from experiments.run_storage import write_json
from vlm_rl.envs.mahjong import wt_batch


class Checkpoint:
    """Keep at most one verified model on the offline worker."""

    def __init__(self, args):
        self.args = args
        self.model = self.digest = None
        self.hashes = {}
        self.grps = {}
        self.grp_sources = {}

    def retain_grps(self, games):
        """Pin historical GRPs before lengthy replay, even for cached matches."""
        from experiments import mahjong_wu_rank_audit as rank

        out = self.args.out
        pointer = review.latest(out)
        if not pointer:
            return
        self.grp_sources = rank.placement_sources(out, review.read(pointer)["step"])
        found = total = 0
        for step in dict.fromkeys(g["step"] for g in games):
            active = self.grp_sources.get(step)
            if not isinstance(active, dict):
                continue
            total += 1
            try:
                judge, source = rank.evaluator(
                    out, step, sources=self.grp_sources, retain=True
                )
            except (OSError, ValueError, RuntimeError) as exc:
                judge, source = None, f"당시 GRP 확인 실패  {exc}"
            self.grps[step] = judge, source
            if judge is None:
                print(f"{step}회  {source}", flush=True)
            else:
                found += 1
                if source != active["file"] and not source.startswith("arena-grp/"):
                    print(f"{step}회  당시 GRP 사본 확보  {source}", flush=True)
        if total:
            print(f"당시 GRP 원본 확인  {found}/{total}회  SHA-256 일치", flush=True)

    def get(self, folder, digest):
        if not self.args.device:
            return None
        if self.digest == digest:
            return self.model
        from experiments.mahjong_mixed import load

        path = self.resolve(folder, digest)
        if path is None:
            print(f"당시 모델 없음  {digest[:12]}  패보와 저장값만 사용", flush=True)
            return None
        print(f"당시 모델 확인  {path}  {self.args.device}", flush=True)
        self.model = self.digest = None
        if self.args.device == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA 장치가 없어 재추론할 수 없습니다")
        self.model = load(path).to(self.args.device)
        self.digest = digest
        return self.model

    def resolve(self, folder, digest):
        out = self.args.out
        paths = [self.args.model] if self.args.model else []
        comparison = folder / "comparison.json"
        info = review.read(comparison).get("A", {}) if comparison.is_file() else {}
        if info.get("path"):
            path = Path(info["path"])
            paths.extend([out / "models" / path.name, path])
        paths.extend(
            [
                folder.parent / "model.pt",
                out / "models" / f"arena-{folder.parent.name}.pt",
            ]
        )
        paths.extend(sorted((out / "review").glob("*/model.pt")))
        for path in dict.fromkeys(paths):
            if not path.is_file():
                continue
            st = path.stat()
            key = (path, st.st_size, st.st_mtime_ns)
            if key not in self.hashes:
                self.hashes[key] = review.digest(path)
            if self.hashes[key] == digest:
                return path
        return None


def _infer(jobs, model, batch):
    for start in range(0, len(jobs), batch):
        part = jobs[start : start + batch]
        views = [view for _, _, view in part]
        encoded = wt_batch.encode_batch(model, views)
        _, readings = scores.score_batch(model, encoded, views)
        for (replay, i, _), reading in zip(part, readings, strict=True):
            if reading is None:
                raise ValueError(f"{replay.path} 수순 {i} 타패 예측 실패")
            replay.fresh[i] = reading


class Record:
    """Verified arena readings, shared by backfill and offline comparisons."""

    def __init__(self, path, item, solo, digest, archive, cache):
        self.path = path
        self.item = item
        self.solo = solo
        self.data = review.read(path)
        moves = self.data["moves"]
        live = scores.load(path, self.data, digest)
        self.readings = {i: live[id(r)] for i, r in enumerate(moves) if id(r) in live}
        cached = scores.load(path, self.data, digest, directory=cache)
        self.cached = {i: cached[id(r)] for i, r in enumerate(moves) if id(r) in cached}
        self.fresh = {}
        extra = self.cached
        if archive.is_file():
            extra = scores.archived(archive, path, digest, personal=True) | self.cached
        for i, value in extra.items():
            if i not in self.readings:
                self.readings[i] = value
            elif self.readings[i].personal is None and value.personal is not None:
                self.readings[i] = self.readings[i]._replace(personal=value.personal)


class Replay(Record):
    def __init__(self, path, item, solo, digest, archive, cache):
        super().__init__(path, item, solo, digest, archive, cache)
        moves = self.data["moves"]
        self.replay()
        self.pending = []
        self.missing = 0
        self.saved = 0
        for cuts in self.observer.cuts.values():
            for i, view, move, _ in cuts:
                if (
                    (view.seat == item["focal"]) != solo
                    or moves[i]["forced"]
                    or view.seats[view.seat].reached
                ):
                    continue
                value = self.readings.get(i)
                if value is None:
                    self.missing += 1
                    self.pending.append((i, view))
                else:
                    self.saved += 1
                    if value.personal is None and forecast.response_arm(
                        view, move, value
                    ):
                        self.pending.append((i, view))

    def replay(self):
        self.observer = Behavior(self.item["focal"], self.readings)
        # Retain public views until the missing hold/reach outputs have arrived.
        self.observer.personal = True
        arena.simulate(
            (),
            self.item["seed"],
            self.item["focal"],
            self.data,
            None,
            inspect_move=self.observer.inspect,
        )

    def finish(self, digest, cache, counts, progress):
        if self.fresh:
            self.cached.update(self.fresh)
            scores.save(self.path, digest, sorted(self.cached.items()), directory=cache)
            for i, value in self.fresh.items():
                prior = self.readings.get(i)
                self.readings[i] = (
                    value if prior is None else prior._replace(personal=value.personal)
                )
            if self.missing:
                # Legal alternative ron labels require the live board at the discard.
                self.replay()
            else:
                for cuts in self.observer.cuts.values():
                    for j, (i, view, move, reading) in enumerate(cuts):
                        if i in self.fresh:
                            cuts[j] = i, view, move, self.readings[i]
        progress["saved"] += self.saved
        progress["inferred"] += len(self.fresh)
        progress["missing"] += sum(i not in self.readings for i, _ in self.pending)
        progress["pending"] += len(self.pending) - len(self.fresh)
        stats = self.observer.finish(self.data["match"])
        for seat, values in enumerate(stats):
            if (seat == self.item["focal"]) == self.solo:
                counts.update(values)


def _pairs(folder, source, digest, archive, cache, *, record_type=Replay):
    cfg = review.read(folder / "config.json")
    if (
        cfg != source["config"]
        or cfg.get("checkpoint") != digest
        or cfg.get("game_type") != 169
        or cfg.get("rules") != "tenhou"
        or cfg.get("candidate", "ppo") != "ppo"
    ):
        raise ValueError("저장된 대결 설정과 패보 폴더 불일치")
    bot = review.name(cfg["opponent"])
    seeds = source["paired"]["seeds"]
    if len(seeds) != source["result"]["pairs"] or len(
        {x["seed"] for x in seeds}
    ) != len(seeds):
        raise ValueError("유효 시드 쌍 불일치")
    for item in seeds:
        pair = []
        for side in ("ppo", bot):
            path = folder / f"{int(item['seed'])}-{side}.json"
            pair.append(
                record_type(
                    path,
                    item,
                    side == "ppo",
                    digest,
                    archive / (path.stem + ".npz"),
                    cache,
                )
            )
        if arena.pair_row(*(g.data["match"] for g in pair)) != item:
            raise ValueError(f"시드 {item['seed']} 정산과 대결 기록 불일치")
        yield from pair


@torch.inference_mode()
def restore_forecast(args, game, source, checkpoint):
    step, name = game["step"], game["opponent"]
    dest = report.forecast_folder(args.out, game)
    dest.mkdir(parents=True, exist_ok=True)
    folder = args.out / "arena-progress" / f"{step:04}" / name
    archive = args.out / f"audit-{step:04}" / name
    cache = dest / "decisions"
    digest = source["result"]["A"]["sha256"]
    total = 2 * game["pairs"]
    print(f"{step}회 {name}  패보 {total}반장", flush=True)
    old = report.cached_forecast(args.out, game)
    if not args.refresh:
        if old and (not old["pending"] or not args.device):
            print(f"  저장된 복원 결과 사용  미계산 {old['pending']:,}타")
            return
        if not old and any(
            k.startswith("forecast.response_") for k in game["breakdown"]["WU"][3]
        ):
            print("  대결 당시 세부 기록 사용")
            return
    counts, progress = Counter(), Counter()
    stream = _pairs(folder, source, digest, archive, cache)
    done = 0
    model = None
    checked = False
    while chunk := list(islice(stream, 16)):
        jobs = []
        for replay in chunk:
            for i, view in replay.pending:
                if not checked:
                    model = checkpoint.get(folder, digest)
                    checked = True
                if model is not None and (
                    getattr(model, "action_outcomes", False)
                    or getattr(model, "public_interaction", False)
                    or i not in replay.readings
                ):
                    jobs.append((replay, i, view))
        if jobs:
            _infer(jobs, model, args.batch)
        for replay in chunk:
            replay.finish(digest, cache, counts, progress)
        done += len(chunk)
        print(
            f"  {done}/{total}반장  저장값 {progress['saved']:,}타  재추론 {progress['inferred']:,}타",
            flush=True,
        )
    result = source["result"]["A"]
    for key, expected in (("hands", "hands"), ("wins", "agari")):
        if expected in result and counts[key] != result[expected]:
            raise ValueError(f"{name} 대결 {key} 집계 불일치")
    original = game["breakdown"]["WU"][3]
    for k in ("offers.riichi", "actions.riichi"):
        if k in original and original[k] != counts[k]:
            raise ValueError(f"{name} 대결 {k} 불일치")
    forecast.finalize(counts)
    # Do not replace a whole-match statistic with a subset of its games.
    stats = {k: v for k, v in counts.items() if k.startswith("riichi.")}
    for k in ("offers.riichi", "actions.riichi"):
        stats[k] = counts[k]
    if not progress["missing"]:
        for k, v in counts.items():
            if k.startswith("forecast.") and not (
                progress["pending"] and k.startswith("forecast.response_")
            ):
                stats[k] = v
    if old and old["pending"] < progress["pending"]:
        print("  기존 복원 결과의 표본이 더 많아 유지")
        return
    write_json(
        dest / "summary.json",
        {
            "version": 1,
            "source": game["forecast_key"],
            "stats": stats,
            "pending": progress["pending"],
            "inferred": progress["inferred"],
        },
    )
    print(f"  복원 완료  미계산 {progress['pending']:,}타  {dest}", flush=True)


def capture(fn, *args, **kwargs):
    """Keep human-readable detail alongside the machine-readable aggregates."""
    with redirect_stdout(StringIO()) as text:
        data = fn(*args, **kwargs)
    return data, text.getvalue().strip()


class MissingCheckpoint(Exception):
    pass


def paired_jobs(args, game, source):
    """Check the journal, model and both lineups before any replay."""
    step, name = game["step"], game["opponent"]
    options = SimpleNamespace(
        arena=args.out / "arena-progress" / f"{step:04}",
        out=args.out / f"audit-{step:04}",
        opponents=[name],
        pairs=0,
        device=args.device,
        batch=args.batch,
        workers=args.gpus,
        oracle=False,
    )
    folder = options.arena / name
    if (
        review.read(folder / "config.json") != source["config"]
        or review.read(folder / "paired.json")["seeds"] != source["paired"]["seeds"]
    ):
        raise ValueError("저장된 대결과 패보 폴더 불일치")
    jobs = list(audit._games(options))
    digest = source["result"]["A"]["sha256"]
    if len(jobs) != game["pairs"] * 2 or jobs[0][2]["model"] != digest:
        raise ValueError("대결 모델 또는 시드 수 불일치")
    return options, jobs, folder, digest


def draw_gate(args, game, source, checkpoint):
    from experiments.mahjong_wu_draw_gate import evaluate

    label = f"{game['opponent']}@{game['step']}"
    if not args.refresh and analysis.cached(args.out, game, draw=True):
        print(f"{label}  쯔모 게이트 대조 재사용", flush=True)
        return True
    _, jobs, folder, digest = paired_jobs(args, game, source)
    model = checkpoint.get(folder, digest)
    if model is None:
        return False
    print(f"{label}  Actor 34패 쯔모 전망 사용·제거 비교", flush=True)
    row = {
        "version": analysis.DRAW_VERSION,
        "source": game["forecast_key"],
        "step": game["step"],
        "opponent": game["opponent"],
        "model": digest,
        "pairs": game["pairs"],
        "draw": evaluate(jobs, model, args.batch),
    }
    write_json(report.forecast_folder(args.out, game) / "draw-gate.json", row)
    return True


def prepare(args, game, source, checkpoint):
    """Reuse the same archive as legacy arena-audit and verify both lineups."""
    options, jobs, folder, digest = paired_jobs(args, game, source)
    # Archived oracle decisions are usable even if the checkpoint was removed.
    for _, dest, _, _ in jobs:
        if dest.exists():
            with np.load(dest, allow_pickle=False) as z:
                options.oracle = audit.read(z, "meta")["oracle"]
            break
    # Earlier Q archives can predate the hidden shanten/ukeire labels.
    # Only request a rebuild when the original weights support those heads.
    path = checkpoint.resolve(folder, digest)
    if path is not None:
        state = torch.load(path, map_location="meta", mmap=True, weights_only=True)
        options.oracle = any(k.startswith("central.") for k in state["policy"])
        options.require_shape = options.oracle and state["config"].get("rival_shape")
    for _, _, meta, _ in jobs:
        meta["oracle"] = options.oracle

    def resolve():
        if path is None:
            raise MissingCheckpoint
        return path

    try:
        audit.record(options, jobs=jobs, resolve=resolve, upgrade=True)
    except MissingCheckpoint:
        return jobs, None
    # Restrict aggregation to committed seeds. A retried evaluation may leave
    # excluded or previously valid games alongside the newly committed ones.
    pairs = [(a[2], a[1], b[1]) for a, b in zip(jobs[::2], jobs[1::2], strict=True)]
    return jobs, pairs


def wait_metrics(jobs):
    """Reuse archived heads and true waits without another policy pass."""
    from experiments.mahjong_wu_diagnostics import Predictions
    from vlm_rl.envs.mahjong import opponents as op
    from vlm_rl.envs.mahjong import wait_profiles as wp

    stats = Predictions()
    fields = (
        "wait.shape_logits",
        "wait.whole_logits",
        "wait.position_logits",
        "wait.river_codes",
    )
    for src, path, identity, _ in jobs:
        with np.load(path, allow_pickle=False) as z:
            meta = audit.read(z, "meta")
            expected = dict(
                identity, oracle=meta["oracle"], game_sha256=review.digest(src)
            )
            if meta != expected:
                raise ValueError(f"대기 형태 분석 패보 불일치  {path}")
            if any(k not in z.files for k in fields):
                return {}
            ids = [
                i
                for i, p in enumerate(audit.read(z, "positions"))
                if p["voluntary"] and p["wu"]
            ]
            if not ids:
                continue
            y = z["labels"][ids, :3]
            codes = np.zeros((*y.shape[:2], 34), np.int16)
            for i, j in np.argwhere(y[..., 0] == 1):
                counts = tuple(y[i, j, op.COUNT_START : op.ROUTE_START].tolist())
                for face in np.flatnonzero(y[i, j, 1:35] == 1):
                    codes[i, j, face] = wp.shape_code(counts, int(face))
            stats.waits(
                *(torch.from_numpy(z[k][ids, 1:]) for k in fields),
                torch.from_numpy(codes),
                torch.from_numpy(y),
            )
    report = stats.report()
    for metric in report.values():
        metric.pop("histogram", None)
    return report


@torch.inference_mode()
def rebuild(args, game, source, checkpoint):
    from experiments import mahjong_wu_placement as placement
    from experiments import mahjong_wu_rank_audit as rank

    done = rebuild_base(args, game, source, checkpoint)
    row = analysis.cached(args.out, game)
    if not row:
        return done
    run = review.read(args.out / "run.json")
    public = analysis.needs_public(row, run)
    boundaries = analysis.needs_boundaries(row)
    check_grp = analysis.needs_grp_audit(row)
    waits = analysis.needs_waits(row)
    if not (public or boundaries or check_grp or waits):
        return done
    options, jobs, folder, digest = paired_jobs(args, game, source)
    path = report.forecast_folder(args.out, game) / "analysis.json"
    step, name = game["step"], game["opponent"]

    def model():
        loaded = checkpoint.get(folder, digest)
        if loaded is None:
            raise MissingCheckpoint
        return loaded

    # Upgrade old summaries in place. No rerun of the oracle, draw gate
    # or predictor when the match archives already contain the readings.
    if boundaries or check_grp:
        if step in checkpoint.grps:
            judge, _ = checkpoint.grps[step]
        else:
            judge, _ = rank.evaluator(args.out, step, sources=checkpoint.grp_sources)
    if check_grp:
        from experiments import mahjong_wu_grp_audit

        if judge is None or judge == rank.grp.PROGRESS:
            print(f"{step}회 {name}  순위·점수 검증용 당시 GRP 없음", flush=True)
            done = False
        else:
            print(f"{step}회 {name}  GRP 순위·점수 단조성 검증", flush=True)
            matches = (
                (data["match"], owners) for data, owners in map(rank.read_game, jobs)
            )
            row["grp_audit"] = mahjong_wu_grp_audit.evaluate(matches, judge)
            write_json(path, row)
    if boundaries:
        old = row["placement"]
        keep_grp = "GRP" in old["groups"]["전체"]["baseline"] and (
            judge is None or judge == rank.grp.PROGRESS
        )
        hand = old["groups"]["전체"].get("hand_end")
        if keep_grp:
            print(f"{step}회 {name}  국 전후 비교용 당시 GRP 없음", flush=True)
            done = False
        if not keep_grp or (hand and "current_top1" not in hand):
            options.audit = jobs[0][1].parent.parent
            options.step = step
            try:
                reports = placement.evaluate(
                    options,
                    jobs,
                    rank.read_game,
                    judge,
                    model_factory=model,
                    display_results=False,
                )
            except MissingCheckpoint:
                done = False
            else:
                if keep_grp:
                    # Rank persistence needs only the archived moves. Preserve
                    # any validated GRP measurements if its file was rotated.
                    for key, group in reports[name]["groups"].items():
                        if key in old["groups"] and "hand_end" in group:
                            old["groups"][key]["hand_end"] = group["hand_end"]
                    reports[name] = old
                row["placement"] = reports[name]
                _, row["sections"]["rank"] = capture(placement.display, reports)
                write_json(path, row)
    if (public or waits) and any(not job[1].is_file() for job in jobs):
        jobs, pairs = prepare(args, game, source, checkpoint)
        if pairs is None:
            return False
    if waits:
        print(f"{step}회 {name}  대기 형태·버림패 후리텐 집계", flush=True)
        row["wait_metrics"] = wait_metrics(jobs)
        write_json(path, row)
    if public:
        from experiments import mahjong_wu_public_audit

        try:
            hybrid = model() if run.get("public_hybrid") else None
        except MissingCheckpoint:
            return False
        row["public"] = mahjong_wu_public_audit.evaluate(jobs, hybrid, args.batch)
        write_json(path, row)
    return done


@torch.inference_mode()
def rebuild_base(args, game, source, checkpoint):
    from experiments import mahjong_wu_audit_report as detail
    from experiments import mahjong_wu_placement as placement
    from experiments import mahjong_wu_rank_audit as rank

    step, name = game["step"], game["opponent"]
    dest = report.forecast_folder(args.out, game)
    old = analysis.cached(args.out, game)
    if not args.refresh and old and not old["missing"]:
        print(f"{step}회 {name}  통합 분석 재사용", flush=True)
        return True
    original = checkpoint.grp_sources.get(step)
    if step in checkpoint.grps:
        judge, grp_source = checkpoint.grps[step]
    else:
        judge, grp_source = rank.evaluator(
            args.out, step, sources=checkpoint.grp_sources
        )
    if judge is None and isinstance(original, dict):
        print(f"{step}회 {name}  GRP 비교만 보류", flush=True)
        if not args.refresh and old and old["missing"] == [old.get("grp_source")]:
            if grp_source != old["grp_source"]:
                old.update(grp_source=grp_source, missing=[grp_source])
                write_json(dest / "analysis.json", old)
            print(f"{step}회 {name}  나머지 분석 재사용", flush=True)
            return False
    print(f"{step}회 {name}  {game['pairs'] * 2}반장  전체 분석 준비", flush=True)
    jobs, pairs = prepare(args, game, source, checkpoint)
    restore_forecast(args, game, source, checkpoint)
    saved = report.cached_forecast(args.out, game)
    stats = game["breakdown"]["WU"][3] | (saved["stats"] if saved else {})
    row = {
        "version": analysis.VERSION,
        "source": game["forecast_key"],
        "step": step,
        "opponent": name,
        "pairs": game["pairs"],
        "model": jobs[0][2]["model"],
        "oracle": jobs[0][2]["oracle"],
        "grp_source": grp_source,
        "sections": {},
        "missing": [],
        "riichi": report._forecast_rows(
            stats, games=2 * game["pairs"], opponent=game["breakdown"]["상대"][3]
        ),
    }
    sections = row["sections"]
    missing = row["missing"]
    if saved and saved["pending"]:
        missing.append(f"WU 예측 {saved['pending']:,}타 미계산")
    _, sections["match"] = capture(report.detail_rows, game)
    boards = defaultdict(list)
    row["extensions"] = Counter()
    row["endgame"], sections["endgame"] = capture(
        rank.actual, jobs, boards, totals=row["extensions"]
    )
    if judge is None and isinstance(original, dict):
        missing.append(grp_source)
    row["grp"], sections["grp"] = capture(rank.calibration, boards, judge)
    if pairs is None:
        missing.append(
            f"당시 모델 {row['model'][:10]} 없음 · 양쪽 타패·행동별 순위 대기"
        )
    else:
        print(f"{step}회 {name}  수비·상대 예측·순위 집계", flush=True)
        options = SimpleNamespace(
            out=args.out,
            audit=jobs[0][1].parent.parent,
            step=step,
            opponents=[name],
            section=["all"],
            group="all",
            target="all",
            report=None,
            batch=args.batch,
        )
        data = detail.summarize(
            options, audit.VERSION, archives={name: pairs}, display=False
        )[name]
        row["audit"] = data
        _, sections["q"] = capture(detail.show_q, data["defense"]["WU"]["all"])
        for key in analysis.AUDIT:
            _, sections[key] = capture(detail.show_report, name, data, {key})

        def model():
            loaded = checkpoint.get(jobs[0][0].parent, row["model"])
            if loaded is None:
                raise MissingCheckpoint
            return loaded

        with np.load(jobs[0][1], allow_pickle=False) as z:
            has_rank = "forecast.placement_features" in z
        if has_rank:
            try:
                ranks = placement.evaluate(
                    options,
                    jobs,
                    rank.read_game,
                    judge,
                    model_factory=model,
                    display_results=False,
                )
                row["placement"] = ranks[name]
                _, sections["rank"] = capture(placement.display, ranks)
            except MissingCheckpoint:
                missing.append("일부 순위 확률 복원에 당시 모델 필요")
        else:
            sections["rank"] = "당시 모델에 행동별 순위 예측 기록 없음"
    if missing:
        print("  " + " · ".join(missing), flush=True)
    if not old or not missing or len(missing) <= len(old["missing"]):
        write_json(dest / "analysis.json", row)
    print(f"{step}회 {name}  통합 분석 저장  {dest}", flush=True)
    return not missing


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--step", type=int)
    parser.add_argument("--opponent")
    parser.add_argument(
        "--last",
        type=int,
        help="Last N matches per opponent (default all), or N arena saves with --grp-eval (default 3)",
    )
    parser.add_argument(
        "--device",
        choices=("cpu", "cuda"),
        help="Full backfill defaults to cuda. Use cpu for local verification.",
    )
    parser.add_argument(
        "--model",
        type=Path,
        help="Moved WU checkpoint, checked against the original hash",
    )
    parser.add_argument("--batch", type=int, default=128)
    parser.add_argument(
        "--gpus", type=int, default=1, help="Parallel GPU workers per match"
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--grp-eval",
        action="store_true",
        help="Compare GRPs on identical held-out scoreboards (CPU by default, latest 3 arena steps)",
    )
    parser.add_argument(
        "--baseline-step",
        type=int,
        help="Reference GRP at this training save for --grp-eval (default before the global upgrade)",
    )
    mode.add_argument(
        "--draw-gate",
        action="store_true",
        help="only compare WU choices with the Actor 34-draw gate on and off",
    )
    mode.add_argument(
        "--light",
        action="store_true",
        help="Only restore WU discard stats, offline unless --device is set",
    )
    parser.add_argument(
        "--refresh",
        action="store_true",
        help="Rebuild summaries from recorded and cached readings",
    )
    args = parser.parse_args(argv)
    if args.grp_eval:
        if args.gpus != 1 or args.model or args.refresh:
            parser.error("--grp-eval does not take --model, --refresh or multiple GPUs")
        args.device = args.device or "cpu"
    elif args.baseline_step is not None:
        parser.error("--baseline-step requires --grp-eval")
    elif not args.light:
        args.device = args.device or "cuda"
    if args.gpus > 1 and (args.light or args.draw_gate or args.device != "cuda"):
        parser.error("--gpus requires full CUDA backfill")
    if (
        min(args.batch, args.gpus) < 1
        or (args.last is not None and args.last < 1)
        or (args.model and not args.device)
    ):
        parser.error(
            "positive --last/--batch/--gpus required, --model requires --device"
        )
    try:
        completed, sources = analysis.completed(args.out)
        if args.grp_eval:
            from experiments import mahjong_wu_grp_eval

            torch.set_num_threads(1)
            return mahjong_wu_grp_eval.run(args, completed, sources, paired_jobs)
    except (ValueError, OSError, RuntimeError) as exc:
        parser.error(str(exc))
    # completed() is newest first across all opponents. The predictor display
    # groups by opponent instead, which can put a retired opponent first.
    games = []
    counts = Counter()
    for game in completed:
        name = game["opponent"]
        if (
            game["error"]
            or (args.step is not None and game["step"] != args.step)
            or (args.opponent and args.opponent != name)
            or (args.last and counts[name] >= args.last)
        ):
            continue
        games.append(game)
        counts[name] += 1
    if not games:
        parser.error("완료된 대결 기록 없음")
    torch.set_num_threads(1)
    checkpoint = Checkpoint(args)
    failures = 0
    pending = []
    task = (
        "쯔모 게이트 대조"
        if args.draw_gate
        else "WU 타패만"
        if args.light
        else "전체 분석"
    )
    print(
        f"대결 {len(games)}건  {task}  "
        f"최신 회차부터  {games[0]['step']}회 → {games[-1]['step']}회",
        flush=True,
    )
    if not args.light and not args.draw_gate:
        checkpoint.retain_grps(games)
    run = draw_gate if args.draw_gate else rebuild
    with wt_batch.feature_backend("cpu"):
        for game in games:
            key = game["step"], game["opponent"]
            try:
                dest = report.forecast_folder(args.out, game)
                dest.mkdir(parents=True, exist_ok=True)
                with lock(dest / "backfill.lock", wait=False):
                    if args.light:
                        restore_forecast(args, game, sources[key], checkpoint)
                    elif not run(args, game, sources[key], checkpoint):
                        pending.append(f"{key[1]}@{key[0]}")
            except (OSError, KeyError, ValueError, RuntimeError) as exc:
                print(f"{key[0]}회 {key[1]} 복원 실패  {exc}", flush=True)
                failures += 1
    if pending:
        print("일부 미계산  " + "  ".join(pending))
    if failures:
        raise SystemExit(f"복원 실패 {failures}건")


if __name__ == "__main__":
    main()
