"""Rebuild completed WU arena reports without touching the live arena or trainer."""

import argparse
from collections import Counter
from itertools import islice
from pathlib import Path

import torch

from experiments import mahjong_arena as arena
from experiments import mahjong_arena_forecast as forecast
from experiments import mahjong_wu_arena_report as report
from experiments import mahjong_wu_evaluation as evaluation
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

    def get(self, folder, digest):
        if not self.args.device:
            return None
        if self.digest == digest:
            return self.model
        from experiments.mahjong_mixed import load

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
            if path.is_file() and review.digest(path) == digest:
                print(f"당시 모델 확인  {path}  {self.args.device}", flush=True)
                self.model = self.digest = None
                if self.args.device == "cuda" and not torch.cuda.is_available():
                    raise RuntimeError("CUDA 장치가 없어 재추론할 수 없습니다")
                self.model = load(path).to(self.args.device)
                self.digest = digest
                return self.model
        print(f"당시 모델 없음  {digest[:12]}  패보와 저장값만 사용", flush=True)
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
def rebuild(args, game, source, checkpoint):
    step, name = game["step"], game["opponent"]
    dest = report.forecast_folder(args.out, game)
    dest.mkdir(parents=True, exist_ok=True)
    folder = args.out / "arena-progress" / f"{step:04}" / name
    archive = args.out / f"audit-{step:04}" / name
    cache = dest / "decisions"
    digest = source["result"]["A"]["sha256"]
    total = 2 * game["pairs"]
    print(f"{step}회 {name}  패보 {total}반장", flush=True)
    with lock(dest / "backfill.lock", wait=False):
        old = report.cached_forecast(args.out, game)
        if not args.refresh:
            if old and (not old["pending"] or not args.device):
                print(f"  저장된 복원 결과 사용  미계산 {old['pending']:,}타")
                return
            if any(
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


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--step", type=int)
    parser.add_argument("--opponent")
    parser.add_argument(
        "--last", type=int, default=1, help="Last N completed matches per opponent"
    )
    parser.add_argument(
        "--device",
        choices=("cpu", "cuda"),
        help="Infer missing predictions only when set",
    )
    parser.add_argument(
        "--model",
        type=Path,
        help="Moved WU checkpoint, checked against the original hash",
    )
    parser.add_argument("--batch", type=int, default=128)
    parser.add_argument(
        "--refresh",
        action="store_true",
        help="Rebuild summaries from recorded and cached readings",
    )
    args = parser.parse_args(argv)
    if min(args.last, args.batch) < 1 or (args.model and not args.device):
        parser.error("positive --last/--batch required, --model requires --device")
    pointer = review.latest(args.out)
    if not pointer:
        parser.error("저장된 WU 실행 없음")
    step = review.read(pointer)["step"]
    sources = {}
    status = evaluation.arena_status(
        args.out,
        review.read(args.out / "run.json"),
        step,
        details=True,
        sources=sources,
    )
    games = sorted(
        (
            g
            for g in status["results"]
            if (args.step is None or g["step"] == args.step)
            and (not args.opponent or args.opponent == g["opponent"])
        ),
        key=lambda g: g["step"],
    )
    groups = report.predictor_groups(games, args.last)
    if not groups:
        parser.error("완료된 대결 기록 없음")
    torch.set_num_threads(1)
    checkpoint = Checkpoint(args)
    failures = 0
    with wt_batch.feature_backend("cpu"):
        for group in groups:
            for game in group:
                key = game["step"], game["opponent"]
                try:
                    rebuild(args, game, sources[key], checkpoint)
                except (OSError, KeyError, ValueError, RuntimeError) as exc:
                    print(f"{key[0]}회 {key[1]} 복원 실패  {exc}", flush=True)
                    failures += 1
    if failures:
        raise SystemExit(f"복원 실패 {failures}건")


if __name__ == "__main__":
    main()
