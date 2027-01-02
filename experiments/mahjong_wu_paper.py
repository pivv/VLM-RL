"""Collect numerical WU paper evidence from committed logs without running games."""

import argparse
import gzip
import hashlib
import json
import sys
import time
from collections import Counter, defaultdict
from datetime import UTC, datetime
from itertools import groupby, pairwise
from math import ceil, sqrt
from pathlib import Path
from statistics import NormalDist, median

from experiments import mahjong_wu_analysis as analysis
from experiments import mahjong_wu_effect as effect
from experiments import mahjong_wu_prism as prism
from experiments import mahjong_wu_review as review
from experiments.mahjong_wu_evaluation import requested_pairs
from experiments.mahjong_wu_study import LOOKAHEAD, MASKS, opponent_hash
from experiments.mahjong_wu_trio import DEFAULT_RUNS, NAMES
from experiments.rollout_pool import lock
from experiments.run_storage import atomic, write_json

DEFAULT_SAVE = Path("runs/wu-paper")
VARIANTS = MASKS
PAIR_VARIANTS = (*VARIANTS, *LOOKAHEAD)
METRICS = ("tenpai", "wait_ready", "ron_ready", "win_points")
PREFIXES = (
    "riichi.",
    "south4.",
    "actor_yaku.",
    "branch_wall_",
    "prediction_prism.",
    "defense.",
    "decision_q.",
    "review.",
    "commitment.",
    "wait_switch.",
    "aux_",
    "kan.",
    "actions.",
    "offers.",
    "rare.",
    "west_",
    "draws.",
    "branch_kind.",
    "prism_kind.",
    "effect.",
    "prism_selected.",
    "prism_filtered.",
    "standing.",
    "prism_",
    "vrpo_",
    "yaku.",
    "yao9.",
    "rollin_",
)
FIELDS = {
    "iteration",
    "wu_phase",
    "wu_schedule_step",
    "ppo_epochs",
    "ppo_minibatch",
    "ppo_clip",
    "entropy_coef",
    "reward_source",
    "start",
    "matches",
    "rounds",
    "practice_rounds",
    "env_steps",
    "branch_steps",
    "branch_pairs",
    "branch_rollouts",
    "branch_extra_actions",
    "ppo_steps",
    "ppo_prism_pairs",
    "seat_rounds",
    "wins",
    "dealt_in",
    "draw_seats",
    "tenpai",
    "update_seconds",
    "collect_seconds",
    "rollout_seconds",
    "ppo_seconds",
    "replay_seconds",
    "grp_prepare_seconds",
    "prism_before_seconds",
    "prism_after_seconds",
    "ppo_update_seconds",
    "start_unix",
    "end_unix",
    "actor",
    "critic",
    "entropy",
    "approx_kl",
    "grad_norm",
    "lr",
    "critic_lr",
    "predictor_lr",
    "q_loss",
    "q_gap_loss",
    "q_policy_v_mse",
    "critic_mode",
    "normal_matches_seen",
    "value_explained_variance",
    "branch_loss",
    "metrics_incomplete",
    "branch_alt_better",
    "branch_ties",
    "predictor_update",
}


def encode(data):
    return json.dumps(
        data, ensure_ascii=False, sort_keys=True, allow_nan=False, separators=(",", ":")
    ).encode()


def sha(data):
    return hashlib.sha256(data).hexdigest()


def save(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    with atomic(path) as stream:
        stream.write(data)


class Archive:
    """Publish the pointer last. Old manifests and their shared objects are immutable."""

    def __init__(self, root):
        self.root = root
        self.refs = {}

    def put(self, key, value):
        raw = encode(value)
        digest = sha(raw)
        if key in self.refs and self.refs[key] != digest:
            raise ValueError(f"자료 키 중복  {key}")
        self.refs[key] = digest
        path = self.root / "data" / f"{digest}.json.gz"
        if not path.exists():
            save(path, gzip.compress(raw, compresslevel=3, mtime=0))

    def get(self, key):
        digest = self.refs[key]
        raw = gzip.decompress((self.root / "data" / f"{digest}.json.gz").read_bytes())
        if sha(raw) != digest:
            raise ValueError(f"수치 무결성 오류  {key}")
        return json.loads(raw)

    def publish(self, lines, stats):
        index = encode({"version": 1, "stats": stats, "files": self.refs})
        report = ("\n".join(lines) + "\n").encode()
        checksum = sha(index + b"\n" + report)
        latest = self.root / "latest.json"
        if latest.exists():
            last = review.read(latest)
            if last["sha256"] == checksum:
                return load_report(self.root, last["id"])[0]
        now = datetime.now(UTC).strftime("%Y%m%dT%H%M%S%fZ")
        key = f"{now}-{checksum}"
        base = self.root / "reports" / key
        save(base.with_suffix(".json.gz"), gzip.compress(index, mtime=0))
        save(base.with_suffix(".txt"), report)
        write_json(latest, {"id": key, "sha256": checksum})
        return report.decode()


def load_report(root, key):
    if key == "latest":
        latest = review.read(root / "latest.json")
        key = latest["id"]
        if not key.endswith("-" + latest["sha256"]):
            raise ValueError("최신 요약 참조 오류")
    if not key or Path(key).name != key:
        raise ValueError("저장 ID 확인 필요")
    base = root / "reports" / key
    report = base.with_suffix(".txt").read_bytes()
    index = gzip.decompress(base.with_suffix(".json.gz").read_bytes())
    if sha(index + b"\n" + report) != key.split("-")[-1]:
        raise ValueError(f"논문 요약 무결성 오류  {key}")
    return report.decode(), json.loads(index)


def verify(root):
    load_report(root, "latest")
    checked = set()
    reports = list((root / "reports").glob("*.txt"))
    if {
        p.name.removesuffix(".json.gz") for p in (root / "reports").glob("*.json.gz")
    } != {p.stem for p in reports}:
        raise ValueError("요약 또는 색인 누락")
    for path in reports:
        _, data = load_report(root, path.stem)
        for digest in set(data["files"].values()) - checked:
            raw = gzip.decompress((root / "data" / f"{digest}.json.gz").read_bytes())
            if sha(raw) != digest:
                raise ValueError(f"수치 무결성 오류  {digest}")
            checked.add(digest)
    print(f"검증 완료  요약 {len(reports)}건  수치 {len(checked)}건")


def lineage(info):
    parent = info.get("fork")
    while parent:
        yield parent
        parent = parent.get("parent")


def discover(roots, warnings):
    """Use recorded ancestry even when an intermediate directory has moved."""
    todo = list(roots)
    seen, missing = {}, set()
    while todo:
        out = todo.pop(0)
        if out.name in seen:
            if out.resolve() != seen[out.name][0].resolve() and out.is_dir():
                raise ValueError(f"실행 이름 중복  {out.name}")
            continue
        if not (out / "run.json").is_file() or not review.latest(out):
            missing.add(out.name)
            continue
        try:
            info = review.read(out / "run.json")
        except (OSError, ValueError) as exc:
            warnings.append(f"{out.name} run.json {exc}")
            continue
        seen[out.name] = out, info
        for f in lineage(info):
            if not f.get("source"):
                continue
            old = Path(f["source"])
            sibling = out.parent / old.name
            todo.append(sibling if (sibling / "run.json").exists() else old)
    return seen, sorted(missing - seen.keys())


def select(d, keys):
    return {k: d[k] for k in keys if k in d}


def compact(row):
    small = {
        k: v
        for k, v in row.items()
        if (k in FIELDS or k.startswith(PREFIXES) or k.endswith("_rank_nll"))
        and isinstance(v, (float, int, str))
    }
    small.update(
        select(
            row,
            ("learner_session", "grp_validation", "placement_source", "event_rates"),
        )
    )
    if scores := row.get("predictor_metrics"):
        small["predictor_metrics"] = no_histograms(scores)
    return small


def read_metric(line):
    return json.loads(line, parse_constant=lambda _: None)


def training(out, info, arc):
    pointer = review.read(review.latest(out))
    step = pointer["step"]
    log = out / "metrics.jsonl"
    if not log.is_file():
        log = out / "metrics.jsonl.gz"
    arch = {k: v for k, v in info.items() if k != "schedule"}
    arch["commit"] = select(pointer, ("step", "sha256"))
    if (out / "config.json").exists():
        arch["config"] = {
            k: v
            for k, v in review.read(out / "config.json").items()
            if isinstance(v, (int, float, bool, str)) and k != "out"
        }
    arc.put(f"{out.name}/run", arch)
    normal, rows, played = [], [], 0
    rounds, missing_rounds = 0, 0
    with review.open_log(log) as stream:
        for i in range(1, step + 1):
            line = stream.readline()
            if not line.endswith(b"\n") or (row := read_metric(line))["iteration"] != i:
                raise ValueError(f"{out.name} 확정 학습 기록 누락 {i}회")
            small = compact(row)
            if row["start"] == "normal":
                if row.get("matches") is None or played is None:
                    played = None
                else:
                    played += row["matches"]
                normal.append(small)
            # One completed non-branch hand per settlement, including drills.
            # practice_rounds is a subset of rounds and must never be added twice.
            hands = row.get("rounds")
            if hands is None and row["start"] != "normal":
                hands = row.get("practice_rounds")
            if hands is None or row.get("metrics_incomplete"):
                missing_rounds += 1
            else:
                rounds += hands
            small["rounds_recorded"] = rounds
            small["rounds_missing_updates"] = missing_rounds
            small["normal_total"] = played
            rows.append(small)
            arc.put(f"{out.name}/train/{i:04}", small)
    fork = info.get("fork") or {}
    own = [
        r
        for r in normal
        if r["iteration"] > fork.get("step", 0) and not r.get("metrics_incomplete")
    ]
    stats = {
        "step": step,
        "hand_limit": (info.get("sessions") or [{}])[-1].get("until_rounds"),
        "matches": played,
        "curriculum": curriculum(rows, fork.get("step", 0)),
        "rounds_recorded": rounds,
        "rounds_missing_updates": missing_rounds,
        "sha256": pointer.get("sha256"),
        "fork": fork,
        "incomplete": sum(bool(r.get("metrics_incomplete")) for r in rows),
        "own": review.totals(own),
        "budget": review.prism_metrics(own),
        "gpu_hours": gpu_hours(rows, fork.get("step", 0)),
    }
    return normal, own, stats


def curriculum(rows, parent):
    """Count only this run's own drills. Keep unknown supervision separate from zero."""
    drills = [r for r in rows if r["start"] != "normal" and r["iteration"] > parent]
    if not drills:
        return None
    known = [r for r in drills if not r.get("metrics_incomplete")]
    counts = Counter()
    for r in known:
        if "rounds" in r or "practice_rounds" in r:
            counts[r["start"]] += r.get("rounds", r.get("practice_rounds"))
    updates = [r["predictor_update"] for r in known if "predictor_update" in r]
    early = [r for r in rows if parent < r["iteration"] <= drills[-1]["iteration"]]
    normal = [r for r in early if r["start"] == "normal"]
    eligible = [r for r in normal if not r.get("metrics_incomplete") and "rounds" in r]
    missing = len(drills) - sum("rounds" in r or "practice_rounds" in r for r in known)
    regular = sum(r["rounds"] for r in eligible)
    return {
        "first": drills[0]["iteration"],
        "last": drills[-1]["iteration"],
        "normal_at_last": drills[-1]["normal_total"],
        "updates": len(drills),
        "rounds": sum(counts.values()),
        "tasks": dict(counts),
        "missing_rounds": missing,
        "early_normal_rounds": regular,
        "early_total_rounds": regular + sum(counts.values()),
        "early_missing": missing + len(normal) - len(eligible),
        "early_gpu_hours": gpu_hours(early, parent),
        "early_steps": {
            k: sum(r[k] for r in early)
            for k in ("env_steps", "ppo_steps", "branch_steps", "seat_rounds")
            if all(k in r and not r.get("metrics_incomplete") for r in early)
        },
        "predictor_updates": sum(updates),
        "recorded": len(updates),
        "gpu_hours": gpu_hours(drills, parent),
    }


def gpu_hours(rows, start):
    measured = [r for r in rows if r["iteration"] > start]
    if not measured or any(
        not r.get("update_seconds") or not (r.get("learner_session") or {}).get("gpus")
        for r in measured
    ):
        return None
    return (
        sum(len(r["learner_session"]["gpus"]) * r["update_seconds"] for r in measured)
        / 3600
    )


def recovery(rows, step, end, width=3, *, task="wait_ready"):
    """A single pre/post window on the inherited timeline, ending before the next fork."""
    before = [r for r in rows if r["iteration"] <= step][-5:]
    after = [r for r in rows if step < r["iteration"] <= end]
    result = {"parent_step": step, "through": end}

    def metric(row):
        if not row.get("metrics_incomplete"):
            return row.get("predictor_metrics", {}).get(task, {}).get("auc")

    base = list(map(metric, before))
    values = list(map(metric, after))
    if (
        len(base) < 5
        or len(values) < width
        or None in base + values[:width]
        or any(r.get("matches") is None for r in after[:width])
    ):
        return dict(result, status="표본 부족")
    target, first = median(base), median(values[:width])
    result.update(
        before=target,
        first=first,
        before_start=before[0]["iteration"],
        first_end=after[width - 1]["iteration"],
        observed=len(after),
    )
    if first >= target:
        return dict(result, status="초기 하락 미관측")
    for i in range(width + 1, len(values) + 1):
        if values[i - 1] is None or after[i - 1].get("matches") is None:
            return dict(result, status="기록 공백")
        if median(values[i - width : i]) >= target:
            return dict(
                result,
                status="기준 도달",
                updates=i,
                step=after[i - 1]["iteration"],
                matches=sum(r["matches"] for r in after[:i]),
            )
    return dict(result, status="관측 내 미도달")


def protocol(row):
    return (
        prism.profile(row),
        row.get("prism_effect_version"),
        row.get("prism_effect_declare_first"),
    )


def efficiencies(rows):
    # Apply the monitor's definition to the most recent stable sampling period.
    if not rows:
        return {}
    last = protocol(rows[-1])
    by_slot = defaultdict(Counter)
    gain_deltas = []
    start = None
    for row in reversed(rows):
        if protocol(row) != last:
            break
        start = row["iteration"]
        if row.get("prism_effect_version") != effect.VERSION:
            break
        update = defaultdict(Counter)
        for name in row:
            if name.startswith("branch_kind."):
                kind = name.removeprefix("branch_kind.")
                update[prism.slot(kind)].update(effect._measured(row, [kind]))
        for slot, counts in update.items():
            by_slot[slot].update(counts)
        q, base = (effect._efficiency(update[k], "gain") for k in ("Q대조", "기본"))
        if q is not None and base is not None:
            gain_deltas.append(q - base)
    return {
        "start": start,
        "end": rows[-1]["iteration"],
        "q_minus_base_gain_median": median(gain_deltas) if gain_deltas else None,
        "paired_updates": len(gain_deltas),
        "slots": {
            slot: {
                **counts,
                "gain_rate": counts["gain"] / counts["actor"]
                if counts["actor"] and not counts["partial"]
                else None,
                "gain_per_million": effect._efficiency(counts, "gain"),
                "net_per_million": effect._efficiency(counts, "net"),
            }
            for slot, counts in by_slot.items()
        },
    }


def action_comparisons(rows):
    """Use only disjoint per-kind counts, excluding the decision_q totals."""
    by_slot = defaultdict(Counter)
    for row in rows:
        for key, value in row.items():
            if not key.startswith("decision_q."):
                continue
            kind, sep, field = key.removeprefix("decision_q.").partition(".")
            if sep and (slot := prism.slot(kind)) in ("기본", "Q대조"):
                by_slot[slot][field] += value
    return {
        slot: dict(c, margin=c["margin_sum"] / c["measured"] if c["measured"] else None)
        for slot, c in by_slot.items()
        if c["roots"]
    }


def q_history(rows, mode):
    """Separate actual Critic mode from how PRISM selects Q comparisons."""

    def key(row):
        if row.get("metrics_incomplete"):
            return None
        session = row.get("learner_session") or {}
        critic = row.get("critic_mode") or session.get("critic_mode")
        if not critic and ("vrpo_own_mse" in row or "vrpo_other_mse" in row):
            critic = "vrpo"
        return critic or mode, protocol(row)

    periods = []
    for settings, group in groupby(rows, key):
        if settings is None:
            continue
        block = list(group)
        critic, (profile, version, declare) = settings
        values = efficiencies(block)
        metrics = {}
        for field in (
            "vrpo_own_mse",
            "vrpo_other_mse",
            "q_policy_v_mse",
            "q_loss",
            "q_gap_loss",
            "value_explained_variance",
        ):
            samples = [r[field] for r in block if field in r]
            if samples:
                metrics[field] = {"n": len(samples), "median": median(samples)}
        roots = [
            sum(v for k, v in r.items() if k.startswith("branch_kind.vrpo_"))
            for r in block
            if any(k.startswith("branch_kind.") for k in r)
        ]
        periods.append(
            {
                "first": block[0]["iteration"],
                "last": block[-1]["iteration"],
                "updates": len(block),
                "matches": sum(r["matches"] for r in block)
                if all("matches" in r for r in block)
                else None,
                "critic": critic,
                "layout": profile[4],
                "profile": prism.summary(profile),
                "version": version,
                "declare_first": declare,
                "metrics": metrics,
                "decision_q": action_comparisons(block),
                "slots": select(values["slots"], ("Q대조", "기본")),
                "paired_updates": values["paired_updates"],
                "gain_delta": values["q_minus_base_gain_median"],
                "q_points": sum(roots) if len(roots) == len(block) else None,
            }
        )
    return periods


def ankan_keep(row):
    session = row.get("learner_session") or {}
    if session.get("riichi_ankan_prism") or "riichi.ankan.matches" in row:
        return session.get("prism_keep", {}).get("riichi_ankan", 1)


def ankan_start(out, rows):
    # Model-only snapshots cannot reproduce Adam, GRP, or the collector RNG.
    for row in rows:
        if not ankan_keep(row):
            continue
        step = row["iteration"] - 1
        manifest = out / f"commit-{step:04}.json"
        info = {"first": step + 1, "prior": step, "file_status": "원본 미확인"}
        if manifest.is_file():
            pointer = review.read(manifest)
            file = pointer.get("file")
            if (
                pointer["step"] == step
                and file == f"recovery-{step:04}.pt"
                and (out / file).is_file()
            ):
                info.update(
                    file_status="복구 파일 있음"
                    if review.digest(out / file) == pointer["sha256"]
                    else "해시 불일치",
                    sha256=pointer["sha256"],
                )
        return info


def ankan_periods(rows):
    # Availability of the diagnostic, eligibility and retention are different.
    def status(row):
        if row.get("metrics_incomplete") or "riichi.ankan.offers" not in row:
            return "미기록"
        if (keep := ankan_keep(row)) is None:
            return "전용 기록 전"
        return f"유지 {keep:.1%}"

    periods = []
    for label, group in groupby(rows, status):
        block = list(group)
        if label == "미기록":
            continue
        counts = Counter()
        for r in block:
            counts.update(
                {
                    k: v
                    for k, v in r.items()
                    if k.startswith(
                        (
                            "riichi.ankan.",
                            "branch_kind.riichi_ankan",
                            "prism_kind.riichi_ankan.",
                            "prism_selected.riichi_ankan",
                            "prism_filtered.riichi_ankan",
                        )
                    )
                    or k in ("matches", "branch_steps")
                }
            )
        periods.append(
            {
                "label": label,
                "start": block[0]["iteration"],
                "end": block[-1]["iteration"],
                "counts": dict(counts),
            }
        )
    return periods


def ankan_change(rows, start):
    """Choices in the first active rollout predate its optimizer step."""
    if not start:
        return None
    i = next(j for j, r in enumerate(rows) if r["iteration"] == start["first"])
    keep = ankan_keep(rows[i])

    def measured(r):
        return (
            not r.get("metrics_incomplete")
            and r.get("riichi.ankan.offers", 0) > 0
            and 0 <= r.get("riichi.ankan.taken", 0) <= r["riichi.ankan.offers"]
        )

    def window(block):
        n = sum(r["riichi.ankan.offers"] for r in block)
        k = sum(r.get("riichi.ankan.taken", 0) for r in block)
        rates = [
            r.get("riichi.ankan.taken", 0) / r["riichi.ankan.offers"] for r in block
        ]
        return {
            "start": block[0]["iteration"],
            "end": block[-1]["iteration"],
            "updates": len(block),
            "offers": n,
            "taken": k,
            "rate": k / n,
            "range": [min(rates), max(rates)],
            "seconds": sum(r["update_seconds"] for r in block)
            if all("update_seconds" in r for r in block)
            else None,
            "matches": sum(r["matches"] for r in block)
            if all("matches" in r for r in block)
            else None,
        }

    result = {"first": start["first"], "keep": keep, "windows": {}}
    if not measured(rows[i]):
        return dict(result, status="첫 기록 공백")
    result["activation"] = window([rows[i]])
    before = rows[max(0, i - 5) : i]
    if len(before) < 5 or not all(
        measured(r) and ankan_keep(r) == ankan_keep(before[-1]) for r in before
    ):
        return dict(result, status="직전 5갱신 부족")
    base = result["before"] = window(before)
    after = []
    result["status"] = "관측 종료"
    for r in rows[i + 1 :]:
        if not measured(r) or ankan_keep(r) != keep:
            result["status"] = "기록 공백 또는 설정 변경"
            break
        after.append(r)
        if len(after) in (1, 3, 5, 10, 20):
            period = window(after)
            period["delta_pp"] = (period["rate"] - base["rate"]) * 100
            result["windows"][str(len(after))] = period
        # An exploratory time-to-change measure, not a sequential hypothesis test.
        if len(after) >= 3 and "sustained" not in result:
            latest = window(after[-3:])
            if latest["range"][1] <= base["rate"] - 0.10 + 1e-12:
                result["sustained"] = dict(latest, through=window(after))
    result["observed"] = len(after)
    return result


def recent(rows, last):
    rows = rows[-last:]
    keys = (
        "kan.",
        "riichi.ankan.",
        "branch_kind.riichi_ankan",
        "prism_kind.riichi_ankan.",
    )
    c = Counter()
    for row in rows:
        c.update({k: v for k, v in row.items() if k.startswith(keys)})
    return {
        "steps": [r["iteration"] for r in rows],
        "kan_updates": sum("kan.hands" in r for r in rows),
        "ankan_updates": sum("riichi.ankan.offers" in r for r in rows),
        "counts": dict(c),
        "efficiency": efficiencies(rows),
        "play": review.totals(rows),
        "prism": review.prism_metrics(rows),
    }


def no_histograms(value):
    if isinstance(value, dict):
        return {
            k: no_histograms(v)
            for k, v in value.items()
            if k not in ("histogram", "sections", "moves", "walls")
        }
    if isinstance(value, list):
        return [no_histograms(v) for v in value]
    return value


def arena(out, step, arc):
    """Match each cached analysis to the exact journal entry, including retries."""
    games = {}
    log = out / "arena.jsonl"
    if log.exists():
        with log.open("rb") as stream:
            for line in stream:
                if not line.endswith(b"\n"):
                    break
                row = json.loads(line)
                if row.get("type") != "arena" or not 0 < row["step"] <= step:
                    continue
                if row["result"].get("pairs"):
                    games[row["step"], row["opponent"]] = (row, sha(line))
    history, cache = [], {}
    for (i, name), (row, key) in sorted(games.items()):
        label = f"{out.name}/arena/{i:04}/{name}"
        game = {"step": i, "opponent": name, "forecast_key": key}
        data = select(
            row, ("matches", "result", "config", "paired", "excluded", "timing")
        )
        data.update(game)
        data["play"] = {
            k: select(
                v,
                (
                    "hands",
                    "riichi_hands",
                    "open_hands",
                    "actions.riichi",
                    "offers.riichi",
                ),
            )
            for k, v in row.get("behavior", {}).items()
        }
        arc.put(label, data)
        forecast = analysis.report.cached_forecast(out, game)
        if forecast:
            arc.put(label + "/forecast", no_histograms(forecast))
        audit = analysis.cached(out, game)
        draw = analysis.cached(out, game, draw=True)
        if audit:
            evidence = select(
                audit,
                (
                    "version",
                    "source",
                    "model",
                    "oracle",
                    "pairs",
                    "missing",
                    "placement",
                    "public",
                    "wait_metrics",
                    "grp",
                    "grp_audit",
                    "grp_source",
                    "riichi",
                    "extensions",
                    "endgame",
                ),
            )
            evidence["audit"] = select(
                audit.get("audit") or {},
                (
                    "defense",
                    "profiles",
                    "matched",
                    "forecast_scores",
                    "group",
                    "target",
                ),
            )
            arc.put(label + "/audit", no_histograms(evidence))
            if name == "epsilon" and (audit.get("public") or {}).get("inputs"):
                cache["inputs"] = audit
        if draw:
            arc.put(label + "/draw", draw)
            if name == "epsilon" and (draw.get("draw") or {}).get("전체", {}).get("n"):
                cache["draw"] = draw
        history.append(
            {
                "step": i,
                "matches": row["matches"],
                "opponent": name,
                "pairs": row["result"]["pairs"],
                "gap": row["result"].get("rank_gap"),
                "audit": bool(audit),
                "draw": bool(draw),
            }
        )
    return games, history, cache


def record_ankan(table, row, counts, focal, solo):
    # Match the exact binary decision used by PRISM's riichi_ankan slot.
    if (
        row["forced"]
        or len(table.choices) != 2
        or table.choices[0].kind != "pass"
        or table.choices[1].kind != "ankan"
    ):
        return
    seat = row["seat"]
    if not table.observation.seats[seat].reached:
        return
    side = "wu" if (seat == focal) == solo else "rival"
    counts[side + "_offers"] += 1
    counts[side + "_taken"] += int(table.choices[row["index"]].kind == "ankan")


def replay_ankan(out, game, key, arc):
    """Replay only verified complete seed pairs. Never run policy inference."""
    i, name = game["step"], review.name(game["opponent"])
    ref = f"{out.name}/arena/{i:04}/{name}/ankan"
    cache = arc.root / "ankan" / f"{key}.json"
    if cache.is_file():
        evidence = review.read(cache)
        if (
            evidence.get("source") != key
            or evidence.get("pairs") != game["result"]["pairs"]
        ):
            raise ValueError("안깡 캐시 원본 불일치")
    else:
        from experiments import mahjong_arena as engine

        cfg = game["config"]
        folder = out / "arena-progress" / f"{i:04}" / name
        if (
            cfg.get("candidate", "ppo") != "ppo"
            or cfg.get("rules") != "tenhou"
            or cfg.get("game_type") != 169
            or cfg.get("checkpoint") != game["result"]["A"]["sha256"]
            or review.read(folder / "config.json") != cfg
            or review.read(folder / "paired.json")["seeds"] != game["paired"]["seeds"]
        ):
            raise ValueError("안깡 대결 원본 불일치")
        bot = review.name(cfg["opponent"])
        if bot == "ppo":
            raise ValueError("안깡 상대 이름 불일치")
        pairs = paired(game)
        print(
            f"안깡 재생 {out.name} {name}@{i} {len(pairs)}쌍",
            file=sys.stderr,
            flush=True,
        )
        samples = []
        total = Counter()
        for item in game["paired"]["seeds"]:
            seed = item["seed"]
            matches = []
            counts = Counter()
            for side in ("ppo", bot):
                data = review.read(folder / f"{seed}-{side}.json")

                def inspect(
                    table, row, counts=counts, focal=item["focal"], solo=side == "ppo"
                ):
                    record_ankan(table, row, counts, focal, solo)

                replayed = engine.simulate(
                    (), seed, item["focal"], data, None, inspect_move=inspect
                )
                matches.append(replayed["match"])
            if engine.pair_row(*matches) != item:
                raise ValueError(f"안깡 정산 불일치 {seed}")
            total.update(counts)
            if counts:
                samples.append({"seed": seed, **counts})
        evidence = {
            "source": key,
            "pairs": len(pairs),
            "counts": dict(total),
            "observed": samples,
        }
        cache.parent.mkdir(exist_ok=True, parents=True)
        write_json(cache, evidence)
    arc.put(ref, evidence)
    return evidence["counts"]


def arena_comparisons(out, games, arc, parent, depth, warnings):
    history = []
    scanned = Counter()
    for (i, name), (game, key) in sorted(games.items(), reverse=True):
        if i <= parent or name not in (
            "epsilon",
            "mahjax",
            "miai-c",
            "placement",
            "previous",
            "wh",
            "wt",
        ):
            continue
        scanned[name] += 1
        row = {
            "step": i,
            "opponent": name,
            "pairs": game["result"]["pairs"],
            "gap": game["result"].get("rank_gap"),
            "ci": game["result"].get("rank_gap_95"),
        }
        if scanned[name] <= depth or (arc.root / "ankan" / f"{key}.json").is_file():
            try:
                row["ankan"] = replay_ankan(out, game, key, arc)
            except (
                OSError,
                IndexError,
                ValueError,
                KeyError,
                TypeError,
                ImportError,
                AssertionError,
                RuntimeError,
            ) as error:
                warnings.append(f"{out.name} {name}@{i} 안깡 제외 {error}")
        if scanned[name] == 1 or "ankan" in row:
            history.append(row)
    return history


def paired(data):
    seeds = data["paired"]["seeds"]
    result = data["result"]
    if len(seeds) != result["pairs"]:
        raise ValueError("대결 쌍 수 불일치")
    values = {}
    first = data["config"]["start"]
    end = first + requested_pairs(result)
    for r in seeds:
        a, b = r["ranks"]
        seat, seed = r["focal"], r["seed"]
        if (
            seed in values
            or not first <= seed < end
            or seat != (seed - first) % 4
            or seat not in range(4)
            or a not in range(1, 5)
            or b not in range(1, 5)
        ):
            raise ValueError("중복 시드 또는 잘못된 순위·좌석")
        values[seed] = (seat, (a - b) / 2)
    return values


def precision(hist, pairs):
    """Normal approximation for a future two-sided paired rank-gap test."""
    n = sum(hist)
    if len(hist) != 7 or n < 2 or min(hist) < 0 or pairs < 2:
        return None
    gaps = [i / 2 for i in range(-3, 4)]
    mean = sum(c * x for c, x in zip(hist, gaps, strict=True)) / n
    sd = sqrt(
        sum(c * (x - mean) ** 2 for c, x in zip(hist, gaps, strict=True)) / (n - 1)
    )
    if not sd:
        return None
    z = NormalDist().inv_cdf
    scale = (z(0.975) + z(0.8)) * sd
    return {
        "pilot_pairs": n,
        "sd": sd,
        "pairs": pairs,
        "half_width": z(0.975) * sd / sqrt(pairs),
        "mde80": scale / sqrt(pairs),
        "required": {str(g): ceil((scale / g) ** 2) for g in (0.05, 0.1)},
    }


def duel_precision(data):
    hist = [0] * 7
    for _, gap in paired(data).values():
        hist[3 + int(2 * gap)] += 1
    return precision(hist, sum(hist))


def pilot_precision(stats, arc):
    for stage in reversed(stats["trio"]):
        count = stage["matches"]
        for row in arc.get(f"trio/{count}"):
            hist = row.get("gap_histogram")
            if (
                (row["a"], row["b"]) == ("prob", "latent")
                and hist
                and sum(hist) == row["pairs"]
            ) and (plan := precision(hist, 1024)):
                return dict(plan, matches=count)


def contrast(left, right, *, opponent="epsilon"):
    import numpy as np

    if left["matches"] != right["matches"] or not left["matches"]:
        raise ValueError("일반 반장 불일치")
    for row in (left, right):
        if (
            row["config"].get("opponent") != opponent
            or row["config"].get("game_type") != 169
            or row["config"].get("rules") != "tenhou"
            or row["config"].get("start") is None
        ):
            raise ValueError("상대 또는 규칙 확인 필요")
    for k in ("rules", "game_type", "start", "opponent"):
        if left["config"].get(k) != right["config"].get(k):
            raise ValueError("평가 설정 불일치")
    if left["result"]["B"].get("sha256") != right["result"]["B"].get("sha256"):
        raise ValueError("상대 해시 불일치")
    a, b = map(paired, (left, right))
    shared = sorted(a.keys() & b.keys())
    if not shared or any(a[s][0] != b[s][0] for s in shared):
        raise ValueError("공통 시드 없음 또는 지정 좌석 불일치")
    gaps = [[side[s][1] for s in shared] for side in (a, b)]
    x = np.subtract(*gaps)
    per_model = []
    for row, values in zip((left, right), gaps, strict=True):
        frequencies = Counter()
        for pair in row["paired"]["seeds"]:
            if pair["seed"] in a and pair["seed"] in b:
                first, other = pair["ranks"]
                frequencies[first] += 1
                frequencies[other] -= 1
        n = len(shared)
        rank_rates = [(n + frequencies[k]) / (4 * n) for k in range(1, 5)]
        per_model.append(
            {
                "gap": sum(values) / n,
                "rank": 2.5 + sum(values) / (2 * n),
                "rates": rank_rates,
                "dan": sum(
                    w * p for w, p in zip((90, 45, 0, -135), rank_rates, strict=True)
                ),
                "requested": requested_pairs(row["result"]),
                "sha256": row["result"]["A"].get("sha256"),
            }
        )
    ci = None
    if len(x) > 1:
        # Sampling the discrete histogram preserves the paired per-seed difference.
        values, counts = np.unique(x, return_counts=True)
        draws = np.random.default_rng(1222).multinomial(
            len(x), counts / len(x), size=5000
        )
        ci = np.quantile(draws @ values / len(x), [0.025, 0.975]).tolist()
    return {
        "matches": left["matches"],
        "steps": [left["step"], right["step"]],
        "valid": [len(a), len(b)],
        "models": per_model,
        "common": len(x),
        "delta": float(x.mean()),
        "ci": ci,
        "opponent_hash": left["result"]["B"].get("sha256"),
    }


def comparisons(models):
    if "prob" not in models or "latent" not in models:
        return {"waiting": "prob·latent 자료 대기"}
    left, right = models["prob"], models["latent"]
    origin = left["fork"].get("sha256")
    if (
        not origin
        or origin != right["fork"].get("sha256")
        or left["fork"].get("step") != right["fork"].get("step")
    ):
        return {"waiting": "공통 부모 해시 미확인"}
    common = left["epsilon"].keys() & right["epsilon"].keys()
    if not common:
        return {"waiting": "공통 Epsilon 대결 대기"}
    count = max(common)
    try:
        stats = contrast(left["epsilon"][count], right["epsilon"][count])
    except (TypeError, ValueError, KeyError) as exc:
        return {"waiting": str(exc)}
    stats["final"] = left["goal"] == right["goal"] == count
    return stats


def audits(out, arc):
    grp, masks = [], []
    paths = sorted((out / "grp-eval").glob("*.json"))
    if not paths and (out / "grp-eval.json").is_file():
        paths.append(out / "grp-eval.json")
    for path in paths:
        data = review.read(path)
        arc.put(f"{out.name}/grp/{path.stem}", data)
        sample = data["samples"].get("아레나", {})
        grp.append(
            {
                "step": data["step"],
                "matches": sample.get("matches"),
                "rmse": sample.get("scores", {}).get("현역", {}).get("rmse"),
            }
        )
    for path in sorted((out / "pair-audit").glob("*/*/*.json")):
        data = review.read(path)
        cfg = data["config"]
        if not data.get("summary") or len(data["rows"]) != data["summary"]["pairs"]:
            raise ValueError(f"입력 대조 표본 수 오류  {path}")
        # Keep sufficient statistics per seed for paired intervals and cross-mask checks.
        arc.put(f"{out.name}/{path.relative_to(out)}", data)
        if cfg.get("opponent") == "self" and cfg.get("variant") in PAIR_VARIANTS:
            if any(
                (r["seed"], r["seat"]) != (cfg["start"] + i, i % 4)
                for i, r in enumerate(data["rows"])
            ):
                raise ValueError(f"입력 대조 시드·좌석 오류  {path}")
            masks.append(data)
    return grp, masks


def trio(folder, arc):
    """Read the published three-way aggregate, never the open cycle's partial files."""
    path = folder / "summary.json"
    if not path.exists():
        return []
    grouped = defaultdict(list)
    for row in review.read(path).get("results", []):
        grouped[row["matches"]].append(row)
    results = []
    for count, rows in sorted(grouped.items()):
        pairs = {(r["a"], r["b"]) for r in rows}
        if (
            len({r.get("cycles") for r in rows}) != 1
            or len(rows) != 3
            or pairs
            != {
                ("prob", "latent"),
                ("prob", "hybrid"),
                ("latent", "hybrid"),
            }
        ):
            continue
        sums = Counter()
        for r in rows:
            for side in ("a", "b"):
                sums[r[side]] += r[side.upper()]["avg_rank"] / 2
        results.append(
            {
                "matches": count,
                "ranks": dict(sums),
                "games": 2 * sum(r["pairs"] for r in rows),
            }
        )
        arc.put(f"trio/{count}", rows)
    return results


def fmt(x, spec=".3f"):
    return format(x, spec) if x is not None else "-"


def interval(ci):
    return f"[{ci[0]:+.3f},{ci[1]:+.3f}]" if ci else "CI 대기"


def ratio(n, d):
    return f"{n}/{d}" if d and n is not None else "-"


def transition(out, info, rows, step):
    # A changed auxiliary weight alone is insufficient evidence of a conversion.
    child = out.name
    for parent in lineage(info):
        source = Path(parent.get("source") or "").name
        if (
            child.endswith("interaction")
            and source.endswith("placement")
            and info.get("public_interaction") is not False
        ):
            start = parent["step"]
            tasks = {k: recovery(rows, start, step, task=k) for k in METRICS[:3]}
            stat = dict(tasks["wait_ready"], tasks=tasks)
            stat.update(source=source, child=child, origin=parent.get("sha256"))
            return stat
        child, step = source, parent["step"]


def training_events(out, info, normal, stats):
    parent = stats["fork"].get("step", 0)
    rows = [r for r in normal if r["iteration"] > parent]
    mode = info.get("critic_mode") or info.get("config", {}).get("critic_mode")
    stats.update(
        q_history=q_history(rows, mode),
        ankan_change=ankan_change(rows, stats["ankan_start"]),
        recovery=transition(out, info, normal, stats["step"]),
    )


def collect_run(out, info, arc, last, depth, warnings):
    normal, own, stats = training(out, info, arc)
    step = stats["step"]
    games, history, cache = arena(out, step, arc)
    group, masks = audits(out, arc)
    stats.update(
        history=history,
        grp=group,
        recent=recent(own, last),
        ankan_start=ankan_start(
            out, [r for r in normal if r["iteration"] > stats["fork"].get("step", 0)]
        ),
        ankan=ankan_periods(
            [r for r in normal if r["iteration"] > stats["fork"].get("step", 0)]
        ),
        goal=(info.get("goals") or {}).get("matches", info.get("wu_matches")),
    )
    training_events(out, arc.get(f"{out.name}/run"), normal, stats)
    parent = stats["fork"].get("step", 0)
    stats["opponents"] = arena_comparisons(out, games, arc, parent, depth, warnings)
    epsilon = {
        data["matches"]: data
        for (i, name), (data, _) in games.items()
        if name == "epsilon" and i > parent and data.get("matches")
    }
    draw = cache.get("draw")
    if draw and draw["step"] > parent:
        stats["draw"] = select(draw, ("step", "model", "pairs", "source", "draw"))
    inputs = cache.get("inputs")
    if inputs and inputs["step"] > parent:
        stats["inputs"] = {
            "step": inputs["step"],
            "overall": {
                k: v.get("전체", {}) for k, v in inputs["public"]["inputs"].items()
            },
        }
    if own:
        p = own[-1].get("predictor_metrics", {})
        stats["latest"] = {"step": own[-1]["iteration"], "metrics": select(p, METRICS)}
    return stats, epsilon, masks


def mask_contrasts(rows, variants=VARIANTS):
    """Resample common seeds jointly for contrasts of the three ablations."""
    import numpy as np

    if any(not rows.get(k) for k in variants):
        return None
    n = min(len(rows[k]) for k in variants)
    effects = []
    mismatch = 0
    for group in zip(*(rows[k] for k in variants)):
        if any("on" not in r or "off" not in r for r in group):
            return None
        if len({(r["seed"], r["seat"]) for r in group}) != 1:
            raise ValueError("입력 대조 간 시드·좌석 불일치")
        mismatch += int(any(r["on"] != group[0]["on"] for r in group[1:]))
        p, l, b = (r["off"]["rank"] - r["on"]["rank"] for r in group)
        effects.append((p - l, b - p, b - l, b - p - l))
    result = {"common": n, "normal_mismatch": mismatch}
    first, second, both = variants
    for key, vector in zip(
        (
            f"{first}_minus_{second}",
            f"{both}_minus_{first}",
            f"{both}_minus_{second}",
            "interaction",
        ),
        zip(*effects, strict=True),
        strict=True,
    ):
        vals, counts = np.unique(vector, return_counts=True)
        ci = None
        if n > 1:
            draws = np.random.default_rng(1222).multinomial(n, counts / n, size=2000)
            ci = np.quantile(draws @ vals / n, [0.025, 0.975]).tolist()
        result[key] = {"delta": float(np.mean(vector)), "ci": ci}
    return result


def mask_summary(masks):
    grouped = defaultdict(dict)
    for m in masks:
        c = m["config"]
        key = c["step"], c["sha256"], c["start"], c["device"]
        grouped[key][c["variant"]] = m
    if not grouped:
        return None
    key = max(grouped)
    conditions = grouped[key]
    rows = {k: v["rows"] for k, v in conditions.items()}
    return {
        "step": key[0],
        "sha256": key[1],
        "start": key[2],
        "device": key[3],
        "groups": {k: v["summary"] for k, v in conditions.items()},
        "contrasts": mask_contrasts(rows),
        "lookahead_contrasts": mask_contrasts(rows, LOOKAHEAD),
    }


def early_duel(folder, runs, arc, warnings):
    if not (folder / "comparison.json").exists():
        return None
    try:
        result = review.read(folder / "comparison.json")
        data = {
            k: review.read(folder / f"{k}.json")
            for k in ("config", "paired", "excluded", "behavior")
        }
        counts = []
        targets = set()
        for arm, side, key in (
            ("spiral", "A", "checkpoint"),
            ("none", "B", "previous"),
        ):
            name = "wu-ftt-192-early-" + arm
            run = runs[name]
            model = (
                Path("runs") / name / "review" / f"{name}-{run['step']:04}" / "model.pt"
            )
            target = run["hand_limit"]
            if (
                not target
                or run["rounds_missing_updates"]
                or run["rounds_recorded"] < target
                or review.digest(model) != result[side]["sha256"]
                or data["config"][key] != result[side]["sha256"]
            ):
                raise ValueError(f"국수·저장본 확인 필요 {arm}")
            targets.add(target)
            counts.append(run["rounds_recorded"])
        if len(targets) != 1 or data["config"].get("opponent") != "past":
            raise ValueError("국수 목표 또는 상대 불일치")
        plan = duel_precision(dict(data, result=result))
        arc.put("early/duel", dict(data, result=result))
        return {
            "rounds": counts,
            "pairs": result["pairs"],
            "gap": result["rank_gap"],
            "ci": result.get("rank_gap_95"),
            "precision": plan,
        }
    except (OSError, KeyError, ValueError, TypeError) as exc:
        warnings.append(f"초기 대결 확인 필요 {exc}")
        return None


def studies(folder, arc, warnings):
    """Keep independent matched experiments separate from training-time arenas."""
    items = []
    for path in sorted(folder.glob("*/plan.json")):
        tag = path.parent.name
        try:
            plan = review.read(path)
            key = f"study/{tag}"
            arc.put(key + "/plan", plan)
            report = {"tag": tag, "matches": plan["matches"], "gaps": {}, "masks": {}}
            opponent = "web" if "web" in plan else "epsilon"
            report["opponent"] = opponent
            games = {}
            for name in (*NAMES, *("no-" + v for v in PAIR_VARIANTS)):
                target = path.with_name(name + ".json")
                if not target.is_file():
                    continue
                run = review.read(target)
                data = run["data"]
                if name in NAMES:
                    if (
                        data["result"]["A"]["sha256"] != plan["models"][name]["sha256"]
                        or data["config"]["opponent"] != opponent
                        or data["result"]["B"]["sha256"] != opponent_hash(plan)
                        or data["config"]["start"] != plan["start"]
                        or data["matches"] != plan["matches"]
                        or data["step"] != plan["models"][name]["step"]
                        or requested_pairs(data["result"]) != run["pairs"]
                    ):
                        raise ValueError(f"저장본 또는 표본 수 불일치 {name}")
                    games[name] = data
                    report["gaps"][name] = select(
                        data["result"],
                        ("pairs", "rank_gap", "rank_gap_95", "excluded_pairs"),
                    )
                else:
                    report["masks"][name[3:]] = select(
                        data, ("pairs", "rank", "unexpected")
                    )
                arc.put(key + "/" + name, run)
            if (
                "prob" in games
                and "latent" in games
                and requested_pairs(games["prob"]["result"])
                == requested_pairs(games["latent"]["result"])
            ):
                report["contrast"] = contrast(
                    games["prob"], games["latent"], opponent=opponent
                )
            items.append(report)
        except (OSError, KeyError, ValueError, TypeError) as exc:
            warnings.append(f"별도 대결 {tag} 확인 필요 {exc}")
    return items


def paste(stats):
    runs = stats["runs"]
    lines = [
        f"WU 논문 수치  최근 일반 최대 {stats['last']}갱신  - 미측정",
        "모델  저장/누적반장  화료/방총  리치후안깡/기회  다중깡/국  포착/기회국",
    ]
    for run in stats["focus"]:
        s = runs[run]
        c, p = s["recent"]["counts"], s["recent"]["play"]
        lines.append(
            f"{run.removeprefix('wu-ftt-192-')}  {s['step']}/{fmt(s['matches'], ',')}  "
            f"{fmt(p['win_rate'], '.1%')}/{fmt(p['deal_in_rate'], '.1%')}  "
            f"{ratio(c.get('riichi.ankan.taken', 0), c.get('riichi.ankan.offers'))}  "
            f"{ratio(c.get('kan.multi.hands', 0), c.get('kan.hands'))}  "
            f"{ratio(c.get('kan.multi.covered', 0), c.get('kan.multi.eligible'))}"
        )
    for name, s in runs.items():
        if target := s.get("hand_limit"):
            actual = s["rounds_recorded"]
            lines.append(
                f"원국 {name.removeprefix('wu-ftt-192-')}  {actual:,}/{target:,}국  "
                f"차이 {actual - target:+,}  미기록 {s['rounds_missing_updates']}회  "
                f"GPU·시간 {fmt(s['gpu_hours'], '.2f')}"
            )
        if practice := s["curriculum"]:
            missing = practice["early_missing"]
            lines.append(
                f"연습 {name.removeprefix('wu-ftt-192-')} 분기 상속 제외 "
                f"{practice['first']}~{practice['last']}회 중 {practice['updates']}갱신 "
                f"일반 {practice['early_normal_rounds']:,} + 연습 {practice['rounds']:,} = {practice['early_total_rounds']:,}국"
                + (f" (미기록 {missing}회)" if missing else "")
                + f"  예측기 갱신/기록 {ratio(practice['predictor_updates'], practice['recorded'])}"
            )
    for row in stats["transitions"]:
        lines.append(
            f"{row['source'].removeprefix('wu-ftt-192-')}@{row['parent_step']}→{row['child'].removeprefix('wu-ftt-192-')} 대기AUC  "
            f"{fmt(row.get('before'))}→{fmt(row.get('first'))}  {row['status']}"
            + (f" {row['matches']:,}반장" if "matches" in row else "")
        )
    d = stats["contrast"]
    if d.get("waiting"):
        lines.append(f"대외 격차  {d['waiting']}")
    else:
        lines.append(
            f"{'목표' if d['final'] else '중간'} {d['matches']:,}반장 Epsilon 격차 prob−latent "
            f"{d['delta']:+.3f} {interval(d['ci'])}  공통 {d['common']}쌍"
        )
        a, b = d["models"]
        lines.append(
            "  공통 표본 평균순위/4위율  "
            f"prob {a['rank']:.3f}/{a['rates'][3]:.2%}  latent {b['rank']:.3f}/{b['rates'][3]:.2%}"
            + ("" if d["opponent_hash"] else "  상대 해시 미기록")
        )
    if early := stats.get("early"):
        a, b = early["rounds"]
        lines.append(
            f"초기 연습 혼합−일반 전용  {a:,}/{b:,}국  {early['pairs']:,}쌍  순위 차이 {early['gap']:+.3f}{interval(early['ci'])}"
        )
    for trial in stats.get("studies", []):
        rival = "웹 AI" if trial.get("opponent") == "web" else "Epsilon"
        lines.append(
            f"고정 {trial['tag']} {trial['matches']:,}반장  {rival} 격차(유효 쌍)"
        )
        if trial["gaps"]:
            lines.append(
                "  "
                + "  ".join(
                    f"{k} {v['rank_gap']:+.3f}{interval(v.get('rank_gap_95'))}({v['pairs']:,})"
                    for k, v in trial["gaps"].items()
                )
            )
        if test := trial.get("contrast"):
            lines.append(
                f"  prob−latent 격차 {test['delta']:+.3f}{interval(test['ci'])}  공통 {test['common']:,}쌍"
            )
        if trial["masks"]:
            lines.append(
                "  hybrid 제거−정상 순위  "
                + "  ".join(
                    f"{k} {v['rank']['delta']:+.3f}{interval(v['rank']['ci'])}({v['pairs']:,})"
                    for k, v in trial["masks"].items()
                )
            )
    if stats["trio"]:
        row = stats["trio"][-1]
        lines.append(
            f"직접 {row['matches']:,}반장  {row['games']:,}판  두 상대 평균순위  "
            + "  ".join(f"{k} {row['ranks'][k]:.3f}" for k in NAMES)
        )
    for name in stats["focus"]:
        s = runs[name]
        c = s["recent"]["counts"]
        n = c.get("branch_kind.riichi_ankan")
        gap = (
            c.get("riichi.ankan.gap", 0) / n if n and "riichi.ankan.gap" in c else None
        )
        grp = s["grp"][-1] if s["grp"] else {}
        lines.append(
            f"{name.removeprefix('wu-ftt-192-')}  깡기록 {s['recent']['kan_updates']}회  "
            f"안깡−패스 {fmt(gap, '+.0f')}점({fmt(n, ',')}지점)  "
            f"GRP@{grp.get('step', '-')} 아레나RMSE {fmt(grp.get('rmse'), ',.0f')}"
        )
        if latest := s.get("latest"):
            metrics = latest["metrics"]
            auc = "/".join(fmt(metrics.get(k, {}).get("auc")) for k in METRICS[:3])
            slots = s["recent"]["efficiency"]
            net = "/".join(
                fmt(slots["slots"].get(k, {}).get("net_per_million"), ".1f")
                for k in ("Q대조", "기본", "순위")
            )
            lines.append(
                f"  학습@{latest['step']} AUC 텐파이/대기/론 {auc}  PRISM {slots['start']}~{slots['end']} 순개선/백만 Q/기본/순위 {net}"
            )
            if slots["paired_updates"]:
                pair = [slots["slots"][k] for k in ("Q대조", "기본")]
                rates = "/".join(fmt(d["gain_rate"], ".1%") for d in pair)
                per_million = "/".join(fmt(d["gain_per_million"], ",.1f") for d in pair)
                lines.append(
                    f"  Q대조/기본  대안율 {rates}  대안/백만 {per_million}  "
                    f"갱신별 차이 중앙값 {slots['q_minus_base_gain_median']:+,.1f}"
                    f"({slots['paired_updates']}회)"
                )
        if s["ankan"]:
            segments = []
            for period in s["ankan"][-2:]:
                x = period["counts"]
                n = x["riichi.ankan.offers"]
                chosen = x.get("riichi.ankan.taken", 0)
                segments.append(
                    f"{period['start']}~{period['end']} {period['label']} {chosen}/{n}({fmt(chosen / n if n else None, '.1%')})"
                )
            start = s.get("ankan_start")
            availability = (
                f"  첫 활성 기록 {start['first']}회  직전 {start['file_status']}"
                if start
                else ""
            )
            lines.append("  본 대국 안깡  " + "  ".join(segments) + availability)
        if n_branches := c.get("branch_kind.riichi_ankan"):
            outcomes = [
                c.get("riichi.ankan.better." + k, 0) for k in ("kan", "pass", "tie")
            ]
            if "riichi.ankan.eligible" in c:
                lines.append(
                    f"  안깡 후보 {c['riichi.ankan.eligible']:,}반장 "
                    f"기존 선정 중복 {c.get('riichi.ankan.collision', 0):,} "
                    f"전용 실행 {n_branches:,}지점 "
                    f"분기 {fmt(c.get('prism_kind.riichi_ankan.steps'), ',')}스텝"
                )
            if sum(outcomes) == n_branches:
                lines.append(
                    "  분기 첫 국 안깡 우세/패스 우세/동률  "
                    + "/".join(map(str, outcomes))
                )
        seen_opponents = set()
        match_summary = []
        kan_summary = []
        for item in s["opponents"]:
            rival = item["opponent"]
            if rival in seen_opponents:
                continue
            seen_opponents.add(rival)
            tag = f"{rival}@{item['step']}"
            if rival in ("epsilon", "mahjax", "miai-c") and item.get("gap") is not None:
                match_summary.append(f"{tag} {item['gap']:+.3f}{interval(item['ci'])}")
            if "ankan" in item:
                counts = item["ankan"]
                kan_summary.append(
                    tag
                    + " "
                    + "·".join(
                        ratio(
                            counts.get(side + "_taken", 0), counts.get(side + "_offers")
                        )
                        for side in ("wu", "rival")
                    )
                )
        if match_summary:
            lines.append("  평균순위 WU−상대  " + "  ".join(match_summary))
        if kan_summary:
            lines.append("  리치 후 안깡/기회 WU·상대  " + "  ".join(kan_summary))
        if probe := s.get("inputs"):
            changes = []
            for k in VARIANTS:
                r = probe["overall"].get(k, {})
                changes.append(
                    fmt(r.get("changed", 0) / r["n"] if r.get("n") else None, ".2%")
                )
            lines.append(
                f"동일 국면 epsilon@{probe['step']}  prob/latent/둘 다 제거 행동변경  "
                + " / ".join(changes)
            )
        if replay := s.get("draw"):
            overall = replay["draw"]["전체"]
            n = overall["n"]
            rates = []
            for prefix in ("masked_", ""):
                rates.append(
                    "/".join(
                        fmt(
                            overall[prefix + k] / n if prefix + k in overall else None,
                            ".2%",
                        )
                        for k in ("changed", "tv")
                    )
                )
            reach = replay["draw"].get("리치 기회", {})
            offers = reach.get("n", 0)
            declared = "/".join(
                fmt(reach[k] / offers if offers and k in reach else None, ".1%")
                for k in ("reach", "masked_reach", "off")
            )
            lines.append(
                f"  34종 epsilon@{replay['step']}  재현 {ratio(overall.get('reproduced'), n)}  "
                f"변경/TV 계산값 가림 {rates[0]} 게이트 제거 {rates[1]}  "
                f"선언 정상/가림/제거 {declared}({offers:,})"
            )
    if m := stats.get("masks"):
        lines.append(
            f"hybrid@{m['step']} self  제거−정상 순위 [95% CI]  시드 {m['start']}"
        )
        labels = {"hand": "타패 직후", "draw": "34종 계산값", "hand-draw": "전망 둘 다"}
        for k in PAIR_VARIANTS:
            if k in LOOKAHEAD and k not in m["groups"]:
                continue
            row = m["groups"].get(k)
            if row:
                c = row.get("actions", {})
                changes = ""
                if n := c.get("decisions"):
                    changes = f"  변경 {c.get('changed', 0):,}/{n:,} ({c.get('changed', 0) / n:.2%})"
                if k in LOOKAHEAD and (offers := c.get("offers")):
                    rate = (c.get("off_declare", 0) - c.get("on_declare", 0)) / offers
                    changes += f"  선언 {100 * rate:+.2f}%p({offers:,})"
                if last := row.get("last"):
                    changes += f"  4위 {last['delta']:+.2f}%p"
                lines.append(
                    f"  {labels.get(k, k)} {row['pairs']}쌍  {row['rank']['delta']:+.3f} "
                    f"{interval(row['rank']['ci'])}{changes}  첫 차이 불일치 {row['unexpected']}"
                )
            else:
                lines.append(f"  {k} 대기")
        for field, key, label in (
            ("contrasts", "prob_minus_latent", "확률 제거−잠재 제거"),
            ("lookahead_contrasts", "hand_minus_draw", "타패 직후 제거−34종 제거"),
        ):
            if shared := m.get(field):
                direct, joint = shared[key], shared["interaction"]
                lines.append(
                    f"  공통 {shared['common']:,}쌍  정상 결과 불일치 {shared['normal_mismatch']}  "
                    f"{label} {direct['delta']:+.3f}{interval(direct['ci'])}  "
                    f"동시 제거 효과−개별 효과 합 {joint['delta']:+.3f}{interval(joint['ci'])}"
                )
    else:
        lines.append("hybrid 종국 대조 대기")
    if stats["missing"]:
        lines.append("원본 미확인  " + "  ".join(stats["missing"]))
    if stats["warnings"]:
        lines.append("확인 필요  " + "  ".join(stats["warnings"]))
    lines.append(
        "수집  "
        + "  ".join(
            f"{k.removeprefix('wu-ftt-192-')}@{s['step']}" for k, s in runs.items()
        )
    )
    return lines


def fixed_lines(stats, arc, tag):
    """The new duel, regular replay and training window have different samples."""
    trial = next((r for r in stats["studies"] if r["tag"] == tag), None)
    if not trial or "contrast" not in trial or set(trial["gaps"]) != set(NAMES):
        raise ValueError(f"고정 대결 미완료  {tag}  " + "  ".join(stats["warnings"]))
    key = f"study/{tag}"
    plan = arc.get(key + "/plan")
    if "arena" not in plan:
        raise ValueError("--brief는 paper-study --only now의 태그를 지정하세요")
    n = plan["requested_pairs"]
    lines = [
        f"실험 {tag}  일반 {plan['matches']:,}반장  Epsilon {opponent_hash(plan)[:12]}  시드 {plan['start']}부터 모델당 {n:,}쌍",
        "새 대결  저장·해시  유효/요청  평균순위  WU−Epsilon [95% CI]  4위율  7단 pt",
    ]
    predictions, training, controls = [], [], []
    for name in NAMES:
        data = arc.get(key + "/" + name)["data"]
        model = plan["models"][name]
        step = model["step"]
        values = paired(data)
        r = data["result"]
        if requested_pairs(r) != n or not values:
            raise ValueError(f"요청 쌍 수 불일치  {name}")
        points = (0, 90, 45, 0, -135)
        ranks = [pair["ranks"] for pair in data["paired"]["seeds"]]
        dan = sum(points[a] - points[b] for a, b in ranks) / (4 * len(values))
        fourth = sum((a == 4) + (b != 4) for a, b in ranks) / (4 * len(values))
        gap = sum(v[1] for v in values.values()) / len(values)
        if abs(gap - r["rank_gap"]) > 1e-8:
            raise ValueError(f"평균순위 차이 불일치  {name}")
        lines.append(
            f"{name}@{step} {model['sha256'][:10]}  {len(values)}/{n}  {2.5 + gap / 2:.3f}  "
            f"{gap:+.3f} {interval(r.get('rank_gap_95'))}  {fourth:.2%}  {dan:+.2f}"
        )
        run = f"wu-ftt-192-{name}"
        audit = arc.get(f"{run}/arena/{step:04}/epsilon/audit")
        source = plan["arena"][name]
        if (audit.get("model"), audit["source"], audit.get("pairs")) != (
            model["sha256"],
            source["source"],
            source["pairs"],
        ) or audit.get("missing"):
            raise ValueError(f"정규 아레나 분석 불일치  {name}")
        scores = audit["audit"]["forecast_scores"].get("rival_other", {})
        response = audit.get("public", {}).get("response", {})
        tasks = []
        for row in (
            scores.get("tenpai"),
            scores.get("wait_ready"),
            scores.get("ron_ready"),
            response.get("release"),
            response.get("switch"),
        ):
            if not row or not row["n"]:
                tasks.append("-")
                continue
            metric = row.get("wu", row)
            tasks.append(f"{fmt(metric['auc'])}/{metric['brier']:.4f}")
        predictions.append(f"{name} {source['pairs']}쌍  " + "  ".join(tasks))
        placement = audit.get("placement") or {}
        hand = placement.get("groups", {}).get("전체", {}).get("hand_end") or {}
        bounds = placement.get("boundaries")
        if bounds:
            phases = ("before", "action", "after")
            detail = f"  최종 4위 Brier 국 전/행동/국 후  {bounds['before']['n']:,}행  "
            detail += "/".join(f"{bounds[k]['brier4']:.4f}" for k in phases)
            if orders := bounds.get("orders"):
                detail += "  24조합 NLL " + "/".join(f"{orders[k]:.3f}" for k in phases)
            if "current_top1" in hand:
                detail += (
                    f"  정산 적중 유지/WU {hand['current_top1']:.1%}/{hand['top1']:.1%}"
                )
            predictions.append(detail)
        else:
            predictions.append("  국 전후 GRP 비교 미기록")
        s = stats["runs"][run]
        start = s["ankan_start"]
        if start:
            controls.append(f"{name}@{start['prior']} {start['file_status']}")
        rows = []
        for i in range(step, s["fork"]["step"], -1):
            row = arc.get(f"{run}/train/{i:04}")
            if i == step and row["normal_total"] != plan["matches"]:
                raise ValueError(f"학습 누적 반장 수 불일치  {name}")
            if row["start"] == "normal" and not row.get("metrics_incomplete"):
                rows.append(row)
                if len(rows) == stats["last"]:
                    break
        if rows:
            window = recent(list(reversed(rows)), stats["last"])
            c, eff = window["counts"], window["efficiency"]
            rates = "/".join(
                fmt(eff["slots"].get(k, {}).get("gain_per_million"), ".1f")
                for k in ("Q대조", "기본")
            )
            training.append(
                f"{name} {rows[-1]['iteration']}~{step}회  안깡 {ratio(c.get('riichi.ankan.taken', 0), c.get('riichi.ankan.offers'))}  "
                f"복수 깡 포착 {ratio(c.get('kan.multi.covered', 0), c.get('kan.multi.eligible'))}({window['kan_updates']}갱신)  "
                f"대안/백만 Q·기본 {rates}({eff['start']}~{eff['end']}회)"
            )
    d = trial["contrast"]
    lines += [
        f"공통 {d['common']:,}쌍  대외 격차 prob−latent {d['delta']:+.3f} {interval(d['ci'])}",
        "정규 Epsilon전 AUC/Brier  미선언 상대 텐파이·대기·론  상대 방출·WU에 밀기 후 내리기",
        *predictions,
        "저장 시점까지 일반 학습  안깡 선택/기회  복수 깡 포착/기회 국  분기 100만 스텝당 대안",
        *training,
    ]
    if controls:
        lines.append("안깡 전용 표집 직전  " + "  ".join(controls))
    if stats["warnings"] or stats["missing"]:
        lines.append("수집 주의  " + "  ".join(stats["warnings"] + stats["missing"]))
    return lines


def summarize_events(stats, arc):
    transitions = {}
    inherited = {}
    for name, run in stats["runs"].items():
        if event := run["recovery"]:
            key = event["origin"] or (event["source"], event["parent_step"])
            if key not in transitions or event["through"] < transitions[key]["through"]:
                transitions[key] = event
        # A fork stores its ancestors' exact committed rows. Use these when a
        # source was moved, but never give them the child's present-day config.
        for parent in lineage(run):
            source = Path(parent.get("source") or "").name
            if not source or source in stats["runs"]:
                continue
            end = parent["step"]
            key = f"{source}@{end}-{parent.get('sha256', '')}"
            if key not in inherited:
                first = (parent.get("parent") or {}).get("step", 0) + 1
                rows = (arc.get(f"{name}/train/{i:04}") for i in range(first, end + 1))
                inherited[key] = {
                    "name": source,
                    "via": name,
                    "q_history": q_history(
                        [r for r in rows if r["start"] == "normal"], None
                    ),
                }
    stats["transitions"] = list(transitions.values())
    stats["inherited"] = inherited
    stats["pilot"] = pilot_precision(stats, arc)


def archived_history(root, key):
    """Recalculate from this exact archived cut, without consulting the live runs."""
    if key == "latest":
        key = review.read(root / "latest.json")["id"]
    _, index = load_report(root, key)
    stats = index["stats"]
    arc = Archive(root)
    arc.refs = index["files"]
    for name, run in stats["runs"].items():
        rows = (arc.get(f"{name}/train/{i:04}") for i in range(1, run["step"] + 1))
        training_events(
            Path(name),
            arc.get(f"{name}/run"),
            [r for r in rows if r["start"] == "normal"],
            run,
        )
    if stats.get("early"):
        stats["early"]["precision"] = duel_precision(arc.get("early/duel"))
    summarize_events(stats, arc)
    stats.setdefault("history_source", key)
    return arc.publish(history_lines(stats), stats)


def history_lines(stats):
    lines = ["WU 변경 이력  확정 일반 갱신  - 미기록"]
    if source := stats.get("history_source"):
        lines.append(f"원본  {source}")
    lines.append(
        "리치 후 안깡  직전 5갱신 → 첫 활성(갱신 전 정책) → 이후 누적 1·3·5·10·20갱신"
    )
    for name, run in stats["runs"].items():
        result = run["ankan_change"]
        if not result:
            continue
        short = name.removeprefix("wu-ftt-192-")
        head = f"{short}@{result['first']}  직전 {run['ankan_start']['file_status']}"
        base = result.get("before")
        if not base:
            lines.append(f"{head}  {result['status']}")
            continue
        windows = result["windows"]
        rates = " ".join(
            fmt(windows.get(str(n), {}).get("rate"), ".1%") for n in (1, 3, 5, 10, 20)
        )
        active = result["activation"]
        lines.append(
            f"{head}  {base['taken']:,}/{base['offers']:,}({base['rate']:.1%}) → {active['rate']:.1%} → {rates}"
        )
        change = result.get("sustained")
        when = f"{result['observed']}갱신 내 미관측  {result['status']}"
        if change:
            end = change["through"]
            when = f"{change['start']}~{change['end']}회  +{end['updates']}갱신 {fmt(end['matches'], ',')}반장"
            if end["seconds"]:
                when += f" {end['seconds'] / 60:.1f}분"
        if post := windows.get("5"):
            l, h = base["range"]
            a, b = post["range"]
            lines.append(
                f"  첫 5갱신 {post['taken']:,}/{post['offers']:,}  {post['delta_pp']:+.2f}%p  갱신별 범위 {l:.1%}~{h:.1%} → {a:.1%}~{b:.1%}  3회 지속 {when}"
            )
        else:
            lines.append(f"  3회 지속 {when}")
    lines.append(
        "3회 지속은 직전 5갱신 합산보다 매회 10%p 이상 낮은 첫 구간. 시간은 활성 다음부터 확인까지. 인과 미측정."
    )
    lines.append(
        "공개 상호작용 전환  학습 AUC 중앙값  직전 5회 → 첫 3회  이후 3회 이동 중앙값 기준"
    )
    if not stats["transitions"]:
        lines.append("  placement → interaction 분기 기록 미확인")
    for event in stats["transitions"]:
        lines.append(
            f"  {event['source']}@{event['parent_step']} → {event['child']}@{event['through']}"
        )
        for key, label in zip(METRICS[:3], ("텐파이", "대기", "론"), strict=True):
            task = event["tasks"][key]
            desc = task["status"]
            if "step" in task:
                desc += (
                    f" @{task['step']}  {task['updates']}갱신 {task['matches']:,}반장"
                )
            lines.append(
                f"  {label} {fmt(task.get('before'), '.4f')} → {fmt(task.get('first'), '.4f')}  {desc}"
            )
    lines.append(
        "Critic·PRISM  모드·슬롯 전환 전후와 최근 구간  내/타가 Q MSE 중앙값  대안·순개선은 분기 백만 스텝당 Q/기본"
    )
    sources = [
        *stats["runs"].items(),
        *((r["name"] + "(상속)", r) for r in stats["inherited"].values()),
    ]
    for name, run in sources:
        periods = run["q_history"]
        if not periods:
            continue
        short = name.removeprefix("wu-ftt-192-")
        latest = len(periods) - 1
        show = {latest}
        for i, (a, b) in enumerate(pairwise(periods)):
            if (a["critic"], a["layout"]) != (b["critic"], b["layout"]):
                show.update((i, i + 1))
        for i in sorted(show):
            p = periods[i]
            roots = (
                p["q_points"] / p["matches"]
                if p["q_points"] is not None and p["matches"]
                else None
            )
            mse = "/".join(
                fmt(p["metrics"].get(k, {}).get("median"), ".5f")
                for k in ("vrpo_own_mse", "vrpo_other_mse")
            )
            gain, net = (
                "/".join(
                    fmt(p["slots"].get(slot, {}).get(metric), ",.1f")
                    for slot in ("Q대조", "기본")
                )
                for metric in ("gain_per_million", "net_per_million")
            )
            lines.append(
                f"  {short} {p['first']}~{p['last']}  {p['critic'] or '-'} {p['layout'] or '-'}  Q/반장 {fmt(roots, '.2f')}  MSE {mse}  대안 {gain}  순개선 {net}  공통 {p['paired_updates']}회"
            )
            if i == latest and p["decision_q"]:
                details = []
                for slot in ("Q대조", "기본"):
                    if c := p["decision_q"].get(slot):
                        details.append(
                            f"{slot} {fmt(c['margin'], '+,.0f')}점({c.get('measured', 0):,}건)"
                        )
                lines.append("    1위 불일치·양쪽 실행  Q−Actor  " + "  ".join(details))
    if not any(p["decision_q"] for _, run in sources for p in run["q_history"]):
        lines.append("  Q−Actor 직접 비교 미기록  원본 metrics의 decision_q 확인 필요")
    for name, run in stats["runs"].items():
        if target := run.get("hand_limit"):
            lines.append(
                f"원국 {name.removeprefix('wu-ftt-192-')} {run['rounds_recorded']:,}/{target:,}국  미기록 {run['rounds_missing_updates']}회"
            )
    if duel := stats.get("early"):
        lines.append(
            f"초기 혼합−일반  {duel['pairs']:,}쌍  순위 차이 {duel['gap']:+.3f} {interval(duel['ci'])}"
        )
        plan = duel["precision"]
        source = "초기 대결"
    else:
        plan = stats.get("pilot")
        source = f"trio prob−latent {plan['matches']:,}반장 참고" if plan else ""
    if plan:
        req = plan["required"]
        lines.append(
            f"{source} {plan['pilot_pairs']:,}쌍 SD {plan['sd']:.3f}  {plan['pairs']:,}쌍 예상 95% 반폭 {plan['half_width']:.3f}  80% 검출 차이 {plan['mde80']:.3f}"
        )
        lines.append(
            f"  양측 5% 정규 근사  차이 0.05/0.10에 약 {req['0.05']:,}/{req['0.1']:,}쌍  학습 반복 변동 제외"
        )
    else:
        lines.append("직접 대결의 시드 쌍별 분산 추정 대기")
    if stats["missing"]:
        lines.append("원본 미확인  " + "  ".join(stats["missing"]))
    if stats["warnings"]:
        lines.append("확인 필요  " + "  ".join(stats["warnings"]))
    return lines


def collect(args):
    roots = args.out or DEFAULT_RUNS
    if not args.out:
        roots = (
            *roots,
            *(
                p
                for p in sorted(Path("runs").glob("wu*"))
                if (
                    p.name == "wu"
                    or p.name.startswith(("wu-ftt-", "wu-vrpo", "wu-ppo"))
                )
                if p not in roots and (p / "run.json").exists()
            ),
        )
    warnings = []
    seen, missing = discover(roots, warnings)
    if not seen:
        raise ValueError("확정 학습 기록 없음  --out 경로 확인 필요")
    arc = Archive(args.save)
    data, models = {}, {}
    masks = None
    focus = []
    for name, (out, info) in seen.items():
        local = Archive(args.save)
        try:
            stat, epsilon, records = collect_run(
                out,
                info,
                local,
                args.last,
                args.ankan
                if out in roots
                and (args.out or name.removeprefix("wu-ftt-192-") in NAMES)
                else 0,
                warnings,
            )
        except (OSError, EOFError, KeyError, ValueError, TypeError) as exc:
            warnings.append(f"{name} 수집 제외 {exc}")
            continue
        arc.refs.update(local.refs)
        data[name] = stat
        short = name.removeprefix("wu-ftt-192-")
        if short in NAMES:
            models[short] = dict(stat, epsilon=epsilon)
            if short == "hybrid":
                masks = mask_summary(records)
        if out in roots and (args.out or short in NAMES):
            focus.append(name)
        if stat["incomplete"]:
            warnings.append(f"{short} 미완전 {stat['incomplete']}회")
    if not data:
        raise ValueError("수집할 수 있는 실행 없음  " + "  ".join(warnings))
    if not focus:
        focus = list(data)[:3]
    matches = []
    if args.trio or not args.out:
        try:
            matches = trio(args.trio or Path("runs/wu-trio"), arc)
        except (OSError, ValueError, KeyError, TypeError) as exc:
            warnings.append(f"trio 제외 {exc}")
    stats = {
        "last": args.last,
        "runs": data,
        "missing": missing,
        "warnings": warnings,
        "focus": focus,
        "contrast": comparisons(models),
        "masks": masks,
        "trio": matches,
        "early": early_duel(
            Path("runs/wu-paper-matches/early/duel"), data, arc, warnings
        )
        if not args.out
        else None,
        "studies": studies(Path("runs/wu-paper-matches"), arc, warnings)
        if not args.out
        else [],
    }
    summarize_events(stats, arc)
    if getattr(args, "history", None) is not None:
        return arc.publish(history_lines(stats), stats)
    if tag := getattr(args, "brief", None):
        return arc.publish(fixed_lines(stats, arc, tag), stats)
    return arc.publish(paste(stats), stats)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--out",
        type=Path,
        nargs="+",
        help="WU 실행 폴더들. 기본 prob·latent·hybrid와 과거 FTT·VRPO·PPO 실행",
    )
    parser.add_argument(
        "--trio",
        type=Path,
        help="세 모델 대결 폴더. 기본 경로 수집 시 runs/wu-trio 포함",
    )
    parser.add_argument(
        "--save", type=Path, default=DEFAULT_SAVE, help="수치 보관 폴더"
    )
    parser.add_argument(
        "--last", type=int, default=20, help="요약 갱신 수. 원자료는 전 구간"
    )
    parser.add_argument(
        "--ankan",
        nargs="?",
        const=1,
        default=0,
        type=int,
        help="상대별 최근 N회 리치 후 안깡 기회 재생. 생략 시 기존 집계만 읽음",
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--history",
        nargs="?",
        const="",
        metavar="ID",
        help="변경·회복과 대결 표본 수. ID 지정 시 해당 수집본만 재집계",
    )
    mode.add_argument(
        "--brief",
        nargs="?",
        const="fixed",
        metavar="TAG",
        help="paper-study --only now의 고정 평가를 짧게 저장",
    )
    mode.add_argument(
        "--watch", type=int, nargs="?", const=600, help="지정 초마다 수집"
    )
    mode.add_argument(
        "--show", nargs="?", const="latest", help="저장한 요약 ID 또는 latest"
    )
    mode.add_argument(
        "--verify", action="store_true", help="모든 요약과 수치 무결성 확인"
    )
    args = parser.parse_args(argv)
    if args.history and (args.out or args.trio or args.ankan):
        parser.error("과거 수집본은 --out, --trio, --ankan과 함께 쓸 수 없습니다")
    if args.brief and args.out:
        parser.error("--brief는 세 기본 실행 전체를 사용합니다")
    if args.ankan < 0 or args.last < 1 or (args.watch is not None and args.watch < 1):
        parser.error("조회 수와 반복 주기는 양수여야 합니다")
    if args.show or args.verify:
        try:
            if args.show:
                print(load_report(args.save, args.show)[0], end="")
            else:
                verify(args.save)
        except (OSError, EOFError, KeyError, ValueError) as error:
            raise SystemExit(str(error)) from error
        return
    args.save.mkdir(parents=True, exist_ok=True)
    while True:
        try:
            with lock(args.save / "paper.lock", wait=False):
                result = (
                    archived_history(args.save, args.history)
                    if args.history
                    else collect(args)
                )
                key = review.read(args.save / "latest.json")["id"]
            print(result, end="", flush=True)
            print("저장 ", args.save / "reports" / (key + ".txt"), file=sys.stderr)
        except (OSError, ValueError, KeyError) as error:
            if not args.watch:
                raise SystemExit(str(error)) from error
            print(f"수집 재시도 대기  {error}", file=sys.stderr)
        if not args.watch:
            break
        time.sleep(args.watch)


if __name__ == "__main__":
    main()
