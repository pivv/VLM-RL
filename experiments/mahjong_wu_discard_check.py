"""Frozen Actor discard choices scored against legal ron offers before each cut."""

from collections import defaultdict
from dataclasses import replace
from random import Random
from time import monotonic

import numpy as np
import torch

from experiments import mahjong_wu_sensitivity as probes
from experiments.mahjong_pairs import play_match
from experiments.mahjong_vs_sl import choose_greedy
from experiments.mahjong_wu_display import cells
from experiments.mahjong_wu_placement import paired_interval
from experiments.mahjong_wu_riichi import threat
from play.mahjong.table import Table
from vlm_rl.envs.mahjong import opponents, wt_batch
from vlm_rl.envs.mahjong.constants import PAD_HAND
from vlm_rl.envs.mahjong.policy import FACE, PLAIN_FACE
from vlm_rl.envs.mahjong.safety import face_safety
from vlm_rl.envs.mahjong.shape import distance

LABELS = {
    "normal": "정상",
    **probes.REMOVALS,
    "noise": "당시 교란",
    "swap": "선언↔보류 교환",
}


def label(board, view):
    """Use only for evaluation. Keep red fives distinct and map duplicate copies."""
    codes = PLAIN_FACE if view.game_type & 2 else FACE
    targets = opponents.discard_targets(board, view, points=True)
    slots = {}
    for c in view.choices:
        if c.kind == "discard":
            t = c.tiles[0]
            slots.setdefault(codes[t], view.hand.index(t))
    seats = [(view.seat + j) % 4 for j in (1, 2, 3)]
    reached = [s for s in seats if view.seats[s].reached]
    safe = face_safety(view)[reached]
    common = [
        bool(reached) and bool(safe[:, view.hand[i] // 4].all()) for i in slots.values()
    ]
    values = {}
    for code, i in slots.items():
        y = targets[:, 1 + opponents.FACES + i]
        if ((y < 0) & (targets[:, 0] != 0)).any():
            raise ValueError("합법 타패의 론 판정 누락")
        points = targets[:, opponents.SCORE_START + i]
        winners = [s for s, flag in zip(seats, y, strict=True) if flag == 1]
        values[code] = (winners, int(points[y == 1].sum()) * 100)
    danger = [bool(winners) for winners, _ in values.values()]
    return {
        "mixed": any(danger) and not all(danger),
        "no_safe": bool(reached) and not any(common),
        "offer": any(c.kind == "riichi" for c in view.choices),
        "threat": threat(view),
        "tiles": [codes[c.tiles[0]] for c in view.choices],
        "winners": [values[codes[c.tiles[0]]][0] for c in view.choices],
        "cost": [values[codes[c.tiles[0]]][1] for c in view.choices],
    }


def decisions(jobs, read_game, group, limit, seed, saved=None):
    """Uniform reservoir over eligible moves. An archived probe fixes the sample."""
    rng = Random(seed)
    reservoir = []
    count = 0
    pending = defaultdict(dict)
    if saved is not None:
        for row in saved:
            key = (row["opponent"], row["side"], row["seed"])
            if row["move"] in pending[key]:
                raise ValueError("중복된 Actor 점검 수순")
            pending[key][row["move"]] = row
        jobs = [j for j in jobs if _game_key(j[2]) in pending]
    for n, job in enumerate(jobs, 1):
        identity = job[2]
        key = _game_key(identity)
        wanted = pending.pop(key, None)
        data, owners = read_game(job)
        moves = data["moves"]
        positions = {id(m): i for i, m in enumerate(moves)}
        current = []

        def inspect(
            t,
            row,
            wanted=wanted,
            owners=owners,
            positions=positions,
            key=key,
            current=current,
        ):
            nonlocal count
            i = positions[id(row)]
            if wanted is not None and i not in wanted:
                return
            if not owners[t.turn] or row["forced"] or t.choices[0].kind != "discard":
                return
            v = t.observation
            if v.seats[t.turn].reached:
                return
            info = label(t.board, v)
            name, side, game_seed = key
            info.update(
                opponent=name,
                side=side,
                seed=game_seed,
                move=i,
                seat=t.turn,
                deal=row["deal"],
                recorded=row["index"],
            )
            old = None
            if wanted is not None:
                old = wanted.pop(i)
                if not info["offer"] or any(
                    old[k] != info[k] for k in ("seat", "deal", "recorded", "threat")
                ):
                    raise ValueError(f"기존 Actor 점검과 다른 수순  {key} {i}")
            if group != "all" and not info[group]:
                return
            count += 1
            sample = v, info, old
            if not limit:
                current.append(sample)
            elif len(reservoir) < limit:
                reservoir.append(sample)
            else:
                slot = rng.randrange(count)
                if slot < limit:
                    reservoir[slot] = sample

        game_seed = key[2]
        game = play_match(
            Table((), game_seed, 169),
            game_seed,
            0,
            moves,
            None,
            None,
            inspect_move=inspect,
        )
        if wanted or any(game[k] != data["match"][k] for k in ("scores", "ranks")):
            raise ValueError(f"타패 점검 패보 불일치  {job[0]}")
        if n == 1 or n % 8 == 0 or n == len(jobs):
            print(
                f"타패 재생  {n:,}/{len(jobs):,}반장  조건 충족 {count:,}타", flush=True
            )
        yield from current
    if pending:
        raise ValueError("기존 Actor 점검의 대국이 아레나에 없습니다.")
    if not count:
        raise ValueError("조건에 맞는 WU 타패가 없습니다.")
    yield from reservoir


def _game_key(record):
    return record["opponent"], record["side"], record["seed"]


def _reroute(model, encoded, x):
    """Re-evaluate both pre-gate proposals, including their downstream draw plans."""
    indices = [i for i, e in enumerate(encoded) if e.declaration_cuts is not None]
    if not indices:
        return x
    previews = [replace(encoded[i], declaration_cuts=None) for i in indices]
    updated = list(encoded)
    changed = False
    for i, (plain, reach, _) in zip(
        indices, model.greedy_previews(previews), strict=True
    ):
        pair = np.asarray([plain + 1, reach + 1], np.int16)
        if not np.array_equal(pair, encoded[i].declaration_cuts):
            updated[i] = replace(encoded[i], declaration_cuts=pair)
            changed = True
    return tuple(model._inputs(updated)) if changed else x


def predict(model, views, rates, trials, seed):
    """Run the arena decision rule on public observations alone."""
    encoded = wt_batch.encode_batch(model, views)
    x = tuple(model._inputs(encoded))
    scores = [model(x, actor_only=True)[0].float()]
    for key in probes.REMOVALS:
        with probes.remove_forecasts(model, key):
            scores.append(
                model(_reroute(model, encoded, x), actor_only=True)[0].float()
            )
    for trial in range(trials):
        with probes.perturb(model, rates, seed + trial):
            scores.append(
                model(_reroute(model, encoded, x), actor_only=True)[0].float()
            )
    modes = opponents.Responses.discard_modes(
        x[2], x[7], x[8], x[0], x[1][:, :PAD_HAND, 7]
    )
    # 0 unknown, 1 push, 2 fold, 3 closed tenpai without riichi, 4 declare.
    modes = modes.masked_fill(x[2][..., 1] == 1, 4)
    return torch.stack(scores, dim=1).cpu(), modes.cpu()


def result(view, info, picked, scores=None):
    choices = view.choices
    if not all(0 <= i < len(choices) for i in picked):
        raise ValueError("잘못된 저장 행동 번호")
    ron = [bool(seats) for seats in info["winners"]]
    if scores is not None:
        probs = scores[:, : len(choices)].softmax(-1)
        info["mass"] = probs[:, ron].sum(1).tolist()
    counts = np.bincount([t // 4 for t in view.hand], minlength=34)
    shape = {}
    for i in set(picked):
        face = choices[i].tiles[0] // 4
        counts[face] -= 1
        shape[i] = distance(tuple(counts.tolist()))[0]
        counts[face] += 1
    # Keep the playable alternatives for inspecting changed choices offline.
    return dict(
        info,
        picked=picked,
        shanten=[shape[i] for i in picked],
        declare=[c.kind == "riichi" for c in choices],
    )


@torch.inference_mode()
def evaluate(args, jobs, read_game, *, model=None, rates=None, saved=None):
    trials = args.trials if rates and any(rates) else 0
    columns = ["normal", *probes.REMOVALS]
    if saved is not None:
        rates, trials = saved["rates"], saved["trials"]
        keep = [0]
        columns = ["normal"]
        for j, (key, _) in enumerate(saved["probes"], 1):
            if key in probes.REMOVALS or key == "swap":
                keep.append(j)
                columns.append(key)
        keep.extend(range(1 + len(saved["probes"]), 1 + len(saved["probes"]) + trials))
        if "no_reader" not in columns:
            raise ValueError(
                "예측기 입력 제거가 포함된 --actor-check 결과가 필요합니다."
            )
    else:
        probes.check_model(model)
    columns += ["noise"] * trials
    mode = (
        "기존 리치 기회 · 저장된 행동 재사용"
        if saved is not None
        else f"일반·리치 타패 · {args.device} · 배치 {args.batch}"
    )
    print(f"타패 점검  {mode}  조건 {args.discard_group}  교란 {trials}회", flush=True)
    stream = decisions(
        jobs,
        read_game,
        args.discard_group,
        args.samples,
        args.seed,
        saved["rows"] if saved is not None else None,
    )
    rows, batch = [], []
    start = last = monotonic()

    def flush():
        nonlocal last
        if not batch:
            return
        if not rows:
            print(f"타패 추론 시작  첫 배치 {len(batch):,}타", flush=True)
        scores, modes = predict(model, [v for v, _ in batch], rates, trials, args.seed)
        for (v, info), logits, mode in zip(batch, scores, modes, strict=True):
            picks = [choose_greedy(v.choices, values, model) for values in logits]
            info["modes"] = mode[picks].tolist()
            rows.append(result(v, info, picks, logits))
        if len(rows) == len(batch) or monotonic() - last >= 5:
            last = monotonic()
            print(f"타패 대조  {len(rows):,}타  경과 {last - start:.1f}초", flush=True)
        batch.clear()

    with wt_batch.feature_backend("cpu"):
        for v, info, old in stream:
            if old is not None:
                if len(old.get("picked", [])) != 1 + len(saved["probes"]) + trials:
                    raise ValueError(
                        "조건별 선택 행동이 저장된 --actor-check 결과가 필요합니다."
                    )
                picked = [old["picked"][j] for j in keep]
                r = result(v, info, picked)
                if [r["declare"][i] for i in picked] != [
                    old["declare"][j] for j in keep
                ]:
                    raise ValueError("저장된 선언 여부와 행동 번호 불일치")
                rows.append(r)
            else:
                batch.append((v, info))
                if len(batch) == args.batch:
                    flush()
        flush()
    return {
        "columns": columns,
        "rows": rows,
        "group": args.discard_group,
        "rates": rates,
        "seed": saved["seed"] if saved is not None else args.seed,
        "archived": saved is not None,
    }


def contrast(rows, cols):
    """Compare greedy actions. Repeats share their source decision and seed."""
    seeds = np.array([r["seed"] for r in rows])

    def selected(key):
        return np.array([[r[key][i] for i in r["picked"]] for r in rows])

    codes = selected("tiles")
    declare = selected("declare")
    costs = selected("cost")
    hit = np.array([[bool(r["winners"][i]) for i in r["picked"]] for r in rows])
    shape = np.array([r["shanten"] for r in rows])
    mass = np.array([r["mass"] for r in rows]) if "mass" in rows[0] else None
    entries = {}
    for key in dict.fromkeys(cols):
        ix = [i for i, name in enumerate(cols) if name == key]
        danger = hit[:, ix]
        clean = hit[:, :1]
        changed = codes[:, ix] != codes[:, :1]
        flipped = declare[:, ix] != declare[:, :1]
        delta = 100 * (danger.mean(1) - clean[:, 0])
        worse = shape[:, ix] > shape[:, :1]
        better = shape[:, ix] < shape[:, :1]
        entries[key] = {
            "n": danger.size,
            "changed": int(changed.sum()),
            "changed_same_gate": int((changed & ~flipped).sum()),
            "gate_only": int((~changed & flipped).sum()),
            "hits": int(danger.sum()),
            "rate": float(danger.mean()),
            "clean_avoids": int((~clean & danger).sum()),
            "probe_avoids": int((clean & ~danger).sum()),
            "delta": float(delta.mean()),
            "ci": paired_interval(seeds, delta) if key != "normal" else None,
            "points": float(costs[:, ix].mean()),
            "worse": int(worse.sum()),
            "better": int(better.sum()),
            "clean_avoids_at_cost": int((~clean & danger & better).sum()),
            "probe_avoids_at_cost": int((clean & ~danger & worse).sum()),
            "mass": float(mass[:, ix].mean()) if mass is not None else None,
        }
    return entries


def _interval(entry):
    ci = entry["ci"]
    return f"{entry['delta']:+.2f}" + (f" [{ci[0]:+.2f}, {ci[1]:+.2f}]" if ci else "")


def examples(rows, ix, maximum):
    from experiments.mahjong_wu_explain import tile

    for normal, label in ((True, "정상만 회피"), (False, "제거만 회피")):
        shown = 0
        for r in rows:
            a, b = r["picked"][0], r["picked"][ix]
            if bool(r["winners"][a]) == normal or bool(r["winners"][b]) != normal:
                continue

            def describe(i, j, r=r):
                action = "리치 " if r["declare"][i] else ""
                return f"{action}{tile(r['tiles'][i])} {r['shanten'][j]}샨텐 {r['cost'][i]:,}점"

            print(
                f"{label}  {r['opponent']} {r['seed']}-{r['side']} 수순 {r['move']}  정상 {describe(a, 0)} → 제거 {describe(b, ix)}"
            )
            shown += 1
            if shown == maximum:
                break


def display(data, *, limit=1):
    rows, cols = data["rows"], data["columns"]
    n = len(rows)
    replay = sum(r["picked"][0] == r["recorded"] for r in rows)
    reproduced = sum(
        r["tiles"][r["picked"][0]] == r["tiles"][r["recorded"]] for r in rows
    )
    mode = (
        "기존 리치 기회 · 후속 타패 제안 고정"
        if data["archived"]
        else "일반·리치 타패 · 조건별 타패 제안 재계산"
    )
    print(
        f"WU 타패 대조  {mode}  표본 {data['group']}  {n:,}타  시드 {len({r['seed'] for r in rows}):,}개"
    )
    print(
        f"패보 재현  행동 번호 {replay:,}/{n:,}  타패 {reproduced:,}/{n:,}  정상은 교란 없는 Actor 선택"
    )
    print(
        "조건                  비교    패 변경  선언만  론 가능      비율    정상만/조건만 회피   점/타  확률가중 론   론 가능률 차이와 95% CI (%p)"
    )
    stats = contrast(rows, cols)
    for key, entry in stats.items():
        name = LABELS[key]
        mass = f"{entry['mass']:.2%}" if entry["mass"] is not None else "-"
        gap = _interval(entry) if key != "normal" else ""
        print(
            f"{name}{' ' * (20 - cells(name))} {entry['n']:7,} {entry['changed']:8,} {entry['gate_only']:6,} "
            f"{entry['hits']:8,} {entry['rate']:8.2%} {entry['clean_avoids']:8,}/{entry['probe_avoids']:<8,} "
            f"{entry['points']:7.1f} {mass:>9}   {gap}"
        )
    if data["archived"]:
        print("기존 보고서에 전체 행동 확률이 없어 확률가중 론은 생략.")
    if "noise" in cols:
        print(f"교란은 타패당 {cols.count('noise')}회 합산. 나머지 조건은 타패당 1회.")
    print(
        "조건−정상 기준. 양수면 정상 입력이 론 노출을 줄임. 신뢰구간은 같은 시드의 모든 수순·반복을 묶어 재표집."
    )
    no_reader = stats["no_reader"]
    print(
        f"예측기 제거 시 패 변경 {no_reader['changed']:,}타 중 선언 여부 그대로 {no_reader['changed_same_gate']:,}타  "
        f"샨텐 개선 {no_reader['better']:,} · 악화 {no_reader['worse']:,}"
    )
    if no_reader["clean_avoids"] or no_reader["probe_avoids"]:
        print(
            f"회피한 쪽의 샨텐이 더 나쁜 경우  정상만 회피 {no_reader['clean_avoids']:,}타 중 {no_reader['clean_avoids_at_cost']:,}타  "
            f"제거만 회피 {no_reader['probe_avoids']:,}타 중 {no_reader['probe_avoids_at_cost']:,}타"
        )
    facing = [r["modes"] for r in rows if r["threat"] == "reach" and "modes" in r]
    if facing:
        clean, removed = np.array(facing)[:, [0, cols.index("no_reader")]].T
        counts = "  ".join(
            f"{name} {(clean == i).sum():,}→{(removed == i).sum():,}"
            for i, name in enumerate(
                ("미분류", "밀기", "내리기", "멘젠 텐파이 유지", "선언")
            )
        )
        print(f"상대 리치 {len(facing):,}타  정상→예측기 제거  {counts}")
        print(
            f"공수 전환  밀기→내리기 {((clean == 1) & (removed == 2)).sum():,}  "
            f"내리기→밀기 {((clean == 2) & (removed == 1)).sum():,}"
        )
    print("\n론패와 회피패가 모두 있는 타패  정상 → 예측기 입력 제거")
    print(
        "국면                 타패  패 변경    론 가능률         정상만/제거만 회피  차이와 95% CI (%p)"
    )
    mixed = [r for r in rows if r["mixed"]]
    groups = {
        "전체": mixed,
        "상대 리치": [r for r in mixed if r["threat"] == "reach"],
        "공통 안전패 없음": [r for r in mixed if r["no_safe"]],
        "비리치·부로 있음": [r for r in mixed if r["threat"] == "open"],
        "비리치·전원 멘젠": [r for r in mixed if r["threat"] == "closed"],
        "내 리치 가능": [r for r in mixed if r["offer"]],
        "내 리치 불가": [r for r in mixed if not r["offer"]],
    }
    for name in sorted({r["opponent"] for r in mixed}):
        groups[f"대 {name}"] = [r for r in mixed if r["opponent"] == name]
    for label, items in groups.items():
        if not items or (label != "전체" and len(items) == len(mixed)):
            continue
        s = contrast(items, cols)
        b = s["no_reader"]
        print(
            f"{label}{' ' * (18 - cells(label))} {len(items):6,} {b['changed']:7,} "
            f"{s['normal']['rate']:7.2%} → {b['rate']:7.2%} {b['clean_avoids']:7,}/{b['probe_avoids']:<7,} {_interval(b)}"
        )
    if not mixed:
        print("해당 없음")
    if limit:
        examples(mixed, cols.index("no_reader"), limit)
    print(
        "적5 구분, 동일패 실물 교환 제외. 세 상대 중 한 명 이상 즉시 론 가능 여부. 점/타는 우라 제외 좌석별 론 노출액 합산."
    )
    print("상황별 행은 중복 가능. 실제 론 수락·이후 방총·화료·최종 순위는 미측정.")
