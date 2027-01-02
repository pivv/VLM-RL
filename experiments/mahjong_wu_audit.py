"""Offline WU arena audit. Keep raw prediction tensors separate from replay labels."""

import argparse
import faulthandler
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path
from tempfile import NamedTemporaryFile
from time import monotonic

import numpy as np

from experiments import mahjong_wu_defense as defense

VERSION = 1
# Columns in forecast.players.meld.pattern and actual.pattern
PATTERNS = (
    "none",
    *(f"{i}{i + 1}{i + 2}" for i in range(1, 8)),
    *(f"pung{i}" for i in range(1, 10)),
    "ittsu_m",
    "ittsu_p",
    "ittsu_s",
)


def encoded(obj):
    return np.frombuffer(
        json.dumps(
            obj, ensure_ascii=False, allow_nan=False, separators=(",", ":")
        ).encode(),
        np.uint8,
    )


def read(archive, name):
    return json.loads(archive[name].tobytes())


def pack(path, **arrays):
    # Only finished games become visible. Incomplete files are never resumed.
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, delete=False) as f:
        tmp = Path(f.name)
        try:
            np.savez_compressed(f, **arrays)
            f.close()
            tmp.replace(path)
        finally:
            tmp.unlink(missing_ok=True)


def pad(batches, fill=0, *, axis=1):
    """Concatenate variable widths without discarding any action or event."""
    if len({x.shape[1:] for x in batches}) == 1:
        return np.concatenate(batches)
    shape = list(batches[0].shape)
    shape[0] = sum(map(len, batches))
    shape[axis] = max(x.shape[axis] for x in batches)
    out = np.full(shape, fill, batches[0].dtype)
    region = [slice(None)] * len(shape)
    offset = 0
    for x in batches:
        region[0] = slice(offset, offset + len(x))
        region[axis] = slice(x.shape[axis])
        out[tuple(region)] = x
        offset += len(x)
    return out


def shape_targets(state, hidden):
    """Offline snapshots lack the native last-discard cache. Rebuild labels only."""
    import torch

    from vlm_rl.envs.mahjong import oracle_forecast as of
    from vlm_rl.envs.mahjong import rival_shape, shape

    packet = hidden.cpu().numpy().copy()
    standing = packet[:, 1:]
    valid = (standing[..., of.FLAGS] & 1) != 0
    flags = standing[..., of.MAP : of.QUOTES]
    for i, j in zip(*np.where(valid & ~flags.any(-1)), strict=True):
        codes = standing[i, j, :14].astype(int)
        faces = (codes[codes > 0] - 1) % 34
        distance, useful = shape.distance(np.bincount(faces, minlength=34).tolist())
        if distance > 0:
            standing[i, j, of.DIST] = distance + 1
            flags[i, j] = ((useful >> np.arange(34)) & 1) * 2
    labels = rival_shape.targets(state.cpu(), torch.from_numpy(packet))
    return torch.stack(labels, -1).to(torch.int8)


def predict(model, views, batch, *, oracle=None, progress=None):
    """Only the observation enters the predictor. Optional hidden inputs go to VRPO."""
    import torch

    from experiments.mahjong_vs_sl import choose_greedy
    from vlm_rl.envs.mahjong import (
        discard_calls,
        dora_forecast,
        wt_batch,
    )
    from vlm_rl.envs.mahjong import event_forecast as ef
    from vlm_rl.envs.mahjong import opponents as op
    from vlm_rl.envs.mahjong.constants import PAD_HAND
    from vlm_rl.envs.mahjong.safety import durable_reads

    cols = defaultdict(list)
    greedy = []

    def add(key, tensor):
        if tensor is None:
            return
        if isinstance(tensor, tuple):
            for field in tensor._fields:
                add(f"{key}.{field}", getattr(tensor, field))
            return
        if tensor.is_floating_point():
            tensor = tensor.float()
        cols[key].append(tensor.cpu().numpy())

    with torch.inference_mode(), wt_batch.feature_backend("cpu"):
        for start in range(0, len(views), batch):
            part = views[start : start + batch]
            if progress:
                progress(f"입력 계산  {start:,}/{len(views):,}행")
            rows = wt_batch.encode_batch(model, part)
            inputs = model._inputs(rows)
            if oracle is not None:
                hidden, snap = zip(*oracle[start : start + batch])
                hidden = torch.as_tensor(np.stack(hidden), device=inputs[0].device)
                if model.oracle_forecast:
                    from vlm_rl.envs.mahjong import oracle_forecast

                    hidden = oracle_forecast.packet(
                        torch.as_tensor(np.stack(snap), device=hidden.device), hidden
                    )
                inputs = (*inputs, hidden)
            keys = [
                "actor",
                "value",
                "discard_risks",
                "opponents",
                "public",
                "counts",
                "wait",
            ]
            calls = model.open_hand is not None
            if calls:
                keys.append("open")
            keys.append("forecast")
            if oracle is not None:
                keys.append("q")
            if progress:
                progress(f"모델 추론  {start:,}/{len(views):,}행")
            out = model(
                inputs,
                actor_only=oracle is None,
                predictions=True,
                return_discard_risks=True,
                public_predictions=True,
                count_predictions=True,
                wait_predictions=True,
                call_predictions=calls,
                forecast_predictions=True,
                action_values=oracle is not None,
                vector_q=oracle is not None,
            )
            values = dict(zip(keys, out, strict=True))
            if oracle is not None and getattr(model, "rival_shape", False):
                add("actual.shape", shape_targets(inputs[0], hidden))
            for key, tensor in values.items():
                add(key, tensor)
            logits = values["actor"].float().cpu()
            greedy.extend(
                choose_greedy(v.choices, l[: len(v.choices)], model)
                for v, l in zip(part, logits, strict=True)
            )
            cols["shanten"].append(np.stack([x.shape[:, 0] for x in rows]))
            events = inputs[1][:, PAD_HAND:].long()
            add("events", events)
            pred, public = values["opponents"], values["public"]
            add("p.turn", op.turn_distribution(pred))
            add("p.call", discard_calls.probabilities(pred[..., -discard_calls.SIZE :]))
            players = values["forecast"].players
            add("p.yaku", players.conditional())
            raw = values["wait"].dora
            if raw is not None:
                bonus, red = dora_forecast.estimates(raw)
                add("p.hidden_dora", bonus[:, 1:])
                add("p.hidden_red", red[:, 1:])
                add(
                    "p.count_dora",
                    dora_forecast.from_counts(values["counts"][:, 1:], events),
                )
                add("p.win_bonus", dora_forecast.winning(players.scores))
            if players.scores is not None:
                add("p.yakuman", players.scores.han.float().softmax(-1)[..., -1])
            if players.meld is not None:
                add("p.meld", players.meld.inputs())
                if players.meld.concealed is not None:
                    add("p.concealed", players.meld.concealed_probs())
                if players.meld.outside is not None:
                    add("p.outside", players.meld.outside_probs())
                if players.meld.flush is not None:
                    add("p.flush", torch.cat(players.meld.flush_probs(), -1))
                add("p.pattern", players.meld.pattern.float().softmax(-1))
            if model.opponents.river_risk is not None:
                reader = model.opponents.tiles
                ids = inputs[1][:, :PAD_HAND, 1].long()
                safe = durable_reads(
                    events,
                    ids,
                    ids,
                    reader.indices,
                    reader.discard,
                    reader.riichi,
                    current=True,
                )[-1]
                add("river.keys", ef.neighbors(events, reader))
                add("river.fields", ef.river_fields(events, reader, public, pred, safe))
    return {
        # Matchups store [batch, rival, four fixed arms + call slots, outputs].
        key: pad(
            chunks,
            -np.inf if key == "actor" else 0,
            axis=2 if key == "wait.matchup_logits" else 1,
        )
        for key, chunks in cols.items()
    } | {"greedy": np.array(greedy, np.int16)}


def oracle_state(t, view, model):
    from vlm_rl.envs.mahjong import wu_table
    from vlm_rl.envs.mahjong.policy import FACE, PLAIN_FACE

    codes = PLAIN_FACE if view.game_type & 2 else FACE
    hidden = np.zeros((3, 14), np.uint8)
    for j in range(3):
        hand = t.board.players[(view.seat + j + 1) % 4].hand
        hidden[j, : len(hand)] = [codes[i] for i in hand]
    return hidden, wu_table.oracle_snapshot(t) if model.oracle_forecast else None


def replay(data, name, side, model, batch, oracle=False, progress=None):
    """Rebuild both lineups, including the rival's own public decision problem."""
    from experiments import mahjong_arena_discards as tiles
    from experiments.mahjong_pairs import play_match
    from play.mahjong.table import Table
    from vlm_rl.envs.mahjong import (
        discard_calls,
        dora_forecast,
        event_forecast,
        safety,
        turn_forecast,
    )
    from vlm_rl.envs.mahjong import hand_forecast as hf
    from vlm_rl.envs.mahjong import opponents as op

    match = data["match"]
    seed = match["seed"]
    wu_seats = [(s == match["focal"]) == (side == "ppo") for s in range(4)]

    def owner(seat):
        return "WU" if wu_seats[seat] else name

    counts = {s: Counter() for s in ("WU", name)}
    selected = defense.scan(data, owner, counts, both=True)
    positions, views, labels, features = [], [], [], defaultdict(list)
    privileged = [] if oracle else None
    stats = {s: tiles.new_stats() for s in counts}
    prior = {}

    # Resolve future targets from the same hand only, including forced moves.
    class AuditTable(Table):
        index = 0

        def deal(self):
            if progress:
                progress(f"패보 재생  {self.index:,}/{len(data['moves']):,}수")
            super().deal()
            self.follow = turn_forecast.Timeline()
            self.follow.start(self.board)
            self.pending = None
            self.first = len(views)

        def play(self, index):
            i = self.index
            self.index += 1
            row = data["moves"][i]
            seat = self.turn
            kind = self.choices[index].kind
            discard = kind in ("discard", "riichi")
            self.pending = discard_calls.observe(self.pending, seat, kind)
            if not row["forced"]:
                v = self.observation
                key = len(views)
                views.append(v)
                if oracle:
                    privileged.append(oracle_state(self, v, model))
                self.follow.record(key, seat, discard)
                order = [(seat + j) % 4 for j in (1, 2, 3, 0)]
                risks = safety.face_safety(v)[order]
                features["safe"].append(risks)
                features["reached"].append([v.seats[s].reached for s in order])
                features["last_discard"].append(
                    [
                        v.seats[s].discards[-1] // 4 if v.seats[s].discards else -1
                        for s in order
                    ]
                )
                features["open_hand"].append(
                    [any(m[0] != "ankan" for m in v.seats[s].melds) for s in order]
                )
                features["discard_count"].append(
                    [len(v.seats[s].discards) for s in order]
                )
                hand = np.full((4, 14), -1, np.int16)
                for j, s in enumerate(order):
                    tiles_s = self.board.players[s].hand
                    hand[j, : len(tiles_s)] = tiles_s
                features["actual.hands"].append(hand)
                if getattr(model, "dora_profiles", False):
                    features["actual.bonus"].append(
                        dora_forecast.target(self.board, v)[1:]
                    )
                y = None
                yaku = np.zeros((3, 14), np.int64)
                if v.choices[0].kind == "discard":
                    y = op.discard_targets(
                        self.board,
                        v,
                        points=True,
                        public_players=True,
                        calls=True,
                        opponent_tiles=True,
                        rank_changes=True,
                        turn_forecasts=True,
                    )
                    # Include other legal cuts, not only the yaku that ended up
                    # winning. Match discard_targets' first single-winner offer.
                    for j, slot in zip(*np.where(y[:3, 35:49] == 1), strict=True):
                        offer = self.board.compute_agari_availables(
                            order[j], seat, v.hand[slot], "ron"
                        )[0]
                        yaku[j, slot] = sum(1 << int(k) for k in set(offer[4]))
                    if discard:
                        tile = row["action"][1]
                        self.pending = discard_calls.begin(y, seat, v.hand.index(tile))
                labels.append(y)
                features["actual.ron_yaku"].append(yaku)
                winners = []
                style = None
                first = np.full((3, 34), -1, np.int8)
                if i in selected:
                    threats, style, winners = selected[i]
                    if y is None or threats != {
                        s for s in order[:3] if v.seats[s].reached
                    }:
                        raise ValueError(f"changed discard or riichi at move {i}")
                    old = prior.pop((row["deal"], seat), None)
                    tiles.record(
                        stats[owner(seat)], v, tile // 4, threats, winners, before=old
                    )
                    if not threats and kind == "discard":
                        prior[row["deal"], seat] = (v, tile)
                    if old is not None and len(threats) == 1:
                        target = next(iter(threats))
                        j = order.index(target)
                        prev, thrown = old
                        original = safety.face_safety(prev)[target]
                        kept = set(prev.hand).difference([thrown]).intersection(v.hand)
                        faces = {
                            a.tiles[0] // 4 for a in v.choices if a.kind == "discard"
                        }
                        for f in {t // 4 for t in kept} & faces:
                            if not original[f]:
                                first[j, f] = risks[j, f]
                features["actual.new_safe"].append(first)
                positions.append(
                    {
                        "move": i,
                        "hand": list(map(int, v.hand)),
                        "choices": [[c.kind, *map(int, c.tiles)] for c in v.choices],
                        "scores": list(map(int, v.scores)),
                        "dealer": int(v.dealer),
                        "indicators": list(map(int, v.indicators)),
                        "remaining": v.remaining,
                        "wu": wu_seats[seat],
                        "voluntary": i in selected,
                        "style": style,
                        "winners": winners,
                    }
                )
            super().play(index)
            if discard:
                p = self.board.players[seat]
                self.follow.advance(
                    seat,
                    p.waiting_type,
                    declared=kind == "riichi",
                    reached=p.is_reached,
                )
            if self.phase != "play":
                by_seat = {w["seat"]: w for w in self.result["wins"]}
                concealed = [
                    event_forecast.concealed_code(by_seat.get(s)) for s in range(4)
                ]
                outcomes = []
                for s in range(4):
                    w = by_seat.get(s)
                    if w is None:
                        outcomes.append((0, *([-1] * len(hf.SINGLE_GOALS)), -1, -1, -1))
                        continue
                    goals = hf.goals(w)
                    code = event_forecast.settled(w, goals, self.board)
                    outside = bool((code >> 14) & 3)
                    suit = -1
                    if goals[5] or goals[6]:
                        pl = self.board.players[s]
                        sets = [
                            ts
                            for groups in (
                                pl.chis,
                                pl.pons,
                                pl.ankans,
                                pl.chakans,
                                pl.daiminkans,
                            )
                            for ts in groups
                        ]
                        suits = {
                            t // 36
                            for t in [
                                *w["concealed"],
                                w["tiles"][0],
                                *(t for ts in sets for t in ts),
                            ]
                            if t < 108
                        }
                        if len(suits) == 1:
                            suit = next(iter(suits))
                    outcomes.append(
                        (1, *goals[: len(hf.SINGLE_GOALS)], code, outside, suit)
                    )
                bonuses = {
                    s: [dict(w["yaku"]).get(i, 0) for i in (52, 54)]
                    for s, w in by_seat.items()
                }
                for k in range(self.first, len(views)):
                    s = views[k].seat
                    order = [(s + j) % 4 for j in (1, 2, 3, 0)]
                    features["actual.outcomes"].append([outcomes[a] for a in order])
                    features["actual.yakuman"].append(
                        [
                            int(a in by_seat and by_seat[a]["limit"] == 5)
                            for a in order[:3]
                        ]
                    )
                    features["actual.concealed"].append(
                        [concealed[a] for a in order[:3]]
                    )
                    if getattr(model, "dora_profiles", False):
                        features["actual.win_bonus"].append(
                            [bonuses.get(a, (0, 0)) for a in order[:3]]
                        )
                    features["actual.pinfu"].append(
                        [
                            int(a in by_seat and 7 in dict(by_seat[a]["yaku"]))
                            for a in order[:3]
                        ]
                    )
                    future = [self.follow.future(k, a) for a in order]
                    features["actual.turn"].append(future)
                    if labels[k] is not None:
                        labels[k][:, op.TURNS] = future
                        labels[k][:, op.STAGE] = [
                            self.follow.offsets[k][1][a] for a in order
                        ]

    game = play_match(AuditTable((), seed, 169), seed, 0, data["moves"], None, None)
    if game["scores"] != match["scores"] or len(game["rounds"]) != len(match["rounds"]):
        raise ValueError("replay settlement mismatch")
    for hand, old in zip(game["rounds"], match["rounds"], strict=True):
        for k in ("wall", "scores", "wins", "delta"):
            if json.loads(json.dumps(hand[k])) != old[k]:
                raise ValueError(f"replay mismatch in {k}")
    missing = np.full_like(next(y for y in labels if y is not None), -1)
    results = predict(model, views, batch, oracle=privileged, progress=progress)
    return dict(
        game=encoded(data),
        positions=encoded(positions),
        owners=np.array(wu_seats),
        labels=np.stack([missing if x is None else x for x in labels]),
        stats=encoded({"counts": counts, "discards": stats}),
        **{k: np.array(v) for k, v in features.items()},
        **results,
    )


def _games(args):
    from experiments import mahjong_wu_review as review

    digest = None
    for name in dict.fromkeys(args.opponents or ["mahjax", "epsilon"]):
        folder = args.arena / name
        cfg = review.read(folder / "config.json")
        match = review.read(folder / "comparison.json")
        meta = review.read(folder / "paired.json")
        info = match["A"]
        if (
            cfg.get("checkpoint") != info["sha256"]
            or cfg.get("game_type", 169) != 169
            or cfg.get("rules", "tenhou") != "tenhou"
        ):
            raise ValueError(f"{name} 아레나 설정 또는 체크포인트 불일치")
        if (
            meta["pairs"] != len(meta["seeds"])
            or match.get("pairs", meta["pairs"]) != meta["pairs"]
        ):
            raise ValueError("paired.json and comparison.json disagree")
        if digest and digest != info["sha256"]:
            raise ValueError("서로 다른 모델의 대결입니다. 별도 폴더에 저장하세요.")
        digest = info["sha256"]
        bot = cfg["opponent"]
        review.name(bot)
        if bot == "ppo":
            raise ValueError("expected a paired WU matchup")
        items = meta["seeds"][: args.pairs or None]
        if len({x["seed"] for x in items}) != len(items):
            raise ValueError("duplicate paired seed")
        for item in items:
            for side in ("ppo", bot):
                seed = item["seed"]
                src = folder / f"{seed}-{side}.json"
                identity = {
                    "version": VERSION,
                    "model": digest,
                    "opponent": name,
                    "side": side,
                    "bot": bot,
                    "seed": seed,
                    "focal": item["focal"],
                    "oracle": args.oracle,
                }
                dest = args.out / name / f"{seed}-{side}.npz"
                yield src, dest, identity, info


def _checkpoint(args, info):
    from experiments import mahjong_wu_review as review

    paths = (
        [args.model] if args.model else [Path(info["path"]), args.arena / "model.pt"]
    )
    for parent in (args.arena.parent, args.arena.parent.parent):
        if (parent / "run.json").exists():
            if "path" in info:
                paths.append(parent / "models" / Path(info["path"]).name)
            paths.extend(sorted((parent / "review").glob("*/model.pt")))
    for path in paths:
        if path.is_file() and review.digest(path) == info["sha256"]:
            return path
    raise ValueError(
        f"대결 당시 가중치 필요  --model model.pt  SHA256 {info['sha256']}"
    )


def _load_model(path, device, oracle):
    from experiments.mahjong_mixed import load

    model = load(path).to(device)
    if not model.decision_tokens or (oracle and model.central is None):
        raise ValueError("WU만 지원합니다. --oracle은 VRPO 전용입니다.")
    return model


def _record_game(job, model, batch, *, trace=False):
    src, dest, identity = job
    start = monotonic()
    last = start
    shown = set()

    def progress(label):
        nonlocal last
        stage = label.split("  ")[0]
        if trace and (stage not in shown or monotonic() - last >= 10):
            last = monotonic()
            shown.add(stage)
            print(f"패보 분석  {dest.stem}  {label}  +{last - start:.0f}초", flush=True)

    data = src.read_bytes()
    game = json.loads(data)
    if any(game["match"][k] != identity[k] for k in ("seed", "focal")):
        raise ValueError(f"paired seat mismatch in {src}")
    meta = {**identity, "game_sha256": hashlib.sha256(data).hexdigest()}
    from vlm_rl.envs.mahjong import wt_kernels

    with wt_kernels.trace(progress):
        result = replay(
            game, meta["opponent"], meta["side"], model, batch, meta["oracle"], progress
        )
    replayed = monotonic()
    progress("압축 저장")
    pack(dest, meta=encoded(meta), **result)
    return replayed - start, monotonic() - replayed


def _init_worker(devices, path, oracle):
    # Each spawned process owns one model for its lifetime. No CUDA IPC.
    global _worker_model
    import torch

    device = devices.get()
    torch.set_num_threads(1)
    if device.startswith("cuda"):
        torch.cuda.set_device(device)
    _worker_model = _load_model(path, device, oracle)


def _worker_game(job, batch, trace):
    faulthandler.dump_traceback_later(120)
    try:
        return _record_game(job, _worker_model, batch, trace=trace)
    finally:
        faulthandler.cancel_dump_traceback_later()


def _parallel(jobs, devices, path, args):
    import multiprocessing
    from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait

    ctx = multiprocessing.get_context("spawn")
    available = ctx.SimpleQueue()
    for device in devices:
        available.put(device)
    queue = iter(jobs)
    active = {}
    try:
        with ProcessPoolExecutor(
            len(devices),
            mp_context=ctx,
            initializer=_init_worker,
            initargs=(available, path, args.oracle),
        ) as pool:
            # Bound the in-flight work so an interruption never drains the full audit.
            while True:
                while len(active) < len(devices):
                    job = next(queue, None)
                    if job is None:
                        break
                    active[
                        pool.submit(_worker_game, job, args.batch, job is jobs[0])
                    ] = job
                if not active:
                    break
                done, _ = wait(active, timeout=10, return_when=FIRST_COMPLETED)
                if not done:
                    print(
                        f"패보 분석 중  {len(active)}반장  {next(iter(active.values()))[0].name}",
                        flush=True,
                    )
                for task in done:
                    job = active.pop(task)
                    yield job, task.result()
    finally:
        available.close()


def record(args, *, jobs=None, resolve=None, upgrade=False):
    from experiments import mahjong_wu_review as review

    print(f"패보 분석  원본·체크포인트·기존 기록 확인  {args.arena}", flush=True)
    pending = []
    reused = 0
    path = None
    for src, dest, identity, info in _games(args) if jobs is None else jobs:
        if dest.exists():
            with np.load(dest, allow_pickle=False) as a:
                meta = read(a, "meta")
                expected = {**identity, "game_sha256": review.digest(src)}
                if meta == expected:
                    if not (
                        getattr(args, "require_shape", False)
                        and "actual.shape" not in a
                    ):
                        reused += 1
                        continue
                # Only replace matching games lacking requested oracle data.
                elif not (
                    upgrade
                    and identity["oracle"]
                    and meta == {**expected, "oracle": False}
                ):
                    raise ValueError(
                        f"기존 분석과 입력 불일치  {dest}  다른 --out을 지정하세요."
                    )
        if path is None:
            path = resolve() if resolve else _checkpoint(args, info)
        pending.append((src, dest, identity))
    total = reused + len(pending)
    print(
        f"패보 분석  총 {total:,}반장  재사용 {reused:,}  남은 {len(pending):,}",
        flush=True,
    )
    if not pending:
        return

    count = min(getattr(args, "workers", 1), len(pending))
    if args.device == "cuda":
        import torch

        print("패보 분석  CUDA 장치 확인", flush=True)
        visible = torch.cuda.device_count()
        if visible < count:
            raise ValueError(f"CUDA 장치 {visible}개가 보입니다. 요청 {count}개")
        devices = [f"cuda:{i}" for i in range(count)]
    else:
        devices = ["cpu"] * count
    print(
        f"분석 시작  {args.device} × {count}  배치 {args.batch}  오라클 {args.oracle}  첫 실행에 CPU 피처 컴파일 포함",
        flush=True,
    )
    start = last = monotonic()
    if count == 1:
        model = _load_model(path, devices[0], args.oracle)
        completed = (
            (job, _record_game(job, model, args.batch, trace=job is pending[0]))
            for job in pending
        )
    else:
        completed = _parallel(pending, devices, path, args)
    for i, ((_, dest, info), (seconds, write)) in enumerate(completed, 1):
        if __name__ == "__main__":
            faulthandler.dump_traceback_later(120)
        now = monotonic()
        if i != 1 and i != len(pending) and now - last < 5:
            continue
        last = now
        left = (now - start) * (len(pending) - i) / i
        eta = f"  잔여 약 {left / 60:.1f}분" if count <= i < len(pending) else ""
        print(
            f"패보 분석  {reused + i:,}/{total:,}반장  경과 {now - start:.0f}초{eta}  "
            f"{info['opponent']} {dest.stem}  재생·추론 {seconds:.1f}초  저장 {write:.1f}초",
            flush=True,
        )


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    modes = p.add_subparsers(dest="mode", required=True)
    rec = modes.add_parser(
        "record", help="replay paired arena files into one NPZ per hanchan"
    )
    rec.add_argument("--arena", type=Path, required=True)
    rec.add_argument(
        "--model", type=Path, help="matching .pt if the original checkpoint moved"
    )
    rec.add_argument("--device", choices=("cpu", "cuda"))
    parallel = rec.add_mutually_exclusive_group()
    parallel.add_argument("--gpus", type=int, help="use CUDA with one process per GPU")
    parallel.add_argument(
        "--workers", type=int, default=1, help="processes (one per device on CUDA)"
    )
    rec.add_argument("--batch", type=int, default=128)
    rec.add_argument(
        "--oracle",
        action="store_true",
        help="also save VRPO value and four-seat action Q",
    )
    report = modes.add_parser(
        "summary", help="read complete pairs without re-running WU"
    )
    for cmd in (rec, report):
        cmd.add_argument("--out", type=Path, required=True, help="archive directory")
        cmd.add_argument("--opponents", nargs="+")
        cmd.add_argument(
            "--pairs",
            type=int,
            default=0,
            help="limit paired seeds per opponent (0 = all)",
        )
    report.add_argument(
        "--section",
        nargs="+",
        choices=[
            "defense",
            "situations",
            "diagnosis",
            "safety",
            "predictor",
            "river",
            "meld",
            "yaku",
            "all",
        ],
        default=["defense"],
    )
    report.add_argument(
        "--group",
        choices=[
            "all",
            "riichi",
            "unconfirmed",
            "no_safe",
            "fold",
            "no_safe_fold",
            "bypass",
            "confirmed",
            "quiet",
            "declare",
            "chase",
            "first_riichi",
            "dama_choice",
        ],
        default="all",
    )
    report.add_argument(
        "--target",
        choices=["all", "rival", "wu", "riichi", "open", "closed"],
        default="all",
        help="seat filter for prediction summaries",
    )
    report.add_argument(
        "--web-device",
        choices=("cpu", "cuda"),
        help="include diagnosis and replay web Thrown 0 on both players' turns (needs its local weights)",
    )
    report.add_argument("--report", type=Path)
    args = p.parse_args()
    if args.mode == "record":
        if args.gpus is not None:
            if args.device == "cpu":
                p.error("--gpus requires CUDA")
            args.device, args.workers = "cuda", args.gpus
        args.device = args.device or "cpu"
        if args.workers < 1:
            p.error("worker or GPU count must be positive")
    if args.pairs < 0 or getattr(args, "batch", 1) < 1:
        p.error("invalid pair count or batch size")
    if args.opponents and any(
        not s or not s.replace("-", "").replace("_", "").isalnum()
        for s in args.opponents
    ):
        p.error("invalid opponent name")
    if getattr(args, "report", None) and args.report.exists():
        p.error(f"{args.report} already exists")
    return args


def main():
    args = parse_args()
    if args.mode == "record":
        faulthandler.dump_traceback_later(120)
        try:
            record(args)
        finally:
            faulthandler.cancel_dump_traceback_later()
    else:
        from experiments.mahjong_wu_audit_report import summarize

        summarize(args, VERSION)


if __name__ == "__main__":
    main()
