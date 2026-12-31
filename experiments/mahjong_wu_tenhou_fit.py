"""Supervise the existing WU public reader on logged discards only."""

import random

import torch
from torch.utils.data import DataLoader, Dataset

from experiments import mahjong_tenhou_source as source
from experiments.mahjong_style_joint import stack
from experiments.mahjong_wu_diagnostics import Predictions
from experiments.mahjong_wu_tenhou_rows import Hand, xml_rows
from vlm_rl.envs.mahjong import opponents, vrpo, wt_batch


class Games(Dataset):
    def __init__(self, files, games, samples, seed):
        self.files, self.games = files, games
        self.samples, self.seed = samples, seed
        self.connections = {}

    def __len__(self):
        return len(self.games)

    def __getitem__(self, index):
        i, key = self.games[index]
        if i not in self.connections:
            db = source.connect(self.files[i])
            self.connections[i] = db, source.table(db)
        db, table = self.connections[i]
        blob = source.fetch(db, table, key)
        # Independent of worker count, batch boundaries and validation size.
        return list(xml_rows(blob, self.samples, random.Random(f"{self.seed}/{key}")))


def unbatched(rows):
    return rows


def batches(files, games, args, size):
    data = Games(files, games, args.samples, args.seed)
    loader = DataLoader(
        data,
        batch_size=None,
        num_workers=args.workers,
        collate_fn=unbatched,
        multiprocessing_context="spawn" if args.workers else None,
    )
    buffer = []
    try:
        for game in loader:
            buffer.extend(game)
            while len(buffer) >= size:
                yield stack(buffer[:size])
                del buffer[:size]
        if buffer:
            yield stack(buffer)
    finally:
        for db, _ in data.connections.values():
            db.close()


@torch.no_grad()
def selfplay(model, n, seed):
    """Sample the original policy once. Both readers see identical WU states."""
    from play.mahjong.table import Table

    gen = torch.Generator().manual_seed(seed)
    tables = [(Table((), seed + i, 169), Hand()) for i in range(n)]
    rows = []
    reservoir = []
    rng = random.Random(seed)
    seen = 0
    completed = 0
    with wt_batch.feature_backend("cpu"):
        while tables:
            views = [t.observation for t, _ in tables]
            logits = model(model._inputs(views), actor_only=True)[0]
            chosen = torch.multinomial(
                logits.float().cpu().softmax(-1), 1, generator=gen
            )
            pending = []
            for (table, trace), idx in zip(
                tables, chosen.flatten().tolist(), strict=True
            ):
                action = table.choices[idx]
                if len(table.choices) > 1:
                    seen += 1
                    j = rng.randrange(seen) if seen > 512 else seen - 1
                    if j < len(reservoir):
                        reservoir[j] = table.observation
                    elif j < 512:
                        reservoir.append(table.observation)
                if action.kind in ("discard", "riichi"):
                    trace.cut(
                        table.board,
                        table.observation,
                        action.tiles[0],
                        action.kind == "riichi",
                        True,
                    )
                else:
                    trace.call(table.turn, action.kind)
                table.play(idx)
                if table.phase == "play":
                    pending.append((table, trace))
                else:
                    wins = []
                    for w in table.result["wins"]:
                        seat = w["seat"]
                        payer = w.get("from", seat)
                        paid = (
                            sum(w["payments"])
                            if payer == seat
                            else w["payments"][payer]
                        )
                        wins.append((seat, payer, paid // 100))
                    rows.extend(trace.finish(table.scores(), wins))
                    completed += 1
                    if table.phase == "round":
                        table.deal()
                        pending.append((table, Hand()))
                    if completed % n == 0:
                        print(
                            f"WU 원본 검증 대국  {completed:,}국  {len(rows):,}타",
                            flush=True,
                        )
            tables = pending
    return [stack(rows[i : i + 128]) for i in range(0, len(rows), 128)], reservoir


@torch.no_grad()
def choices(model, views, size):
    """Replay identical choices and compare the 34 projections just before addition."""
    from experiments.mahjong_vs_sl import choose_greedy

    actions, projections = [], []

    def capture(_layer, _inputs, output):
        projections.append(output.detach().float().cpu())

    hook = model.actor_latent.faces.register_forward_hook(capture)
    try:
        with wt_batch.feature_backend("cpu"):
            for start in range(0, len(views), size):
                part = views[start : start + size]
                logits = model(model._inputs(part), actor_only=True)[0].float().cpu()
                for v, scores in zip(part, logits, strict=True):
                    idx = choose_greedy(v.choices, scores[: len(v.choices)], model)
                    actions.append(idx)
    finally:
        hook.remove()
    return actions, torch.cat(projections)


def changes(views, before, after):
    old, x = before
    new, y = after
    cosine = torch.nn.functional.cosine_similarity(x, y, dim=-1).mean().item()
    count = reach = switched = 0
    for v, i, j in zip(views, old, new, strict=True):
        count += i != j
        if any(c.kind == "riichi" for c in v.choices):
            reach += 1
            switched += (v.choices[i].kind == "riichi") != (
                v.choices[j].kind == "riichi"
            )
    return {
        "n": len(views),
        "changed": count,
        "riichi": reach,
        "switched": switched,
        "face_cosine": cosine,
    }


def predict(model, batch):
    state, tokens, riichi, river, safety, legal, slot, linked, widths = (
        x.to(next(model.parameters()).device) for x in batch
    )
    tokens = tokens.long()
    pred = model.discard_observers(state, tokens, None, riichi, river, safety)
    return pred, state, tokens, safety, legal, slot, linked, widths.long().unbind(1)


@torch.no_grad()
def score(model, data):
    meter = Predictions()
    model.eval()
    for batch in data:
        pred, state, tokens, _, legal, slot, linked, shapes = predict(model, batch)
        choices = legal.new_zeros((*legal.shape, 3))
        choices[..., 0] = legal
        choices[..., 2] = torch.arange(1, 15, device=legal.device)
        meter.add(
            pred,
            linked,
            None,
            (state, tokens, choices),
            slot,
            river_reader=model.opponents.tiles
            if model.opponents.river_risk is not None
            else None,
            shape_labels=shapes,
        )
    return meter.report()


def fit(model, data, config, lr):
    params = []
    for name, p in model.named_parameters():
        p.requires_grad_(vrpo._opponent_predictor(name))
        if p.requires_grad:
            params.append(p)
    optimizer = torch.optim.Adam(params, lr=lr)
    model.train()
    rows = steps = 0
    total = 0.0
    for batch in data:
        optimizer.zero_grad(set_to_none=True)
        pred, state, _, safety, _, _, linked, shapes = predict(model, batch)
        parts = opponents.losses(
            pred[0],
            None,
            linked=linked,
            shape_labels=shapes,
            ron_safety=safety,
            declared=state[:, 5:8] > 0,
            defense_weight=config.get("wu_defense_weight", 1.0),
            ron_pair_weight=config.get("wu_ron_pair_weight", 0.0),
            public_logits=pred[1],
            count_logits=pred[2],
            profiles=pred[3],
        )
        loss = sum(parts.values())
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
        optimizer.step()
        total += loss.detach().item() * len(state)
        steps += 1
        rows += len(state)
        if steps == 1 or steps % 100 == 0:
            print(
                f"천봉 예측기  {steps:,}회  {rows:,}타  평균 손실 {total / rows:.5f}",
                flush=True,
            )
    if not rows:
        raise ValueError("no eligible training discards")
    model.eval()
    return {"rows": rows, "steps": steps, "loss": total / rows}
