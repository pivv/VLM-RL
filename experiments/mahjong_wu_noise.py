"""Paired sensitivity of the frozen riichi decision to training-time Actor inputs."""

from collections import Counter

import torch

from experiments.mahjong_vs_sl import choose_greedy
from vlm_rl.envs.mahjong import event_forecast, wt_batch
from vlm_rl.envs.mahjong.constants import PAD_HAND


def attempts(model, x):
    """Reuse the collector's deterministic draw, before any safe-tile overrides."""
    river, yaku, swap, calls = event_forecast.scales(model, x[0], x[1][:, PAD_HAND:])
    kind = torch.zeros(len(x[0]), dtype=torch.int8, device=x[0].device)
    for factor in (river, yaku, calls):
        if factor is not None:
            kind.masked_fill_((factor != 1).flatten(1).any(1), 2)
            kind.masked_fill_((factor == 0).flatten(1).any(1), 1)
    if swap is not None:
        kind.masked_fill_(swap.flatten(1).any(1), 3)
    return kind


@torch.inference_mode()
def evaluate(samples, model, rates, trials, batch, seed):
    """Replay public observations only. Never sample a new move or train the model."""
    if not hasattr(model, "event_seed") or not any(rates):
        raise ValueError("이 저장본에 활성화된 Actor 교란 설정이 없습니다.")
    results = []
    previous = model.event_training
    saved_seed = model.event_seed.item()
    try:
        with wt_batch.feature_backend("cpu"):
            for offset in range(0, len(samples), batch):
                chunk = samples[offset : offset + batch]
                views = [table.observation for table, _ in chunk]
                x = model._inputs(wt_batch.encode_batch(model, views))
                draws, types = [], []
                for k in range(trials + 1):
                    event_forecast.configure(
                        model, (*rates, seed + k - 1) if k else None
                    )
                    if k:
                        types.append(attempts(model, x))
                    draws.append(model(x, actor_only=True)[0].float())
                logits = torch.stack(draws, 1).cpu()
                kinds = torch.stack(types, 1).tolist()
                for (table, info), scores, kind in zip(
                    chunk, logits, kinds, strict=True
                ):
                    choices = table.choices
                    reach = torch.tensor([c.kind == "riichi" for c in choices])
                    probs = scores[:, : len(choices)].softmax(-1)[:, reach].sum(-1)
                    picked = [choose_greedy(choices, z, model) for z in scores]
                    declare = [choices[i].kind == "riichi" for i in picked]
                    results.append(
                        {
                            "seed": info["seed"],
                            "threat": info["threat"],
                            "recorded": choices[info["recorded"]].kind == "riichi",
                            "p": probs.tolist(),
                            "declare": declare,
                            "attempts": kind,
                        }
                    )
                print(f"교란 대조  {len(results):,}/{len(samples):,}기회", flush=True)
    finally:
        event_forecast.configure(model, previous)
        model.event_seed.fill_(saved_seed)
    return {"rows": results, "trials": trials, "rates": rates, "seed": seed}


def display(data):
    mask, noise, shuffle = data["rates"]
    by_type = [Counter() for _ in range(4)]
    print(
        f"동일 리치 기회  가림 {mask:.1%}  확신도 변경 {noise:.1%}  대기 교환 시도 {shuffle:.1%}  기회당 {data['trials']}회"
    )
    for group, label in (
        ("all", "전체"),
        ("closed", "전원 멘젠"),
        ("open", "부로 있음"),
        ("reach", "상대 리치"),
    ):
        c = Counter()
        for row in data["rows"]:
            if group != "all" and row["threat"] != group:
                continue
            base = row["declare"][0]
            c["n"] += 1
            c["matched"] += int(base == row["recorded"])
            c["clean"] += base
            c["p"] += row["p"][0]
            for p, declare, kind in zip(
                row["p"][1:], row["declare"][1:], row["attempts"], strict=True
            ):
                if group == "all":
                    tally = by_type[kind]
                    tally["n"] += 1
                    tally["change"] += abs(p - row["p"][0])
                    tally["up"] += int(declare and not base)
                    tally["down"] += int(base and not declare)
                c["total"] += 1
                c["noisy"] += declare
                c["delta"] += p - row["p"][0]
                c["change"] += abs(p - row["p"][0])
                if base != declare:
                    c["up" if declare else "down"] += 1
        n, m = c["n"], c["total"]
        if not m:
            continue
        print(
            f"{label}  선언 여부 재현 {c['matched']:,}/{n:,}  평균P {c['p'] / n:.2%}  "
            f"교란 후 Δ {100 * c['delta'] / m:+.3f}%p  평균 |Δ| {100 * c['change'] / m:.3f}%p\n  "
            f"선언율 {c['clean'] / n:.2%} → {c['noisy'] / m:.2%}  "
            f"선언→미선언 {c['down']:,}  미선언→선언 {c['up']:,} / {m:,}"
        )
    for label, c in zip(
        ("시도 없음", "가림", "확신도 변경", "대기 교환"), by_type, strict=True
    ):
        if c["n"]:
            print(
                f"{label}  {c['n']:,}회  평균 |Δ| {100 * c['change'] / c['n']:.3f}%p  "
                f"선언→미선언 {c['down']:,}  미선언→선언 {c['up']:,}"
            )
    print(
        "같은 가중치의 즉시 민감도. 교란 시도 없는 반복도 포함. 학습 누적 효과와 방총률 변화는 미측정."
    )
