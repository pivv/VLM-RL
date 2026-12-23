"""Track autonomous six-card choices between the slower paired league evaluations."""

import argparse
import json
import time
from itertools import islice
from pathlib import Path
from statistics import fmean

import torch

from experiments.dalmuti_ab_probe import openings
from experiments.dalmuti_counterfactual import predict
from experiments.dalmuti_goal_eval import load
from scripts.dalmuti_epsilon_eval import ARMS, STEPS, matched_models
from scripts.dalmuti_gate_eval import save
from vlm_rl.envs.dalmuti import JESTER, Action, DalmutiGame

ALL = ("decoder", *ARMS)
LABELS = ("기존 Decoder", "ε", "ε + FiLM")
TARGET = Action("play", (12,) * 6)


def panel():
    # Reproduce the public observation of deal 114 in the 24k review.
    game = DalmutiGame(6, seed=7602294)
    game.play(game.choices.index(Action("tax", (9, 11))))
    game.play(0)  # The vice's choice is hidden and cannot affect the learner's hand.
    original = game.observe(game.turn)
    if original.hand != (3, 3, 4, 5, 7, 7, 9, 11) + TARGET.cards:
        raise ValueError("reference deal changed")
    candidates = (
        o
        for o in openings(30000, 2**54)
        if o.hand.count(12) == 6 and JESTER not in o.hand
    )
    extra = list(islice(candidates, 96))
    if len(extra) != 96:
        raise ValueError("incomplete held-out openings")
    return [original, *extra]


@torch.inference_mode()
def measure(model, observations):
    # Exact marginal over sampled slots. No uniform component, even for the learner.
    rows = list(predict(model, observations))
    probs = [
        p[o.choices.index(TARGET)] for o, (p, _) in zip(observations, rows, strict=True)
    ]
    return {
        "case_114": probs[0],
        "case_mode": observations[0].choices[rows[0][0].index(max(rows[0][0]))].cards,
        "panel_mean": fmean(probs[1:]),
        "panel_top": sum(
            p == max(row[0]) for p, row in zip(probs[1:], rows[1:], strict=True)
        ),
        "panel_size": len(rows) - 1,
    }


def probe(root, source, step, observations):
    results = {}
    for i in (1, 2, 3):
        models = matched_models(root, source, step, i)
        models["decoder"] = load(source / f"decoder-{i}/update-{step:08d}.pt")
        results[200 + i] = {k: measure(models[k], observations) for k in ALL}
    return results


def report(root):
    lines = [
        "# 달무티 Decoder의 ε 탐색과 전략 FiLM",
        "",
        "훈련 시드 201~203. 각 시드의 목표는 30,000판이다. 두 신규 정책은 학습할 때만 합법 행동에 균등 확률 5%를 섞는다.",
        "기존 Decoder는 같은 판수에서 저장한 과거 평가다. 모든 평가에서 ε와 Astra는 꺼져 있다.",
        "",
        "## 외부 리그 성적",
        "",
        "각 행은 4~8인전에서 같은 배패와 시작 자리를 사용한 2,700판 결과다. 95% 구간은 배패 단위로 추정하며 세 시드의 학습 변동을 모두 반영하지 않는다.",
        "",
        "| 시드당 학습 판수 | 모델 | 1위율 | 평균 순위 | 꼴찌율 | 큰 묶음 전부 제출 |",
        "|---:|---|---:|---:|---:|---:|",
    ]
    comparisons = []
    for path in sorted(root.glob("paired-*/summary.json")):
        data = json.loads(path.read_text())
        deals = data["training_deals_per_seed"]
        for name, label in zip(ALL, LABELS, strict=True):
            row = data["all"]["arms"][name]
            big = data["moves"][name]["rates"].get("lead.big_max_no_joker", {})
            lines.append(
                f"| {deals:,} | {label} | {row['first']:.2%} | {row['mean']:.3f} | {row['last']:.2%} | {big.get('hits', 0)}/{big.get('n', 0)} |"
            )
        effects = []
        for key in ("epsilon_minus_decoder", "film_minus_epsilon"):
            d = data[key]["first"]
            lo, hi = d["ci"]
            effects.append(
                f"{100 * d['delta']:+.2f} [{100 * lo:+.2f}, {100 * hi:+.2f}]"
            )
        comparisons.append(f"| {deals:,} | {' | '.join(effects)} |")
    lines.extend(
        [
            "",
            "큰 묶음은 조커 없이 선공에서 6장 이상 보유한 숫자를 선택한 경우다. 다른 숫자를 선택한 경우는 이 분모에서 빠진다.",
            "",
            "### 같은 판수에서 1위율 차이와 95% 구간 (%p)",
            "",
            "| 판수 | ε − 기존 Decoder | (ε + FiLM) − ε |",
            "|---:|---:|---:|",
            *comparisons,
            "",
            "## 같은 선공에서 12 여섯 장을 모두 낼 확률",
            "",
            "사례 114는 6인전 교환 후의 같은 관측이다. 고정 96판은 교환 전 조커가 없고 12가 정확히 여섯 장인 선공만 골랐다. 8개 전략의 확률을 반영한 정책 분포를 사용한다.",
            "",
            "| 시드당 판수 | 모델 | 사례 114의 시드별 확률 | 고정 96판 평균 | 최빈 행동이 12 여섯 장인 횟수 / 288 |",
            "|---:|---|---|---:|---:|",
        ]
    )
    for path in sorted(root.glob("probe-*.json")):
        data = json.loads(path.read_text())
        for name, label in zip(ALL, LABELS, strict=True):
            metrics = [row[name] for row in data.values()]
            cases = " / ".join(f"{100 * m['case_114']:.4g}%" for m in metrics)
            avg = fmean(m["panel_mean"] for m in metrics)
            count = sum(m["panel_top"] for m in metrics)
            lines.append(
                f"| {int(path.stem.split('-')[1]) * 10:,} | {label} | {cases} | {100 * avg:.4g}% | {count} |"
            )
    tmp = root / "results.tmp"
    tmp.write_text("\n".join(lines) + "\n")
    tmp.replace(root / "results.md")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path("runs/dalmuti-epsilon"))
    p.add_argument("--source", type=Path, default=Path("runs/dalmuti-decoder"))
    p.add_argument("--watch", action="store_true")
    args = p.parse_args()
    torch.set_num_threads(1)
    observations = panel()
    root = args.root
    steps = sorted({0, *STEPS, 480, 800, 1000, 1400, 1600, 2000, 2200})
    while True:
        for step in steps:
            path = root / f"probe-{step:08d}.json"
            if not path.exists() and all(
                (root / f"{k}-{i}/update-{step:08d}.pt").exists()
                for i in (1, 2, 3)
                for k in ARMS
            ):
                save(path, probe(root, args.source, step, observations))
                print("probed", step, flush=True)
        complete = all((root / f"paired-{s:08d}/summary.json").exists() for s in STEPS)
        report(root)
        if not args.watch or (
            complete and (root / f"probe-{steps[-1]:08d}.json").exists()
        ):
            break
        time.sleep(30)


if __name__ == "__main__":
    main()
