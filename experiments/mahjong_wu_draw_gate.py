"""Replay WU decisions with draw forecasts masked or the whole gate bypassed."""

from collections import Counter, defaultdict

import torch

from experiments.mahjong_vs_sl import choose_greedy
from experiments.mahjong_wu_placement import replay_views, representative
from experiments.mahjong_wu_rank_audit import read_game
from experiments.mahjong_wu_riichi import threat
from vlm_rl.envs.mahjong.draw_recovery import RINSHAN
from vlm_rl.envs.mahjong.policy import FACE


def _key(choice):
    return choice.kind, tuple(sorted(FACE[t] for t in choice.tiles))


def mask_forecast(module, args):
    # Preserve the physical face, availability, plan routing, rinshan mode
    # and passage history. Hide only the packed results for each next draw.
    tokens, plans, slots, state, *details = args
    masked = torch.zeros_like(plans)
    masked[..., 3] = plans[..., 3] & (1 | RINSHAN)
    return tokens, masked, slots, state, *(None for _ in details)


def record(groups, view, actual, normal, off, model, masked=None):
    choices = view.choices
    n = len(choices)
    normal, off = normal[:n], off[:n]
    i = choose_greedy(choices, normal, model)
    j = choose_greedy(choices, off, model)
    a, b = choices[i], choices[j]
    p, q = normal.softmax(-1), off.softmax(-1)
    delta = Counter(
        n=1,
        reproduced=int(i == representative(view, actual)),
        changed=int(_key(a) != _key(b)),
        tv=float((p - q).abs().sum() * 0.5),
    )
    if masked is not None:
        masked = masked[:n]
        limited = choices[choose_greedy(choices, masked, model)]
        delta.update(
            masked_changed=int(_key(a) != _key(limited)),
            masked_tv=float((p - masked.softmax(-1)).abs().sum() * 0.5),
        )
    tags = ["전체"]
    if choices[0].kind == "discard":
        tags.append("타패")
        delta["cut"] = int(_key(a)[1] != _key(b)[1])
        if masked is not None:
            delta["masked_cut"] = int(_key(a)[1] != _key(limited)[1])
        declared = [k for k, c in enumerate(choices) if c.kind == "riichi"]
        if declared:
            tags.extend(("리치 기회", "추격" if threat(view) == "reach" else "선제"))
            # Change only the decision rule on the original output. This
            # cannot reproduce a different policy trained on joint actions.
            joint = choices[int(normal.argmax())].kind == "riichi"
            on_reach, off_reach = a.kind == "riichi", b.kind == "riichi"
            if masked is not None:
                delta["masked_reach"] = int(limited.kind == "riichi")
                delta["masked_p"] = float(masked.softmax(-1)[declared].sum())
            delta.update(
                offers=1,
                p=float(p[declared].sum()),
                off_p=float(q[declared].sum()),
                reach=int(on_reach),
                off=int(off_reach),
                joint=int(joint),
                down=int(on_reach and not off_reach),
                up=int(not on_reach and off_reach),
                joint_down=int(on_reach and not joint),
                joint_up=int(not on_reach and joint),
            )
        else:
            tags.append("리치 불가 타패")
    elif any(c.kind in ("chi", "pon", "daiminkan") for c in choices):
        tags.append("울기 기회")
    for tag in tags:
        groups[tag].update(delta)


@torch.inference_mode()
def evaluate(jobs, model, batch):
    if not getattr(model, "decision_tokens", False):
        raise ValueError("WU 34패 쯔모 게이트가 없는 모델")
    gate = model.actions.draw_encoder
    groups = defaultdict(Counter)
    calls = 0

    def bypass(module, args, output):
        # Keep input tokens, including all other forecast and safety fields.
        nonlocal calls
        calls += 1
        return args[0]

    for number, job in enumerate(jobs, 1):
        data, owners = read_game(job)
        moves = {
            i: row
            for i, row in enumerate(data["moves"])
            if owners[row["seat"]] and not row["forced"]
        }
        views = replay_views(data, moves)
        selected = []
        for view, row in zip(views, moves.values(), strict=True):
            actual = view.choices[row["index"]]
            if [actual.kind, *actual.tiles] != row["action"]:
                raise ValueError("쯔모 게이트 대조와 패보 행동 불일치")
            selected.append(row["index"])
        for start in range(0, len(views), batch):
            part = views[start : start + batch]
            normal = model.action_logits(part).float().cpu()
            # Re-encode *inside* the hook, including riichi and call previews.
            with gate.register_forward_pre_hook(mask_forecast):
                masked = model.action_logits(part).float().cpu()
            with gate.register_forward_hook(bypass):
                off = model.action_logits(part).float().cpu()
            for k, view in enumerate(part):
                record(
                    groups,
                    view,
                    selected[start + k],
                    normal[k],
                    off[k],
                    model,
                    masked[k],
                )
        if number == 1 or number % 8 == 0 or number == len(jobs):
            print(
                f"  쯔모 게이트 대조  {number}/{len(jobs)}반장  {groups['전체']['n']:,}결정",
                flush=True,
            )
    if groups and not calls:
        raise ValueError("쯔모 게이트가 실행되지 않아 대조할 수 없습니다")
    return dict(groups)
