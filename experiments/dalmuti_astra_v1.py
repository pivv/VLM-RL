"""Reconstruct the original 100-case experiment for offline hash-checked replay."""

import torch

from experiments.astra_options import strategy_payload
from experiments.dalmuti_audit import PLANNER, RULES, compact, local, name
from vlm_rl.rollout import PolicyStep

PLAN = (
    PLANNER
    + """
Cases are independent. Use only a b from that case's allowed_b, and copy
the exact action string from legal_actions at b. Give one result per id.
Minimize the duration required for your goal. Use no private information.
Use a short sentence each for goal and handoff."""
)
EXECUTE = """Each observation follows its plan's first move in an independent
deal. Follow plan_index. Judge the original handoff condition using the
new public state and the learner's own cards. If the plan is satisfied or
obsolete, or PPO can safely finish, release=true BEFORE this decision.
A fresh PPO move is then sampled and there is no further intervention.
The shown ppo is only an example. Otherwise set release=false to make your
own best legal move toward the goal. Always copy one exact action from
this row's legal list even if releasing. One result per id."""


def body(kind, items):
    return strategy_payload(
        kind,
        items,
        rules=RULES,
        instructions=PLAN if kind == "window" else EXECUTE,
        explained=False,
    )


def review(original, segment, entropy, support):
    case = local(original, segment, entropy)
    case["signals"].update(support)
    case["allowed_b"] = [
        i
        for i, x in enumerate(case["trajectory"])
        if i <= case["candidate"] and len(x["legal_actions"]) > 1
    ]
    return case


def requests(model, pending, depth):
    torch.manual_seed(84139 + depth)
    proposals = model.act_batch([r.obs for r in pending])
    items = []
    for run, (a, lp, v) in zip(pending, proposals, strict=True):
        obs = run.obs
        row = compact(PolicyStep(obs, a, 0, lp, v / (len(obs.order) - 1)))
        row["legal"] = row.pop("legal_actions")
        row["ppo"] = row.pop("played")
        row.pop("r")
        row["guided_moves"] = [name(s.obs.choices[s.action]) for s in run.moves]
        items.append({"plan": run.plan, "state": row})
    return items
