"""Public blackjack context for Astra, also usable as a local request preview."""

import argparse
import json

from vlm_rl.envs.blackjack import ACTIONS, NAMES, Blackjack, RoundView, score
from vlm_rl.intervention import Request
from vlm_rl.rollout import PolicyStep

RULES = (
    "Cards are drawn with replacement. Ace=1 or 11, face cards=10. Bust above 21. "
    "Dealer peeks with ace or ten and stands on soft 17. Insurance is offered before the ace peek. "
    "A normal decision after a peek means no dealer natural. "
    "Original two-card blackjack pays 3:2, ties push, other wins pay even money. "
    "Double on any two cards including after splits, drawing one final card for twice the stake. "
    "Split two equal values into up to four hands, playing left to right against one dealer. "
    "Split aces take one card each without resplitting. Split 21 pays even money. "
    "Late surrender forfeits half the original stake on the unsplit starting hand. "
    "Insurance costs 0.5 and pays 2:1 if the dealer has blackjack."
)


def public_state(view: RoundView):
    total, soft = score(view.hands[view.active])
    return {
        "dealer_upcard": view.upcard,
        "hands": view.hands,
        "stakes": view.bets,
        "active_index_zero_based": view.active,
        "active_total": total,
        "soft": soft,
        "insured": view.insured,
        "legal_actions": [NAMES[a] for a in view.legal],
    }


def prompt(request: Request) -> str:
    if isinstance(request.observation, RoundView):
        context = {
            "game": "blackjack",
            "objective": "Maximize expected net profit for the whole round in original stake units, summed across hands and insurance.",
            "rules": RULES,
            "trajectory": [
                {
                    "state": public_state(s.obs),
                    "action": NAMES[s.action],
                    "reward": s.reward,
                }
                for s in request.history
            ],
            "current": public_state(request.observation),
            "horizon": request.horizon,
            "instruction": "Check legal actions, stakes and payouts. Compare expected net profits internally. Pick a legal first action. Subsequent actions are open-loop, before seeing new cards. The RL policy resumes after the plan.",
        }
        return json.dumps(context, separators=(",", ":"))
    # Preserve the original basic prompt for the recorded two-action experiment.
    total, dealer, soft = request.observation
    return (
        "Simulated blackjack with replacement. Hit or stand only. Dealer stands on soft 17. "
        "Win +1, push 0, loss -1, no natural bonus. Ace is 1 or 11. "
        f"Player total {total}, usable ace {bool(soft)}, dealer upcard {dealer} (1=ace). "
        "The policy resumes after the proposed actions if play continues."
    )


def make_guide(standard, calls):
    from vlm_rl.astra import AstraGuide

    return AstraGuide(
        prompt,
        ACTIONS if standard else {"stand": 0, "hit": 1},
        max_calls=calls,
        legal_actions=(lambda obs: obs.legal) if standard else None,
        strategy=standard,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Preview a standard Astra payload locally, without making an API call."
    )
    parser.add_argument("--seed", type=int, default=938)
    parser.add_argument("--prefix", nargs="*", choices=list(ACTIONS), default=[])
    parser.add_argument("--horizon", type=int, choices=[1, 2], default=1)
    args = parser.parse_args()
    env = Blackjack()
    current = env.reset(args.seed)
    history = []
    for name in args.prefix:
        action = ACTIONS[name]
        if not env.valid_action(action):
            parser.error(f"illegal prefix action {name}")
        result = env.step(action)
        if result.done:
            parser.error("prefix ended the round")
        history.append(PolicyStep(current, action, result.reward, 0.0, 0.0))
        current = result.observation
    guide = make_guide(True, 1)
    request = Request(current, tuple(history), args.horizon)
    print(json.dumps(guide.payload(request), indent=2))
