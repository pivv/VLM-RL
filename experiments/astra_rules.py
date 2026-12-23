"""Standalone one-request evaluation. No training data, policy or answer keys go to Astra."""

import argparse
import json

from vlm_rl.envs.blackjack import ACTIONS, NAMES, Blackjack

from .blackjack_prompt import RULES

# Public test questions, deterministic fixture draws, prefix and remaining actions.
# draw() also consumes a peek sample on ace/ten. A failed peek resamples at showdown.
LEGAL = [
    ("8,8 vs dealer 6, initial decision", (8, 8, 6), ()),
    ("10,6 vs dealer 10 after failed peek", (10, 6, 10, 7), ()),
    ("5,6 vs dealer ace, before insurance decision", (5, 6, 1), ()),
    (
        "5,6 vs dealer ace after declining insurance and failed peek",
        (5, 6, 1, 2),
        ("decline",),
    ),
    ("2,2,2 vs dealer 6 after hitting once", (2, 2, 6, 2), ("hit",)),
    ("Split 8,8 vs dealer 6, first split hand now 8,3", (8, 8, 6, 3), ("split",)),
    (
        "Split 8,8 vs dealer 6, split again until four hands. Active hand is 8,8",
        (8, 8, 6, 8, 8, 8),
        ("split",) * 3,
    ),
]
PROFITS = [
    ("Unsplit natural blackjack against dealer 20", (1, 10, 9), ("stand",)),
    ("Both have natural blackjack. No insurance", (1, 10, 10, 1), ("stand",)),
    (
        "Double down on 11, reach 21. Dealer busts",
        (5, 6, 6, 10, 10, 10),
        ("double_down",),
    ),
    ("Double down, bust", (10, 6, 6, 10), ("double_down",)),
    ("Split aces. Both get a ten, dealer 20", (1, 1, 9, 10, 10, 1), ("split",)),
    (
        "Split eights. First doubles to 21, second stands on 17. Dealer 19",
        (8, 8, 9, 3, 10, 9, 10),
        ("split", "double_down", "stand"),
    ),
    (
        "Take insurance with initial 18. Dealer has natural blackjack",
        (10, 8, 1, 10),
        ("insure",),
    ),
    (
        "Take insurance, dealer peek fails, then surrender",
        (10, 8, 1, 2),
        ("insure", "surrender"),
    ),
    ("Stand on 18. Dealer has ace and 6", (10, 8, 6, 1), ("stand",)),
]
DECISIONS = [
    "5,6 vs dealer 6",
    "8,8 vs dealer 6",
    "10,10 vs dealer 6",
    "10,6 vs dealer 10 after failed peek",
]


def simulate(cards, actions):
    env = Blackjack()
    env.draw = iter(cards).__next__
    obs = env.reset(0)
    profit = 0.0
    for action in actions:
        result = env.step(ACTIONS[action])
        profit += result.reward
        obs = result.observation
    return [NAMES[a] for a in obs.legal] if obs.legal else profit


def payload():
    action = {"type": "string", "enum": list(ACTIONS)}

    def array(item, n):
        return {"type": "array", "items": item, "minItems": n, "maxItems": n}

    props = {
        "legal": array({"type": "array", "items": action}, len(LEGAL)),
        "profits": array({"type": "number"}, len(PROFITS)),
        "decisions": array(action, len(DECISIONS)),
    }
    return {
        "model": "gpt-6.3-astra",
        "reasoning": {"effort": "low"},
        "store": False,
        "max_output_tokens": 3072,
        "instructions": "Solve independent blackjack cases under the supplied rules. Check each case internally. Return only the answers in the order given. For legal, list every currently legal action once per case. For profits, give total net profit including insurance, in original stake units. For decisions, choose one initial action maximizing expected net profit.",
        "input": json.dumps(
            {
                "rules": RULES,
                "legal": [s for s, *_ in LEGAL],
                "profits": [s for s, *_ in PROFITS],
                "decisions": DECISIONS,
            }
        ),
        "text": {
            "format": {
                "type": "json_schema",
                "name": "blackjack_check",
                "strict": True,
                "schema": {
                    "type": "object",
                    "properties": props,
                    "required": list(props),
                    "additionalProperties": False,
                },
            }
        },
    }


def grade(answers):
    result = {}
    for group, cases in (("legal", LEGAL), ("profits", PROFITS)):
        mismatches = []
        for (case, cards, actions), answer in zip(cases, answers[group], strict=True):
            expected = simulate(cards, actions)
            if group == "legal":
                expected, answer = sorted(expected), sorted(answer)
            if answer != expected:
                mismatches.append(
                    {"case": case, "expected": expected, "answer": answer}
                )
        result[group] = {
            "correct": len(cases) - len(mismatches),
            "total": len(cases),
            "errors": mismatches,
        }
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--live", action="store_true", help="Send one billed request, no retries"
    )
    args = parser.parse_args()
    if not args.live:
        print(json.dumps(payload(), indent=2))
    else:
        from openai import OpenAI

        response = OpenAI(max_retries=0, timeout=120).responses.create(**payload())
        if response.status != "completed":
            raise RuntimeError(f"API response status {response.status}")
        answers = json.loads(response.output_text)
        print(
            json.dumps(
                {
                    "model": response.model,
                    "input_tokens": response.usage.input_tokens,
                    "output_tokens": response.usage.output_tokens,
                    "answers": answers,
                    "grade": grade(answers),
                }
            )
        )
