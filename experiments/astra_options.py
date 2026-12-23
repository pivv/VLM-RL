"""Frozen Astra text plans and batched, observation-dependent handoff decisions."""

import argparse
import json
from concurrent.futures import ThreadPoolExecutor, as_completed
from functools import partial
from hashlib import sha256
from pathlib import Path

from vlm_rl.envs.blackjack import NAMES

from .astra_selected import read_log
from .blackjack_prompt import RULES

MODEL = "gpt-6.3-astra"
PLANNER = """Review each independent completed public PPO trajectory. Choose the single most useful legal decision point b (zero-based step) to intervene, even if it differs from the candidate. Prefer the root of a strategic error. If play is already sound choose the best decision to preserve at the candidate. Return the best legal first action at b, a minimal strategic goal and a qualitative handoff test set now for giving PPO permanent control again as soon as safe. Do not prescribe fixed lengths. Maximize expected total net profit summed over all hands and insurance. The original future is one sample only: the branch will draw fresh cards after b. Do not optimize for hindsight, refer to future cards or copy subsequent observations into the plan. An Astra executor will judge your handoff criterion using fresh public states and proposed PPO moves. One result per id."""
WINDOW_PLANNER = """Review each independent short public PPO window. b is a zero-based index INSIDE this window. Pick the best legal intervention point and first action for expected total net profit across hands and insurance. Favor the root of an error, or preserve sound play at candidate. Set a minimal goal and a short qualitative handoff test now for an Astra executor to judge after new draws. Do not prescribe fixed lengths. At candidate the signals describe legal moves never sampled among similar visits, entropy divided by maximum entropy, and critic range across five checkpoints. These are warnings only, not recommendations. The original future is one sample. Do not infer future cards or include them in your plan. A clipped end is not a terminal. One result per id."""
EXECUTOR = """You are the blackjack strategy executor. Each row is an independent current public observation after the fixed opening action in its plan. For each row judge its plan and output BOTH fields. action is your own best legal move for expected total net profit if still playing the hand yourself, even if handing off. release=true means your minimal intervention can end safely BEFORE this move and PPO takes over permanently, starting with the shown sampled proposal. Assess whether the goal has been secured and whether PPO can reasonably handle what remains. The proposal is not advice for your own move. There is no later rescue. Do not assume PPO is optimal. Use only current information. Return one result per row id."""
STR = {"type": "string"}


def digest(obj):
    return sha256(json.dumps(obj, sort_keys=True).encode()).hexdigest()


def obj(properties):
    return {
        "type": "object",
        "properties": properties,
        "required": list(properties),
        "additionalProperties": False,
    }


def payload(kind, items, *, rules=RULES, names=NAMES, instructions=None, fields=None):
    planning = kind in ("plan", "window")
    fields = fields or (
        {
            "b": {"type": "integer"},
            "first": {"type": "string", "enum": list(names)},
            "goal": STR,
            "handoff": STR,
        }
        if planning
        else {
            "action": {"type": "string", "enum": list(names)},
            "release": {"type": "boolean"},
        }
    )
    schema = obj(
        {
            "results": {
                "type": "array",
                "minItems": len(items),
                "maxItems": len(items),
                "items": obj({"id": {"type": "integer"}, **fields}),
            }
        }
    )
    context = {"rules": rules}
    if planning:
        context["cases"] = [dict(id=i, **x) for i, x in enumerate(items)]
    else:
        strategies = []
        rows = []
        for i, x in enumerate(items):
            plan = x["plan"]
            if plan not in strategies:
                strategies.append(plan)
            rows.append(dict(id=i, plan_index=strategies.index(plan), **x["state"]))
        context.update(plans=strategies, observations=rows)
    return {
        "model": MODEL,
        "instructions": instructions
        or {
            "plan": PLANNER,
            "window": WINDOW_PLANNER,
            "execute": EXECUTOR,
        }[kind],
        "input": json.dumps(context, separators=(",", ":")),
        "store": False,
        "reasoning": {"effort": "low"},
        "max_output_tokens": 4096,
        "text": {
            "format": {
                "type": "json_schema",
                "name": kind,
                "strict": True,
                "schema": schema,
            }
        },
    }


STRATEGY_REVIEW = """Review each case independently for the objective in the rules.
The trajectory ends at the candidate. Choose b, a zero-based index from allowed_b.
Use later observations only to locate a possible mistake. Base the entire plan on
what was visible at b. The branch can unfold differently. Played is one historical
sample and keeping it is allowed.
evidence: cite a concrete fact in the observation or memory at b that explains
the opportunity or problem. Distinguish uncertainty from observed facts.
goal: state the strategic outcome to secure beyond simply playing a move.
first: copy the chosen legal_actions string at b exactly.
rationale: justify the choice against a plausible alternative and identify the
resource it spends or preserves. If a scarce resource can be saved, address that choice.
handoff: specify an observable success condition for that goal on a new observation.
abort: specify a distinct observable condition that makes the plan obsolete.
Neither executing the first action nor elapsing a fixed number of turns by itself
is a success test. A single action may suffice if the resulting state confirms it.
Use one short Korean sentence per explanatory field. One result per id."""

STRATEGY_EXECUTE = """For each observation use plan_index to find the original
plan. Keep its goal, handoff and abort tests fixed. Use current observation,
memory and guided_moves. Cite concrete current facts in evidence.
Set status to achieved only when evidence confirms the handoff test. If the
abort test holds instead, set aborted. For either outcome return action=null
and explain the decision in rationale. The autonomous policy resumes before
this move. Otherwise set continue, copy one exact action from this row's legal
list, and explain why it advances the original goal. A played move by itself
does not establish success. Use one short Korean sentence for evidence and
one for rationale. One result per id."""

STRATEGY_ASSESS = """Guidance has ended at a terminal state or an intervention
cap. Use plan_index and the final player-visible observation for each row.
Judge the original goal against its fixed handoff and abort conditions.
Return achieved only with observable evidence of success. Use not_achieved
for a failed goal and uncertain when the evidence is insufficient. Neither
the stop itself nor executing a requested action establishes success. Do not
predict subsequent play or suggest a move. Cite concrete facts in evidence
and explain the verdict in rationale, one short Korean sentence each.
Return one result per id."""


def strategy_payload(kind, items, *, rules, instructions=None, explained=True):
    """Shared planning and handoff contract for observation-based adapters."""
    if kind == "window":
        names = {
            a
            for x in items
            for i in x["allowed_b"]
            for a in x["trajectory"][i]["legal_actions"]
        }
        default = STRATEGY_REVIEW
        fields = {
            "b": {"type": "integer"},
            "evidence": STR,
            "goal": STR,
            "first": {"type": "string", "enum": sorted(names)},
            "rationale": STR,
            "handoff": STR,
            "abort": STR,
        }
    elif kind == "execute":
        names = {a for x in items for a in x["state"]["legal"]}
        default = STRATEGY_EXECUTE
        fields = {
            "evidence": STR,
            "status": {"type": "string", "enum": ["continue", "achieved", "aborted"]},
            "action": {"type": ["string", "null"], "enum": [*sorted(names), None]},
            "rationale": STR,
        }
    elif kind == "assess" and explained:
        names = set()
        default = STRATEGY_ASSESS
        fields = {
            "evidence": STR,
            "status": {
                "type": "string",
                "enum": ["achieved", "not_achieved", "uncertain"],
            },
            "rationale": STR,
        }
    else:
        raise ValueError("expected window, execute or assess")
    return payload(
        kind,
        items,
        rules=rules,
        names=sorted(names),
        instructions=instructions or default,
        fields=fields if explained else None,
    )


def validate(kind, items, results, *, request=None):
    # Apply the same required-field checks to live responses and cached replays.
    if request is not None:
        schema = request["text"]["format"]["schema"]
        fields = schema["properties"]["results"]["items"]["properties"]
        for row in results:
            if not isinstance(row, dict) or row.keys() != fields.keys():
                raise ValueError("unexpected or missing response fields")
            for key, spec in fields.items():
                if spec == STR and (
                    not isinstance(row[key], str) or not row[key].strip()
                ):
                    raise ValueError(f"empty {key}")
    if any(type(x["id"]) is not int for x in results) or sorted(
        x["id"] for x in results
    ) != list(range(len(items))):
        raise ValueError("incomplete or duplicate ids")
    out = {}
    for x in results:
        i = x["id"]
        if kind in ("plan", "window"):
            path = items[i]["trajectory"]
            b = x["b"]
            if (
                type(b) is not int
                or not 0 <= b < len(path)
                or b not in items[i].get("allowed_b", range(len(path)))
            ):
                raise ValueError("illegal branch")
            decision = path[b]
            # Historical blackjack windows nest the legal moves under state.
            if "legal_actions" not in decision:
                decision = decision["state"]
            if x["first"] not in decision["legal_actions"]:
                raise ValueError("illegal branch")
            if not all(x[k].strip() for k in ("goal", "handoff")):
                raise ValueError("empty plan")
        elif kind == "review":
            state = items[i]["state"]
            choice = x["decision"]
            if choice not in ("keep", "extend", "revise", "gather_more"):
                raise ValueError("unknown review decision")
            if x["goal_status"] not in ("achieved", "partial", "failed", "uncertain"):
                raise ValueError("unknown goal assessment")
            if x["opportunity_used"] not in ("yes", "no", "mixed", "unclear"):
                raise ValueError("unknown use of opportunity")
            if choice in ("extend", "revise"):
                start = "handoff" if choice == "extend" else "root"
                if x["action"] not in state[start]["legal"]:
                    raise ValueError("illegal move at the proposed restart point")
                if not all(
                    isinstance(x[k], str) and x[k].strip()
                    for k in ("goal", "handoff", "abort")
                ):
                    raise ValueError("missing alternative strategy")
            elif any(x[k] is not None for k in ("action", "goal", "handoff", "abort")):
                raise ValueError("unexpected alternative strategy")
        elif kind == "play":
            if x["action"] not in items[i]["state"]["legal"]:
                raise ValueError("illegal move at this table")
        elif kind == "assess":
            if (
                x["status"] not in ("achieved", "not_achieved", "uncertain")
                or "action" in x
            ):
                raise ValueError("invalid final assessment")
        elif "status" in x:
            if x["status"] == "continue":
                if x["action"] not in items[i]["state"]["legal"]:
                    raise ValueError("continuation requires a legal action")
            elif x["status"] not in ("achieved", "aborted") or x["action"] is not None:
                raise ValueError("invalid strategy handoff")
        elif (
            x["action"] not in items[i]["state"]["legal"]
            or type(x["release"]) is not bool
        ):
            raise ValueError("invalid decision")
        out[digest(items[i])] = {k: v for k, v in x.items() if k != "id"}
    return out


def ask(client, kind, items, *, build=payload):
    from openai import APIError

    body = build(kind, items)
    log = {"kind": kind, "model": MODEL, "payload_hash": digest(body), "items": items}
    try:
        response = client.responses.create(**body)
        log["service_tier"] = getattr(response, "service_tier", None)
        if response.usage:
            log.update(
                input_tokens=response.usage.input_tokens,
                output_tokens=response.usage.output_tokens,
            )
            details = getattr(response.usage, "input_tokens_details", None)
            for key in ("cached_tokens", "cache_write_tokens"):
                if (count := getattr(details, key, None)) is not None:
                    log[key] = count
            writes = getattr(details, "cache_write_tokens_details", None)
            if writes is not None:
                log["ttl_12h_tokens"] = writes.ttl_12h_tokens
        if response.status != "completed":
            raise ValueError("incomplete response")
        results = json.loads(response.output_text)["results"]
        validate(kind, items, results, request=body)
        log["results"] = results
    except APIError as e:
        log["error"] = f"{type(e).__name__} ({e.code})"
    except (KeyError, TypeError, ValueError) as e:
        log["error"] = str(e)
    return log


class Advisor:
    def __init__(self, path, budget, *, build=None):
        self.build = build or payload
        self.request = partial(ask, build=build) if build else ask
        self.path = path
        self.budget = budget
        self.cache = {}
        self.calls = 0
        self.client = None
        for log in read_log(path):
            self.record(log)

    def record(self, log):
        self.calls += 1
        if "error" not in log:
            kind, items = log["kind"], log["items"]
            request = self.build(kind, items)
            if digest(request) != log["payload_hash"]:
                raise ValueError("request mismatch")
            self.cache.update(validate(kind, items, log["results"], request=request))

    def get(self, kind, items, size):
        todo = {digest(x): x for x in items if digest(x) not in self.cache}
        if todo:
            remaining = self.budget - self.calls
            if remaining <= 0:
                raise RuntimeError(f"missing {len(todo)} decisions, no calls remaining")
            if self.client is None:
                from openai import OpenAI

                self.client = OpenAI(max_retries=0, timeout=90.0)
            todo = list(todo.values())
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with ThreadPoolExecutor(max_workers=4) as pool, self.path.open("a") as f:
                for offset in range(0, len(todo), 4 * size):
                    end = min(offset + min(4, remaining) * size, len(todo))
                    jobs = [
                        pool.submit(self.request, self.client, kind, todo[j : j + size])
                        for j in range(offset, end, size)
                    ]
                    if not jobs:
                        raise RuntimeError("call budget reached")
                    remaining -= len(jobs)
                    failed = False
                    for job in as_completed(jobs):
                        record = job.result()
                        print(json.dumps(record), file=f, flush=True)
                        self.record(record)
                        if "error" in record:
                            failed = True
                            print(record["error"], flush=True)
                    print(kind, self.calls, len(self.cache), flush=True)
                    if failed:
                        raise RuntimeError("invalid API batch, paused")
        return [self.cache[digest(x)] for x in items]


def full_comparison(advisor, paths):
    """Replay past benchmark only. Never send entire episodes to the API."""
    inputs = [{k: x[k] for k in ("candidate", "trajectory")} for x in paths]
    return [advisor.cache[digest(x)] for x in inputs]


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--log", type=Path, default=Path("runs/handoff.jsonl"))
    p.add_argument("--paths", type=Path, default=Path("runs/paths.jsonl"))
    p.add_argument("--calls", type=int, default=0)
    args = p.parse_args()
    advisor = Advisor(args.log, args.calls)
    from .option_window import local_plans

    local_plans(advisor, read_log(args.paths))
