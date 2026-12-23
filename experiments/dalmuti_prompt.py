"""Player-visible strategy input for Dalmuti. No policy or simulator access."""

from collections import Counter

from experiments.astra_options import strategy_payload
from experiments.dalmuti_attention import uncontested_leader
from vlm_rl.context import StrategyContext
from vlm_rl.envs.dalmuti import DECK, JESTER, Observation

RULES = """One deal of The Great Dalmuti. Maximize expected (players - place) /
(players - 1) by finishing earlier. Seat IDs index seat arrays. Order runs
from highest to lowest social position and determines turn order. Finished
lists seats in finishing order. Lead any legal set. Respond with the same
number of cards of a lower rank or pass. Passing does not preclude later play.
When everyone else passes, the last player to submit leads again, or the next
active seat if that player finished. Opener started this trick. Last made
the current set. Lead_if_unbeaten is who would lead next if nobody beats it.
There are r copies of each rank r from 1 to 12 (up to max_rank when supplied)
and two physical Jesters J. With natural cards J takes their rank and adds
one card to the set. J alone or JJ ranks 13. The bottom two seats give their
best two and one cards respectively to the top two (J is worst for tax).
The top two choose what to give in exchange. Given and received are your own
exchanges. A player with both J can declare revolution to cancel tax. Only
a declaration by the lowest seat also reverses order.
Memory covers this deal up to each decision. Played_by_rank and others_by_rank
count physical cards in order 1..12,J. Others are all opponents combined,
with no ownership inferred. Sets_by_seat lists each seat's public sets in
order. Passes_by_size counts each seat's passes by required set size.
A pass can be voluntary. Recent lists the latest public actions [seat,move].
Use only listed legal actions."""


def cards(ranks):
    return ["J" if r == JESTER else r for r in ranks]


def name(action):
    return " ".join([action.kind, *map(str, cards(action.cards))])


def observe(o: Observation):
    state = {
        "hand": cards(o.hand),
        "seat": o.seat,
        "order": o.order,
        "sizes": o.sizes,
        "finished": o.finished,
        "table": cards(o.table),
        "last": o.last_player,
        "opener": o.trick_leader,
        "lead_if_unbeaten": uncontested_leader(o),
        "passes": o.passes,
        "given": cards(o.given),
        "received": cards(o.received),
        "recent": [(e.player, name(e.action)) for e in o.history[-len(o.order) :]],
    }
    if o.stripped:
        state["max_rank"] = len(o.order) + 6
    return state


def memory(o: Observation):
    """Only public plays remove physical cards. The table is already in history."""
    highest = len(o.order) + 6 if o.stripped else 12
    remaining = Counter(r for r in DECK if r <= highest or r == JESTER)
    remaining.subtract(o.hand)
    played = Counter()
    sets = [[] for _ in o.order]
    passes = [Counter() for _ in o.order]
    width = 0
    revolution = None
    for event in o.history:
        a = event.action
        if a.kind == "play":
            width = len(a.cards)
            played.update(a.cards)
            sets[event.player].append(cards(a.cards))
        elif a.kind == "pass":
            passes[event.player][str(width)] += 1
        elif a.kind == "revolution":
            revolution = event.player
    remaining.subtract(played)
    if min(remaining.values()) < 0 or remaining.total() != sum(o.sizes) - len(o.hand):
        raise ValueError("inconsistent public card history")
    ranks = range(1, JESTER + 1)
    return {
        "played_by_rank": [played[r] for r in ranks],
        "others_by_rank": [remaining[r] for r in ranks],
        "sets_by_seat": sets,
        "passes_by_size": [dict(p) for p in passes],
        "revolution_by": revolution,
    }


CONTEXT = StrategyContext(
    observe, memory, lambda o: {i: name(a) for i, a in enumerate(o.choices)}
)


def review(steps, candidate):
    # A later exchange can reveal new private cards. Never backtrack across it.
    current = steps[candidate].obs
    before = 0
    if candidate:
        prev = steps[candidate - 1].obs
        if prev.hand_number == current.hand_number and prev.choices[0].kind in (
            "play",
            "pass",
        ):
            before = 1
    return CONTEXT.review(steps, candidate, before=before)


def body(kind, items):
    return strategy_payload(kind, items, rules=RULES)
