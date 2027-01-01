"""GRP checks on unfinished hanchan boundaries. No actor or replay required."""

from itertools import pairwise

import numpy as np
import torch

from experiments.mahjong_grp import TRANSFER_POINTS, TRANSFER_TOLERANCE
from experiments.mahjong_rank_probe import ORDERS
from experiments.mahjong_wu_placement import paired_interval, scoreboards
from experiments.mahjong_wu_scale import WU_UTILITY

GAPS = (1000, 3000, 5000, 10000, 20000)


def _ranks(values):
    # Lower is better, ties go to the earlier seat in initial East-first order.
    return values.argsort(axis=1, kind="stable").argsort(axis=1) + 1


def _predict(judge, boards):
    probs, joint = [], []
    for chunk in torch.as_tensor(boards).split(2048):
        result = judge(chunk)
        probs.append(result.ranks.numpy())
        joint.append(result.order_logits.softmax(-1).numpy())
    return np.concatenate(probs).astype(float), np.concatenate(joint).astype(float)


def _accuracy(seeds, owners, final, boards, p):
    current = _ranks(-boards[:, 3:])
    mode = p.argmax(2) + 1
    sorted_rank = _ranks(p @ np.arange(1, 5))
    correct = (current == final)[owners]
    best = (mode == final)[owners]
    ordered = (sorted_rank == final)[owners]
    ids = seeds[np.nonzero(owners)[0]]
    return {
        "n": len(ids),
        "current": float(correct.mean()),
        "mode": float(best.mean()),
        "sorted": float(ordered.mean()),
        "mode_ci": paired_interval(ids, best.astype(float) - correct),
        "sorted_ci": paired_interval(ids, ordered.astype(float) - correct),
        "mode_changed": int((mode != current)[owners].sum()),
        "mode_wins": int((best & ~correct).sum()),
        "mode_losses": int((~best & correct).sum()),
    }


def _pairs(judge, boards, final, p, joint):
    # Each unordered pair once. Compare the exact joint probability from
    # 24 permutations, since the two finishing positions are dependent.
    scores = boards[:, 3:]
    i, a, b = np.nonzero(scores[:, :, None] > scores[:, None, :])
    gap = scores[i, a] - scores[i, b]
    expected = p @ np.arange(1, 5)
    reverse = expected[i, b] < expected[i, a]
    orders = np.asarray(ORDERS)
    chance = (joint[i] * (orders[:, b] < orders[:, a]).T).sum(1)
    actual = final[i, b] < final[i, a]

    def rates(mask):
        return {
            "n": int(mask.sum()),
            "expected_reversals": int(reverse[mask].sum()),
            "p": float(chance[mask].mean()),
            "actual": float(actual[mask].mean()),
        }

    buckets = np.searchsorted(GAPS, gap)
    groups = {"전체": np.ones(len(i), dtype=bool)}
    for k, limit in enumerate((*GAPS, None)):
        low = GAPS[k - 1] if k else 0
        label = f"{low + 1:,}~{limit:,}" if limit else f"{low:,} 초과"
        groups[label] = buckets == k

    # South: seats at or beyond the current dealer still have a scheduled
    # turn. West extension is conditional. Keep score ties out of the swap.
    index = boards[i, 1]
    ahead = a >= index - 4
    behind = b >= index - 4
    eligible = (index >= 4) & (index < 8) & (ahead != behind)
    for seat in (a, b):
        eligible &= (scores[i] == scores[i, seat, None]).sum(1) == 1
    dealer = {}
    if eligible.any():
        ix, lead, trail = i[eligible], a[eligible], b[eligible]
        swapped = boards[ix].copy()
        row = np.arange(len(ix))
        swapped[row, 3 + lead] = scores[ix, trail]
        swapped[row, 3 + trail] = scores[ix, lead]
        peer, _ = _predict(judge, swapped)
        alternate = peer[row, lead] @ np.arange(1, 5)
        original = expected[ix, trail]
        has_turn = behind[eligible]
        dealer = {
            "n": len(ix),
            "with": float(np.where(has_turn, original, alternate).mean()),
            "without": float(np.where(has_turn, alternate, original).mean()),
        }
    return {
        "ties": int(len(boards) * 6 - len(i)),
        "gaps": {key: rates(mask) for key, mask in groups.items() if mask.any()},
        "dealer": dealer,
    }


def _monotonicity(judge, boards, owners, p, points=1000):
    # A transfer keeps deposits, honba and dealer fixed. A unilateral gain
    # would also consume a riichi stick in GRP's inferred deposit feature.
    scores = boards[:, 3:]
    allowed = (
        owners[:, :, None] & ~np.eye(4, dtype=bool) & (scores[:, None, :] >= points)
    )
    allowed &= ((boards[:, 1, None] < boards[:, 0, None]) | (scores + points < 30000))[
        :, :, None
    ]
    i, receiver, donor = np.nonzero(allowed)
    if not len(i):
        return {}
    row = np.arange(len(i))
    changed = boards[i].copy()
    changed[row, 3 + receiver] += points
    changed[row, 3 + donor] -= points
    after, _ = _predict(judge, changed)
    prob_change = after[row, receiver] - p[i, receiver]
    delta = prob_change @ WU_UTILITY
    paid = (after[row, donor] - p[i, donor]) @ WU_UTILITY
    rank_change = prob_change @ np.arange(1, 5)
    initial = _ranks(-scores)[i]
    final = _ranks(-changed[:, 3:])
    moved = (initial != final).any(1)
    climbed = final[row, receiver] < initial[row, receiver]
    groups = {
        "전체": np.ones(len(i), dtype=bool),
        "순서 유지": ~moved,
        "본인 순위 상승": climbed,
        "타가만 변동": moved & ~climbed,
    }
    summary = {}
    for name, mask in groups.items():
        if mask.any():
            d = delta[mask]
            summary[name] = {
                "n": len(d),
                "drops": int((d < -TRANSFER_TOLERANCE).sum()),
                "rises": int((paid[mask] > TRANSFER_TOLERANCE).sum()),
                "worse_rank": int((rank_change[mask] > 1e-5).sum()),
                "mean": float(d.mean()),
                "min": float(d.min()),
            }
    result = {"groups": summary}
    if summary["전체"]["drops"]:
        k = int(delta.argmin())
        result["worst"] = {
            "board": boards[i[k]].tolist(),
            "receiver": int(receiver[k]),
            "donor": int(donor[k]),
            "before": float(p[i[k], receiver[k]] @ WU_UTILITY),
            "after": float(after[k, receiver[k]] @ WU_UTILITY),
        }
    return result


@torch.inference_mode()
def evaluate(matches, judge):
    """Use both lineups and one row per nonterminal hand, including renchan."""
    rows = [
        (match["seed"], owners, match["ranks"], before, after)
        for match, owners in matches
        for before, after in pairwise(scoreboards(match))
    ]
    if not rows:
        return {}
    seeds, owners, final, before, after = map(np.asarray, zip(*rows, strict=True))
    owners = owners.astype(bool)
    unique, inverse = np.unique(np.vstack((before, after)), axis=0, return_inverse=True)
    p, joint = _predict(judge, unique)
    pre, post = np.split(inverse, 2)
    return {
        "before": _accuracy(seeds, owners, final, before, p[pre]),
        "after": _accuracy(seeds, owners, final, after, p[post]),
        "pairs": _pairs(judge, after, final, p[post], joint[post]),
        "transfers": {
            str(points): _monotonicity(judge, after, owners, p[post], points)
            for points in TRANSFER_POINTS
        },
    }
