"""Losslessly batch repeated NumPy fields in WU rollout transfers."""

from dataclasses import fields
from operator import attrgetter

import numpy as np

from vlm_rl.envs.mahjong.policy import Encoded
from vlm_rl.rollout import PolicyStep, Rollout

try:
    import zstandard as zstd
except ImportError:
    zstd = None


OBS = len(fields(Encoded))
_features = attrgetter(*(f.name for f in fields(Encoded)))
STEP = len(fields(PolicyStep)) - 1


def _column(values):
    """Stack equal shapes, concatenate ragged rows or retain mixed fields verbatim."""
    first = next((v for v in values if v is not None), None)
    if not isinstance(first, np.ndarray) or not first.ndim:
        return None, values
    tail, dtype = first.shape[1:], first.dtype
    if any(
        v is not None
        and (
            type(v) is not np.ndarray
            or v.dtype != dtype
            or not v.ndim
            or v.shape[1:] != tail
        )
        for v in values
    ):
        return None, values
    if all(v is not None and v.shape == first.shape for v in values):
        return True, np.stack(values)
    lengths = [-1 if v is None else len(v) for v in values]
    return lengths, np.concatenate([v for v in values if v is not None])


def _rows(column):
    lengths, values = column
    if lengths is None:
        return values
    if lengths is True:
        return list(values)
    result = []
    offset = 0
    for n in lengths:
        if n < 0:
            result.append(None)
        else:
            result.append(values[offset : offset + n])
            offset += n
    if offset != len(values):
        raise ValueError("invalid rollout column")
    return result


def encode(group, labels, *, device_rows=False):
    boundaries = [(len(p.steps), p.bootstrap, p.terminated, p.truncated) for p in group]
    steps = (s for p in group for s in p.steps)
    rows = [
        (
            *(() if device_rows else _features(s.obs)),
            s.action,
            s.reward,
            s.log_prob,
            s.value,
            s.slot,
            *row,
        )
        for s, row in zip(steps, labels, strict=True)
    ]
    return boundaries, [_column(values) for values in zip(*rows, strict=True)]


def decode(boundaries, columns, *, bank=None, offset=0):
    from vlm_rl.envs.mahjong.wu_rollout import Row

    rows = zip(*map(_rows, columns), strict=True)
    group, labels = [], []
    for n, bootstrap, terminated, truncated in boundaries:
        steps = []
        for _ in range(n):
            row = next(rows)
            if bank is not None:
                obs = Row(bank, offset)
                offset += 1
            else:
                obs = Encoded(*row[:OBS])
                row = row[OBS:]
            steps.append(PolicyStep(obs, *row[:STEP]))
            labels.append(row[STEP:])
        group.append(Rollout(tuple(steps), bootstrap, terminated, truncated))
    if next(rows, None) is not None:
        raise ValueError("trailing rollout rows")
    return group, labels
