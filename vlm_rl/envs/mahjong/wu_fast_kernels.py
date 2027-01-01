"""CUDA transforms on frozen WU inputs. No model parameters or gradients."""

from contextlib import nullcontext

import torch
import triton
import triton.language as tl


@triton.jit
def _expand(plans, mass, out, n, BLOCK: tl.constexpr):
    row = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    col = tl.arange(0, 32)
    live = row < n
    basic = tl.load(plans + 4 * row, live, 0).to(tl.int32)
    routes = tl.load(plans + 4 * row + 1, live, 0).to(tl.int32)
    gain = tl.load(plans + 4 * row + 2, live, 0).to(tl.int32)
    flags = tl.load(plans + 4 * row + 3, live, 0).to(tl.int32)
    prior = tl.load(mass + row, live, 0.0)
    # Fields 0:26 are 11 goal bits, 9 route bits, gain and 5 flags.
    bits = (basic & 2047) | ((routes & 511) << 11) | ((flags & 31) << 21)
    value = ((bits[:, None] >> col[None, :]) & 1).to(tl.float32)
    value = tl.where(col[None, :] == 20, (gain[:, None] & 127) * (1.0 / 32), value)
    # A kan replacement draw reuses the first three shorts for score sums
    # and win counts. Match the two rounded FP32 divisions in draw_features.
    replacement = (flags & 64) != 0
    wins = tl.maximum(gain, 1).to(tl.float32)
    han = tl.div_rn(basic.to(tl.float32), wins)
    fu = tl.div_rn(routes.to(tl.float32), wins)
    han = tl.div_rn(han, tl.full((BLOCK,), 13.0, tl.float32))
    fu = tl.div_rn(fu, tl.full((BLOCK,), 80.0, tl.float32))
    score = tl.where(col[None, :] == 28, 1.0, 0.0)
    score = tl.where(col[None, :] == 29, (gain > 0)[:, None].to(tl.float32), score)
    score = tl.where(col[None, :] == 30, han[:, None], score)
    score = tl.where(col[None, :] == 31, fu[:, None], score)
    value = tl.where(replacement[:, None], score, value)
    value = tl.where(
        col[None, :] == 26, ((flags >> 5) & 1)[:, None].to(tl.float32), value
    )
    value = tl.where(col[None, :] == 27, prior[:, None], value)
    tl.store(out + row[:, None] * 32 + col[None, :], value, live[:, None])


def expand(plans, mass):
    n = mass.numel()
    result = mass.new_empty((*mass.shape, 32))
    if n:
        # A collector can be driving a GPU other than the caller's default.
        with torch.cuda.device(plans.device) if plans.is_cuda else nullcontext():
            _expand[(triton.cdiv(n, 32),)](plans, mass, result, n, BLOCK=32)
    return result


@triton.jit
def _length(
    data,
    layout,
    start,
    sizes,
    base,
    field: tl.constexpr,
    stride: tl.constexpr,
    BLOCK: tl.constexpr,
):
    # All offsets in the bank are in int32 words. Keep the archive base
    # in int64, including when addressing its individual signed shorts.
    address = 2 * (base + tl.load(start + layout + field))
    length = 2 * tl.load(sizes + layout + field) // stride
    col = tl.arange(0, BLOCK)
    valid = tl.load(data + address + col * stride, col < length, 0) != 0
    last = tl.max(tl.where(valid, col + 1, 0), 0)
    # An unusually wide field retains its dispatch width.
    return tl.where(length > BLOCK, length, last)


@triton.jit
def _lengths(
    data, rows, start, sizes, extents, fields: tl.constexpr, hand: tl.constexpr
):
    i = tl.program_id(0)
    base = tl.load(rows + 4 * i + 2)
    layout = tl.load(rows + 4 * i + 3) * fields
    history = _length(data, layout, start, sizes, base, 1, 12, 128)
    quotes = _length(data, layout, start, sizes, base, 7, 232, 256)
    options = _length(data, layout, start, sizes, base, 16, 1, 64)
    draws = _length(data, layout, start, sizes, base, 18, 1, 64)
    tl.store(extents + 4 * i, tl.maximum(history, hand))
    tl.store(extents + 4 * i + 1, quotes)
    tl.store(extents + 4 * i + 2, options)
    tl.store(extents + 4 * i + 3, draws)


def lengths(data, rows, start, sizes, hand):
    result = rows.new_empty((len(rows), 4), dtype=torch.int32)
    if len(rows):
        with torch.cuda.device(data.device) if data.is_cuda else nullcontext():
            _lengths[(len(rows),)](
                data.view(torch.int16),
                rows,
                start,
                sizes,
                result,
                sizes.size(1),
                hand,
                num_warps=1,
            )
    return result


@triton.jit
def _gather(
    data,
    base,
    layout,
    start,
    sizes,
    column,
    local,
    out,
    width,
    fields: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(1)
    col = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    live = col < width
    record = tl.load(layout + row * 4) * fields
    offset = record + tl.load(column + col, live, 0)
    pos = tl.load(local + col, live, 0)
    used = tl.load(sizes + offset)
    word = tl.load(base + row * 4) + tl.load(start + offset) + pos
    x = tl.load(data + word, live & (pos < used), 0)
    tl.store(out + row.to(tl.int64) * width + col, x, live)


def gather(data, selected, start, sizes, column, local):
    """Gather heterogeneous rows in a single pass without a dense int64 index."""
    width = column.numel()
    packet = data.new_empty((len(selected), width))
    if packet.numel():
        with torch.cuda.device(data.device) if data.is_cuda else nullcontext():
            _gather[(triton.cdiv(width, 256), len(selected))](
                data,
                selected[:, 2],
                selected[:, 3],
                start,
                sizes,
                column,
                local,
                packet,
                width,
                sizes.size(1),
                256,
            )
    return packet
