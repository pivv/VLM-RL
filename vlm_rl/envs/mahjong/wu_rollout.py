"""Keep WU's frozen actor inputs on the collection device for PPO and PRISM.

The working set lives for one update. Only decision rows are retained, with
indices and dimensions on the host. Only the PRISM pre-update review may use
frozen scores. Every optimizer step runs the complete model again.
"""

from contextlib import nullcontext
from dataclasses import dataclass

import numpy as np
import torch
from torch.nn import functional as F

from .wu_transfer import _transfer


@dataclass(slots=True, eq=False)
class Row:
    bank: object
    index: int


# Variable fields along axis 1. Others have a fixed shape. Each stored input
# begins at a 32-bit boundary, even an odd number of int16 wait masks.
WIDTH = {1: 0, 2: 1, 6: 1, 7: 2, 9: 1, 12: 1, 15: 1, 16: 3, 17: 4, 18: 4, 20: 2}


def sizes(obs):
    if hasattr(obs, "sizes"):
        return obs.sizes
    c = obs.choices
    kinds = c[:, 0]
    decline = int(obs.declaration_cuts is not None)
    specials = np.count_nonzero((kinds > 1) | ((kinds == 1) & (c[:, 1] == 1)))
    return (
        len(obs.tokens),
        len(c),
        len(obs.outcomes),
        specials + decline,
        len(obs.choice_draws) + decline,
    )


class TransferBlocks:
    """Collector-only storage. Packet offsets remain a single logical int32 stream."""

    def __init__(self, words=64 * 1024**2):
        self.words = words  # 256 MiB per block, independent of the match length
        self.parts = []
        self.size = 0

    @property
    def nbytes(self):
        return self.size * 4

    def append(self, packet):
        if packet.dtype != torch.int32 or packet.ndim != 1:
            raise ValueError("invalid WU transfer packet")
        while packet.numel():
            pos = self.size % self.words
            if not pos:
                self.parts.append(packet.new_empty(self.words))
            n = min(packet.numel(), self.words - pos)
            self.parts[-1][pos : pos + n].copy_(packet[:n])
            self.size += n
            packet = packet[n:]

    def owned(self, device):
        if (
            not self.size
            or len(self.parts) != (self.size + self.words - 1) // self.words
        ):
            raise ValueError("incomplete WU transfer blocks")
        out = torch.empty(self.size, dtype=torch.int32, device=device)
        for i, part in enumerate(self.parts):
            if (
                part.device != device
                or part.dtype != out.dtype
                or part.shape != (self.words,)
            ):
                raise ValueError("invalid WU transfer block")
            section = out[i * self.words : (i + 1) * self.words]
            section.copy_(part[: section.numel()])
        return out


class ReviewCapture:
    """Stage frozen scores off GPU until the final PRISM roots are known."""

    def __init__(self, limit=512 * 1024**2):
        self.remaining = limit
        self.batches = {}
        self.streams = set()
        self.page = None

    def add(self, layout, start, logits, vectors, selected):
        # The policy can share an inference with previews and branch rows.
        # Take only live, trainable decisions, in the same order as lookup.
        n = len(selected)
        width = logits.size(1)
        size = n * width * 5 * 4
        if not n:
            return
        # Use a few fixed-size allocations rather than a pinned buffer per tick.
        if self.page is None or self.page.nbytes < size:
            if size > self.remaining:
                return
            capacity = min(self.remaining, max(size, 8 * 1024**2))
            self.page = torch.empty(
                capacity // 4, dtype=torch.float32, pin_memory=logits.is_cuda
            )
            self.remaining -= capacity
        host = self.page[: size // 4].view(n, width, 5)
        self.page = self.page[size // 4 :]
        scores = torch.cat((logits[..., None], vectors), -1).index_select(0, selected)
        if scores.is_cuda:
            self.streams.add(torch.cuda.current_stream(scores.device))
        host.copy_(scores, non_blocking=True)
        self.batches[layout] = (start, host)

    def finish(self, paths, lookup, rows, supervision):
        for stream in self.streams:
            stream.synchronize()
        self.page = None
        by_layout = {}
        indices = []
        steps = (s for p in paths for s in p.steps)
        for index, step in enumerate(steps):
            key = id(step.obs)
            if supervision.get(("branch", key)) is None:
                continue
            _, layout, offset = lookup[key]
            if layout in self.batches:
                start, _ = self.batches[layout]
                by_layout.setdefault(layout, []).append((len(indices), offset - start))
                indices.append(index)
        if not indices:
            self.batches.clear()
            return None
        # Row column 3 is the actual choice count. Collection and shuffled
        # review batches generally have different padding widths.
        ids = np.asarray(indices, dtype=np.int64)
        width = int(rows[ids, 3].max())
        result = np.zeros((len(ids), width, 5), dtype=np.float32)
        result[..., 0] = -np.inf
        for layout, group in by_layout.items():
            _, batch = self.batches[layout]
            dst, src = np.asarray(group).T
            n = min(width, batch.size(1))
            result[dst, :n] = batch.numpy()[src, :n]
        self.batches.clear()
        return ids, result


def review_scores(batch, choices):
    """Read all four Qs and the original actor logits, or recompute the batch."""
    groups = {}
    for i, row in enumerate(batch):
        if not isinstance(row, Row) or row.bank.review is None:
            return None
        groups.setdefault(row.bank, []).append((i, row.index))
    result = np.zeros((*choices.shape[:2], 5), dtype=np.float32)
    result[..., 0] = -np.inf
    for bank, group in groups.items():
        dst, indices = np.asarray(group).T
        ids, scores = bank.review
        src = ids.searchsorted(indices)
        if (src >= len(ids)).any() or not np.array_equal(ids[src], indices):
            return None
        n = min(scores.shape[1], choices.size(1))
        result[dst, :n] = scores[src, :n]
    packed = torch.from_numpy(result).to(choices.device, non_blocking=True)
    return packed[..., 0], packed[..., 1:]


def release_review_scores(rows):
    """Drop temporary CPU scores before dispatching PPO to all ranks."""
    # Keep the loop variable here. In the training loop it would retain the
    # last GPU's entire rollout and roll-in through the next collection.
    for bank in {s.obs.bank for s, _ in rows if isinstance(s.obs, Row)}:
        bank.review = None


class Capture:
    def __init__(self, *, check=False, ipc=False, review=False):
        self.check = check
        self.review = ReviewCapture() if review else None
        self.grp = None
        self.rewards = None
        self.timeline = None
        self.ipc = ipc
        self.blocks = TransferBlocks() if ipc else []
        self.lookup = {}
        self.offset = 0
        self.schema = None
        self.layouts = []
        self.overflow = []
        self.trajectory = []
        self.records = []
        self.device_order = None
        self.trace_lambdas = None
        self.central_hands = False
        self.rollin = None

    def order_paths(self, keys, paths):
        # One small permutation per shard of *seats*. No observation ids or
        # host index vector of length steps are needed for the actual targets.
        ordinal = {key[0]: i for i, key in enumerate(keys)}
        if len(ordinal) != len(keys):
            raise ValueError("WU learner paths require distinct match seeds")
        order = [
            4 * ordinal[seed] + seat for (seed, seat), path in paths.items() if path
        ]
        tags = torch.cat(self.trajectory)
        self.trajectory.clear()
        rank = tags.new_full((len(keys) * 4,), len(keys) * 4)
        positions = torch.tensor(order, dtype=torch.long).to(
            tags.device, non_blocking=True
        )
        rank.index_copy_(0, positions, torch.arange(len(order), device=tags.device))
        self.device_order = rank.index_select(0, tags).argsort(stable=True)

    def append(self, obs, inputs, lanes, decision=None, *, review=None):
        if not lanes:
            return
        if len(inputs) != 21 + int(self.central_hands):
            raise ValueError("unexpected WU input schema")
        batch = len(obs)
        packet, layout = self.pack(inputs)
        if decision is not None:
            selected, tags, records = decision
            if self.check:
                torch.testing.assert_close(selected.cpu(), torch.tensor(lanes))
            self.trajectory.append(tags)
            self.records.append(records)
            if self.review is not None and review is not None:
                self.review.add(layout, len(self.lookup), *review, selected)
        elif len(lanes) != batch:
            selected = torch.as_tensor(lanes).to(packet.device, non_blocking=True)
        if len(lanes) != batch:
            packet = packet.index_select(0, selected)
        stride = packet.size(1)
        for j, i in enumerate(lanes):
            # A deferred preview can replace its temporary observation key.
            self.lookup[id(obs[i])] = (
                self.offset + j * stride,
                layout,
                len(self.lookup),
            )
        self.offset += packet.numel()
        self.blocks.append(packet.flatten())

    def pack(self, inputs):
        schema, words = [], []
        batch = len(inputs[0])
        # The native tables use signed shorts for these embedding indices.
        # Validate the narrowing in bulk, never synchronize per decision.
        for i, src in enumerate(inputs):
            logical = src.dtype
            if logical == torch.int64:
                narrowed = src.short()
                self.overflow.append((narrowed != src).any())
                src = narrowed
            tail = tuple(src.shape[2:] if i in WIDTH else src.shape[1:])
            schema.append((logical, src.dtype, tail))
            flat = src.reshape(batch, -1).contiguous()
            if not flat.numel():
                words.append(src.new_empty((batch, 0), dtype=torch.int32))
                continue
            x = flat.unsqueeze(-1).view(torch.uint8).reshape(batch, -1)
            if x.size(1) % 4:
                x = F.pad(x, (0, -x.size(1) % 4))
            # A one-row slice can be contiguous with an odd offset or stride.
            if x.storage_offset() % 4 or x.stride(0) % 4 or x.stride(1) != 1:
                x = x.clone(memory_format=torch.contiguous_format)
            words.append(x.view(torch.int32))
        if self.schema is not None and self.schema != schema:
            raise ValueError("inconsistent WU input schema across collector batches")
        self.schema = schema
        packet = torch.cat(words, dim=1)
        layout = len(self.layouts)
        self.layouts.append([x.size(1) for x in words])
        return packet, layout

    def finish_packets(self):
        # The receiving learner already needs its own contiguous allocation.
        # Never materialize another full bank in the producing CUDA process.
        if self.ipc:
            data, self.blocks = self.blocks, TransferBlocks()
            return data
        data = torch.cat(self.blocks)
        self.blocks.clear()
        return data

    def finish(self, paths, *, supervision=None):
        if not self.offset:
            if any(p.steps for p in paths):
                raise ValueError("missing WU input capture")
            return None
        if self.overflow:
            overflow = torch.stack(self.overflow).any()
            if overflow.is_cuda and not self.check and hasattr(torch, "_assert_async"):
                torch._assert_async(~overflow, "WU indices exceed int16")
            elif overflow.item():
                raise OverflowError("WU indices exceed int16")
        # The row order is the canonical training order, independent of the
        # physical interleaving of tables, seats, and 256-step GAE windows.
        rows = np.asarray(
            [
                (*self.lookup[id(s.obs)][:2], *sizes(s.obs))
                for p in paths
                for s in p.steps
            ],
            dtype=np.int64,
        )
        if len(rows) != len(self.lookup):
            raise ValueError("WU capture and trainable steps differ")
        data = self.finish_packets()
        self.overflow.clear()
        rewards = frozen = truth = None
        order = self.device_order
        if order is not None:
            if len(order) != len(rows):
                raise ValueError("incomplete frozen decision capture")
            frozen = torch.cat(self.records).index_select(0, order)
            self.records.clear()
        if self.rewards is not None:
            if order is None or self.check:
                reference = torch.tensor(
                    [self.lookup[id(s.obs)][2] for p in paths for s in p.steps],
                    dtype=torch.long,
                )
                if order is None:
                    order = reference.to(self.rewards.device, non_blocking=True)
                else:
                    torch.testing.assert_close(order.cpu(), reference)
            rewards = self.rewards.index_select(0, order)
            self.rewards = None
        review = None
        if self.review is not None and supervision is not None:
            review = self.review.finish(paths, self.lookup, rows, supervision)
        self.review = None
        self.lookup.clear()
        if self.timeline is not None:
            if self.device_order is not None:
                ids = torch.cat(self.timeline.retained).index_select(
                    0, self.device_order
                )
                truth = self.timeline.truth.index_select(0, ids)
                if self.check:
                    torch.testing.assert_close(truth, self.timeline.finish(paths))
                self.timeline.index.clear()
            else:
                truth = self.timeline.finish(paths)
        self.timeline = None
        return Bank(
            data,
            rows,
            np.asarray(self.layouts, dtype=np.int64),
            self.schema,
            truth,
            rewards,
            self.grp,
            frozen,
            self.rollin.finish() if self.rollin is not None else None,
            review,
        )


@dataclass(eq=False)
class Bank:
    data: torch.Tensor | TransferBlocks
    rows: np.ndarray
    layouts: np.ndarray
    schema: list
    truth: torch.Tensor | None = None
    rewards: torch.Tensor | None = None
    grp: torch.Tensor | None = None
    frozen: torch.Tensor | None = None
    rollin: "Bank | None" = None
    review: tuple[np.ndarray, np.ndarray] | None = None


def placement_rows(paths, device):
    """Combine one device block per worker in the same order as archive seeds."""
    banks = {}
    for path in paths:
        if path.steps:
            obs = path.steps[0].obs
            if not isinstance(obs, Row):
                return None
            if obs.bank.grp is not None:
                banks[obs.bank] = obs.bank.grp
    if not banks:
        return None
    rows = torch.cat([x.to(device, non_blocking=True) for x in banks.values()])
    return rows.index_select(0, rows[:, 0].argsort(stable=True))


def payments(steps, device):
    return _records(steps, device, "rewards")


def decisions(steps, device):
    """Frozen action, old log probability and value in PPO path order."""
    return _records(steps, device, "frozen")


def _records(steps, device, field):
    """Read the current rollout once, before minibatch shuffling or GAE."""
    if (
        not steps
        or not isinstance(steps[0].obs, Row)
        or getattr(steps[0].obs.bank, field) is None
    ):
        return None
    # Groups arrive in deterministic shard order. Also support slices/cuts.
    from itertools import groupby

    pieces = []
    for bank, group in groupby(steps, key=lambda s: s.obs.bank):
        source = getattr(bank, field)
        if source is None:
            raise ValueError("mixed WU rollout transports")
        indices = np.fromiter((s.obs.index for s in group), dtype=np.int64)
        if not np.array_equal(indices, np.arange(len(source))):
            source = source.index_select(
                0, torch.from_numpy(indices).to(source.device, non_blocking=True)
            )
        pieces.append(source.to(device, non_blocking=True))
    return torch.cat(pieces) if len(pieces) > 1 else pieces[0]


def decode_field(words, logical, stored, shape, count):
    """Give each learner field its own dense, allocator-aligned storage."""
    # A packed row is only 4-byte aligned. A same-dtype .to() would keep
    # both its byte offset and the stride across unrelated fields. Even
    # .contiguous() can return that view on a one-row replica.
    values = words.view(stored)[:, :count].reshape(len(words), *shape)
    return values.to(logical, copy=True, memory_format=torch.contiguous_format)


def gather(batch, device):
    """Gather shuffled rows on their source GPUs, then repad on the learner."""
    by_bank = {}
    for i, r in enumerate(batch):
        by_bank.setdefault(r.bank, []).append((i, r.index))
    schema = batch[0].bank.schema
    n = len(batch)
    lengths = np.empty((n, len(schema)), np.int64)
    dims = np.empty((n, 5), np.int64)
    groups = []
    for bank, locations in by_bank.items():
        if schema != bank.schema:
            raise ValueError("mismatched WU sources")
        dst, indices = np.asarray(locations, dtype=np.int64).T
        records = bank.rows[indices]
        lengths[dst] = bank.layouts[records[:, 1]]
        dims[dst] = records[:, 2:]
        groups.append((bank.data, dst, records[:, 0]))
    # Read just one contiguous row per lane, then do a single permutation of
    # all the columns. Bytes beyond each valid field are masked before use.
    width = int(lengths.sum(1).max())
    combined = torch.empty((n, width), dtype=torch.int32, device=device)
    for data, dst, offset in groups:
        idx = torch.as_tensor(offset).to(data.device, non_blocking=True)[
            :, None
        ] + torch.arange(width, device=data.device)
        gathered = data.index_select(0, idx.clamp_max_(len(data) - 1).flatten()).view(
            len(dst), width
        )
        combined.index_copy_(
            0,
            torch.as_tensor(dst).to(device, non_blocking=True),
            gathered.to(device, non_blocking=True),
        )

    maximum = lengths.max(0)
    starts = lengths.cumsum(1) - lengths
    field = np.repeat(np.arange(len(schema)), maximum)
    local = np.arange(len(field)) - (maximum.cumsum() - maximum)[field]
    layout, column, k = _transfer([np.stack((starts, lengths)), field, local], device)
    src, size = layout.index_select(2, column).unbind()
    invalid = k >= size
    values = combined.gather(1, (src + k).masked_fill_(invalid, 0)).masked_fill_(
        invalid, 0
    )
    result = []
    need = dims.max(0)
    start = 0
    for i, (logical, stored, tail) in enumerate(schema):
        end = start + int(maximum[i])
        shape = ((int(need[WIDTH[i]]),) + tail) if i in WIDTH else tail
        count = int(np.prod(shape, dtype=np.int64))
        result.append(decode_field(values[:, start:end], logical, stored, shape, count))
        start = end
    return tuple(result)


def offer(link, job, index, bank):
    """Only an inherited socket can carry a local device allocation."""
    blocked = bank is not None and isinstance(bank.data, TransferBlocks)
    if bank is not None and not blocked and bank.data.device.type == "cpu":
        bank.data = bank.data.numpy()
        if bank.rollin is not None:
            bank.rollin.data = bank.rollin.data.numpy()
            bank.rollin.frozen = bank.rollin.frozen.numpy()
        if bank.grp is not None:
            bank.grp = bank.grp.numpy()
        if bank.rewards is not None:
            bank.rewards = bank.rewards.numpy()
        if bank.truth is not None:
            bank.truth = bank.truth.numpy()
        if bank.frozen is not None:
            bank.frozen = bank.frozen.numpy()
    link.send((job, index, bank))
    if blocked and bank.rollin is not None:
        if link.recv() != (job, index, "main"):
            raise RuntimeError("stale WU main bank acknowledgement")
        device = bank.data.parts[0].device
        bank.data.parts.clear()
        if device.type == "cuda":
            with torch.cuda.device(device):
                torch.cuda.empty_cache()
        link.send((job, index, "released"))
    if link.recv() != (job, index):
        raise RuntimeError("stale WU device acknowledgement")


def accept(link, job, index, timeout):
    # Copy once within the same GPU. A dead worker must never leave PPO
    # holding an invalid IPC allocation. CPU mode exercises the same protocol.
    # The shard was already published. Do not wait a full collection timeout
    # for a device allocation if a worker died between publish and send.
    if not link.poll(min(timeout, 120)):
        raise TimeoutError("missing WU device rows")
    received, shard, bank = link.recv()
    if (received, shard) != (job, index):
        raise RuntimeError("stale WU device rows")
    if bank is not None:
        if isinstance(bank.data, np.ndarray):
            bank.data = torch.from_numpy(bank.data)
            if bank.rollin is not None:
                bank.rollin.data = torch.from_numpy(bank.rollin.data)
                bank.rollin.frozen = torch.from_numpy(bank.rollin.frozen)
            if bank.grp is not None:
                bank.grp = torch.from_numpy(bank.grp)
            if bank.rewards is not None:
                bank.rewards = torch.from_numpy(bank.rewards)
            if bank.truth is not None:
                bank.truth = torch.from_numpy(bank.truth)
            if bank.frozen is not None:
                bank.frozen = torch.from_numpy(bank.frozen)
        else:
            blocked = isinstance(bank.data, TransferBlocks)
            device = bank.data.parts[0].device if blocked else bank.data.device
            if device.type == "cuda" and device.index != index:
                raise RuntimeError("collector CUDA device mismatch")
            with torch.cuda.device(device) if device.type == "cuda" else nullcontext():
                if blocked:
                    owned = bank.data.owned(device)
                    # Release the IPC views only after the last copy finishes.
                    if device.type == "cuda":
                        torch.cuda.current_stream().synchronize()
                    bank.data = owned
                    if bank.rollin is not None:
                        link.send((job, index, "main"))
                        if not link.poll(min(timeout, 120)) or link.recv() != (
                            job,
                            index,
                            "released",
                        ):
                            raise RuntimeError("missing WU main bank release")
                else:
                    owned = bank.data.clone()
                if bank.rollin is not None:
                    if blocked:
                        extra = bank.rollin.data.owned(device)
                        if device.type == "cuda":
                            torch.cuda.current_stream().synchronize()
                        bank.rollin.data = extra
                    else:
                        bank.rollin.data = bank.rollin.data.clone()
                    bank.rollin.frozen = bank.rollin.frozen.clone()
                if bank.grp is not None:
                    bank.grp = bank.grp.clone()
                if bank.rewards is not None:
                    bank.rewards = bank.rewards.clone()
                if bank.truth is not None:
                    bank.truth = bank.truth.clone()
                if bank.frozen is not None:
                    bank.frozen = bank.frozen.clone()
                if device.type == "cuda":
                    torch.cuda.current_stream().synchronize()
                bank.data = owned
    if (
        bank is not None
        and bank.rewards is not None
        and (
            bank.rewards.shape != (len(bank.rows),)
            or bank.rewards.device != bank.data.device
            or bank.rewards.dtype != torch.float64
        )
    ):
        raise ValueError("invalid WU device rewards")
    if (
        bank is not None
        and bank.frozen is not None
        and (
            bank.frozen.shape
            not in (
                [(len(bank.rows), 3), (len(bank.rows), 8)]
                if len(bank.schema) == 22
                else [(len(bank.rows), 3)]
            )
            or bank.frozen.device != bank.data.device
            or bank.frozen.dtype != torch.float64
        )
    ):
        raise ValueError("invalid WU device decisions")
    if bank is not None and bank.rollin is not None:
        extra = bank.rollin
        if (
            extra.schema != bank.schema[:21]
            or extra.data.device != bank.data.device
            or extra.frozen.device != bank.data.device
            or extra.frozen.shape != (len(extra.rows), 3)
        ):
            raise ValueError("invalid WU roll-in bank")
    link.send((job, index))
    return bank


def targets(batch, device):
    """Training only. Hidden labels never enter gather() or the policy."""
    if not isinstance(batch[0], Row) or batch[0].bank.truth is None:
        return None
    groups = {}
    for dst, row in enumerate(batch):
        groups.setdefault(row.bank, []).append((dst, row.index))
    source = batch[0].bank.truth
    result = source.new_empty((len(batch), source.size(1)), device=device)
    for bank, indices in groups.items():
        out, ids = np.asarray(indices, dtype=np.int64).T
        x = bank.truth
        vals = x.index_select(0, torch.as_tensor(ids).to(x.device, non_blocking=True))
        result.index_copy_(
            0,
            torch.as_tensor(out).to(device, non_blocking=True),
            vals.to(device, non_blocking=True),
        )
    return result
