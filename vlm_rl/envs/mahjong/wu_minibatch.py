"""Pack WU minibatches on their collection devices.

The immutable rollout has its own row order per IPC bank. The learner uses
path order for GAE and PRISM. Carry both indices through the same shuffle.
"""

import os
from math import prod

import numpy as np
import torch

from . import hand_forecast, wu_fast
from .constants import PAD_HAND
from .wu_rollout import WIDTH, decode_field


class LocalInputs(tuple):
    """One already placed input tuple per replica, in device order."""


def _align_replica(replica):
    """Repack only misaligned views of DataParallel's coalesced broadcasts."""
    # DataParallel binds copies as tensor attributes, not Parameters. A clone
    # must keep its BroadcastBackward edge and any shared parameter aliases.
    copies = {}

    def aligned(t):
        if t not in copies:
            copies[t] = t.clone(memory_format=torch.contiguous_format)
        return copies[t]

    for layer in replica.modules():
        for name, t in layer._former_parameters.items():
            if t.data_ptr() % 16:
                setattr(layer, name, aligned(t))
                layer._former_parameters[name] = getattr(layer, name)
        for name, t in layer._buffers.items():
            if t is not None and t.data_ptr() % 16:
                setattr(layer, name, aligned(t))
    return len(copies)


class Accumulation:
    """One differentiable broadcast and gradient reduction per optimizer step.

    Reuse the aligned views as leaves. Backprop through the small broadcast
    graph only after all microbatches. Never retain a policy activation graph.
    """

    def __init__(self, parallel):
        self.parallel = parallel
        self.replicas = parallel.replicate(parallel.module, parallel.device_ids)
        self.leaves = {}
        for replica in self.replicas:
            for layer in replica.modules():
                for name, param in layer._former_parameters.items():
                    if not param.requires_grad:
                        continue
                    if param not in self.leaves:
                        self.leaves[param] = param.detach().requires_grad_()
                    leaf = self.leaves[param]
                    # A local replica can point to a Parameter on device 0.
                    # Use a Tensor attribute, like nn.parallel.replicate.
                    layer._parameters.pop(name, None)
                    setattr(layer, name, leaf)
                    layer._former_parameters[name] = leaf

    def __call__(self, inputs, **kwargs):
        p = self.parallel
        args, options = p.scatter((inputs,), kwargs, p.device_ids)
        results = p.parallel_apply(self.replicas[: len(args)], args, options)
        return p.gather(results, p.output_device)

    def reduce(self):
        active = [
            (src, leaf.grad)
            for src, leaf in self.leaves.items()
            if leaf.grad is not None
        ]
        if active:
            tensors, grads = zip(*active, strict=True)
            torch.autograd.backward(tensors, grads)


class LocalParallel(torch.nn.DataParallel):
    """Let DataParallel gather predictions and reduce gradients normally."""

    def accumulation(self):
        return Accumulation(self)

    def replicate(self, module, device_ids):
        replicas = super().replicate(module, device_ids)
        self.realigned = tuple(_align_replica(replica) for replica in replicas)
        return replicas

    def scatter(self, inputs, kwargs, device_ids):
        if not inputs or not isinstance(inputs[0], LocalInputs):
            return super().scatter(inputs, kwargs, device_ids)
        rows = inputs[0]
        if (
            len(inputs) != 1
            or len(rows) != len(device_ids)
            or any(not isinstance(v, bool) for v in kwargs.values())
        ):
            raise ValueError("unexpected WU replica arguments")
        for tensors, gpu in zip(rows, device_ids, strict=True):
            if any(t.device.index != gpu for t in tensors):
                raise ValueError("WU inputs out of replica order")
        return tuple((tensors,) for tensors in rows), tuple(dict(kwargs) for _ in rows)


def _splits(n, limit):
    pieces = (n + limit - 1) // limit if limit else 1
    base, top = divmod(n, pieces)
    for i in range(pieces):
        yield base + (i < top), i == 0, i + 1 == pieces


def batch_range(n, size, microbatch):
    """Global rows in the PPO forwards, before DDP partitions them."""
    logical = {k for k, _, _ in _splits(n, size)}
    rows = {k for length in logical for k, _, _ in _splits(length, microbatch)}
    return min(rows), max(rows)


class _Shard:
    def __init__(self, bank, indices, columns, local):
        self.bank = bank
        device = bank.data.device

        def upload(x):
            return torch.from_numpy(x).to(device, non_blocking=True)

        slots = np.asarray(indices, dtype=np.int64)
        self.rows = upload(
            np.column_stack((slots, bank.rows[slots[:, 1], :2]))
        ).contiguous()
        # These are conservative input extents, even when the CUDA collector
        # knows only the dimensions of a whole dispatch. Keep action width
        # fixed for Q targets, PRISM labels and the distribution over actions.
        self.extents = None
        if len(bank.schema) in (21, 22) and wu_fast.enabled("TRIM_BATCHES"):
            dims = bank.rows[slots[:, 1], 2:]
            self.extents = upload(dims[:, (0, 2, 3, 4)].astype(np.int32))
        self.column = upload(columns)
        self.local = upload(local)
        sizes = upload(bank.layouts).contiguous()
        self.offset = sizes.cumsum(1) - sizes
        self.sizes = sizes
        self.fused = (
            device.type == "cuda"
            and bank.data.dtype == torch.int32
            and bank.data.is_contiguous()
            and wu_fast.enabled("FUSED_GATHER")
            and wu_fast.cuda_kernels() is not None
        )
        if (
            self.fused
            and self.extents is not None
            and all(
                bank.schema[i][1:] == (torch.int16, shape)
                for i, shape in ((1, (12,)), (7, (232,)), (16, ()), (18, ()))
            )
        ):
            # Native captures store a common width per dispatch. Read the
            # actual last token, quote parent, option index and draw slot
            # once. Do not use these finer bounds to change shuffle buckets.
            exact = wu_fast.cuda_kernels().lengths(
                bank.data, self.rows, self.offset, sizes, PAD_HAND
            )
            self.extents = torch.minimum(self.extents, exact)
        self.groups = None
        if wu_fast.enabled("BUCKETS") and len(bank.schema) > 1:
            # Metadata already lives on the host. Upload just the per-row key.
            groups = (bank.rows[slots[:, 1], 2].astype(np.int64) + 15) // 16
            self.ends = np.bincount(groups).cumsum()
            if np.count_nonzero(np.diff(self.ends, prepend=0)) > 1:
                self.groups = upload(groups)

    def order(self, counts, maximum):
        device = self.rows.device
        order = torch.randperm(len(self.rows), device=device)
        starts = np.cumsum(counts) - counts
        widths = np.full(len(counts), maximum)
        if self.groups is not None:
            # Random within buckets AND randomize the order of pieces. Never
            # feed the optimizer a whole epoch sorted by progress in the hand.
            keys = self.groups.index_select(0, order)
            order = order.index_select(0, keys.argsort(stable=True))
            perm = torch.randperm(len(counts), device="cpu").numpy()
            ends = counts[perm].cumsum()
            starts[perm] = ends - counts[perm]
            widths[perm] = np.minimum(maximum, 16 * self.ends.searchsorted(ends))
        return order, starts, widths

    def batch_extents(self, order, starts, sizes):
        """Reduce the original shuffled segments once, outside the PPO loop."""
        # starts are in optimizer order, not necessarily in storage order.
        # A compacted roll-in can have empty segments with equal starts.
        sizes = np.asarray(sizes)
        active = np.flatnonzero(sizes)
        segments = active[starts[active].argsort()]
        group = torch.from_numpy(np.repeat(segments, sizes[segments])).to(
            order.device, non_blocking=True
        )
        values = self.extents.index_select(0, order[: len(group)])
        bounds = values.new_zeros(len(sizes), 4)
        bounds.scatter_reduce_(0, group[:, None].expand_as(values), values, "amax")
        # Only four lengths per microbatch cross to the host. No reshuffle,
        # change to optimizer boundaries, or readback on each forward.
        return bounds.cpu().tolist()

    def take(self, selection, labels):
        selected = self.rows.index_select(0, selection)
        ids, rows, base, layout = selected.unbind(1)
        if self.fused and len(selected) <= 65535:
            packet = wu_fast.cuda_kernels().gather(
                self.bank.data,
                selected,
                self.offset,
                self.sizes,
                self.column,
                self.local,
            )
            wu_fast.gathered(len(selected))
        else:
            packet = self._packet(base, layout)
        result = (ids, packet)
        if labels:
            result += (self.bank.truth.index_select(0, rows),)
        return result

    def _packet(self, base, layout):
        # Offsets into the complete bank can exceed 2**31 words. Never
        # index a short row's padding past the end of the final allocation.
        start = self.offset.index_select(0, layout).index_select(1, self.column)
        used = self.sizes.index_select(0, layout).index_select(1, self.column)
        padding = self.local >= used
        index = start.add_(base[:, None]).add_(self.local).masked_fill_(padding, 0)
        packet = self.bank.data.index_select(0, index.flatten()).view_as(index)
        return packet.masked_fill_(padding, 0)


class DeviceBatches:
    """Plan padding once per update. Never download the shuffled indices."""

    def __init__(
        self, steps, device, *, labels, reviews=None, forward=None, banks=None
    ):
        self.device = device
        self.n = len(steps)
        self.labels = labels
        self.local_rows = 0
        self.local_bytes = 0
        self.replica_devices = (
            tuple(torch.device("cuda", i) for i in forward.device_ids)
            if isinstance(forward, LocalParallel)
            and os.getenv("WU_LOCAL_INPUTS", "1") != "0"
            else ()
        )
        self.reviews = None
        schema = banks[0].schema if banks else steps[0].obs.bank.schema
        by_bank = {}
        if banks:
            # Roll-in batches have no PPO paths, predictor labels or GAE.
            for bank in banks:
                indices = np.arange(len(bank.rows), dtype=np.int64)
                by_bank[bank] = np.column_stack((indices + self.n, indices))
                self.n += len(indices)
        sparse = []
        for i, step in enumerate(steps):
            row = step.obs
            by_bank.setdefault(row.bank, []).append((i, row.index))
            if reviews:
                for seat, goal in reviews.get(("review", id(row)), ()):
                    sparse.append((i, seat, goal))
        if sparse:
            self.reviews = torch.zeros(
                (self.n, 3, len(hand_forecast.GOALS)), dtype=torch.bool, device=device
            )
            indices = torch.tensor(sparse, dtype=torch.long).to(
                device, non_blocking=True
            )
            self.reviews[indices.unbind(1)] = True

        need = np.zeros(5, dtype=np.int64)
        for bank, indices in by_bank.items():
            if schema != bank.schema or (labels and bank.truth is None):
                raise ValueError("inconsistent WU minibatch source")
            positions = np.asarray(indices, dtype=np.int64)
            by_bank[bank] = positions
            need = np.maximum(need, bank.rows[positions[:, 1], 2:].max(0))

        self.fields = []
        words = []
        for i, (logical, stored, tail) in enumerate(schema):
            shape = (int(need[WIDTH[i]]), *tail) if i in WIDTH else tail
            count = prod(shape)
            words.append((count * stored.itemsize + 3) // 4)
            self.fields.append((logical, stored, shape, count))
        self.words = words
        columns = np.repeat(np.arange(len(words)), words)
        local = np.arange(len(columns)) - (np.cumsum(words) - words)[columns]
        self.shards = [_Shard(b, rows, columns, local) for b, rows in by_bank.items()]

        self.max_tokens = int(need[0])
        self.extents = tuple(int(need[i]) for i in (0, 2, 3, 4))
        self.trim_slots = np.zeros(4, dtype=np.int64)
        self.trim_capacity = np.zeros(4, dtype=np.int64)
        self.token_slots = 0
        self.token_capacity = 0

    def batches(self, sizes, *, nonzero=None, sparse=None):
        # Determine the same proportional counts before the epoch, including
        # uneven final microbatches. Never download a permutation.
        remaining = np.array([len(s.rows) for s in self.shards])
        counts = np.zeros((len(self.shards), len(sizes)), dtype=np.int64)
        total = self.n
        for j, k in enumerate(sizes):
            left, available = k, total
            for i, n in enumerate(remaining):
                if not left:
                    break
                take = (left * n + available // 2) // available
                counts[i, j] = take
                remaining[i] -= take
                left -= take
                available -= n
            total -= k
        if total or remaining.any():
            raise RuntimeError("incomplete WU epoch")
        orders = [
            s.order(c, self.max_tokens)
            for s, c in zip(self.shards, counts, strict=True)
        ]
        if nonzero is not None:
            if self.labels or len(self.shards) != 1 or nonzero.shape != (self.n,):
                raise ValueError("WU compaction requires a single roll-in bank")
            order, starts, widths = orders[0]
            # Apply the same permutation first. Every surviving row stays in
            # its original optimizer step, with the original RMS and weight.
            keep = nonzero.index_select(
                0, self.shards[0].rows[:, 0].index_select(0, order)
            )
            positions = keep.long().cumsum(0)
            # One small counts transfer for the epoch. No per-step nonzero(),
            # no permutation, labels, or input data copied to the host.
            ends = torch.as_tensor(starts + counts[0]).to(
                keep.device, non_blocking=True
            )
            end_offsets = positions.index_select(0, ends - 1)
            compact = order.index_select(0, (~keep).int().argsort(stable=True))
            host = end_offsets.cpu().numpy()
            perm = starts.argsort()
            sizes = counts[0]
            sizes[perm] = np.diff(host[perm], prepend=0)
            orders = [(compact, host - sizes, widths)]
            wu_fast.skip_rollin_ties(int(self.n - sizes.sum()))
        if sparse is not None:
            # Positions inside each shuffled microbatch, not rollout IDs. A
            # single compaction per epoch keeps nonzero() off the PPO hot path.
            if (
                len(self.shards) != 1
                or nonzero is not None
                or sparse.shape != (self.n,)
            ):
                raise ValueError("sparse labels require a single unfiltered shard")
            order, starts, _ = orders[0]
            ids = self.shards[0].rows[:, 0].index_select(0, order)
            positions = sparse.index_select(0, ids).nonzero().flatten()
            ends = torch.from_numpy(np.stack((starts, starts + counts[0]), 1)).to(
                order.device
            )
            intervals = torch.searchsorted(positions, ends).cpu().tolist()
        bounds = None
        if len(self.shards) == 1 and self.shards[0].extents is not None:
            order, starts, _ = orders[0]
            bounds = self.shards[0].batch_extents(order, starts, sizes)
        for j, k in enumerate(sizes):
            if not k:
                yield None
                continue
            parts = []
            width = 0
            for i, (order, starts, widths) in enumerate(orders):
                if count := int(counts[i, j]):
                    start = int(starts[j])
                    parts.append(
                        self.shards[i].take(order[start : start + count], self.labels)
                    )
                    width = max(width, int(widths[j]))
            dims = None
            if bounds is not None:
                # Preserve nonempty dimensions when a particular piece has
                # no special actions but other DDP ranks use the projection.
                limits = (width, *self.extents[1:])
                used = tuple(min(cap, max(1, n)) for cap, n in zip(limits, bounds[j]))
                self.trim_slots += np.multiply(k, used)
                self.trim_capacity += np.multiply(k, limits)
                width, quotes, options, draws = used
                dims = (width, None, quotes, options, draws)
            self.token_slots += k * width
            self.token_capacity += k * self.max_tokens
            batch = self._assemble(parts, k, width, dims)
            if sparse is not None:
                lo, hi = intervals[j]
                batch = (*batch, positions[lo:hi] - int(starts[j]))
            yield batch

    def _assemble(self, parts, k, width, dims=None):
        # A replica on every collection device is the common case. Only
        # send small row IDs and supervision to the loss reduction device.
        # An empty worker, partial update or different number of learners
        # can use ordinary DataParallel scatter without dummy observations.
        local = tuple(t[1].device for t in parts) == self.replica_devices
        if local:
            inputs = LocalInputs(self._decode(part[1], width, dims) for part in parts)
            self.local_rows += k
            self.local_bytes += sum(p[1].nbytes for p in parts[1:])
        else:
            inputs = self._decode(self._join(parts, 1), width, dims)
        return (
            self._join(parts, 0),
            inputs,
            self._join(parts, 2) if self.labels else None,
        )

    def _join(self, parts, index):
        tensors = [p[index].to(self.device, non_blocking=True) for p in parts]
        return torch.cat(tensors) if len(tensors) > 1 else tensors[0]

    def _decode(self, packed, width, dims=None):
        result = []
        for i, (field, spec) in enumerate(
            zip(packed.split(self.words, dim=1), self.fields, strict=True)
        ):
            extent = width if i == 1 else None
            if dims is not None and i in WIDTH:
                extent = dims[WIDTH[i]]
            if extent is not None and extent < spec[2][0]:
                logical, stored, shape, _ = spec
                shape = (extent, *shape[1:])
                spec = logical, stored, shape, prod(shape)
            result.append(decode_field(field, *spec))
        return tuple(result)

    def epoch(self, size, microbatch, *, sparse=None):
        if hasattr(self, "partition"):
            schedule = self.partition
        else:
            schedule = [
                (k, logical, first, last)
                for logical, _, _ in _splits(self.n, size)
                for k, first, last in _splits(logical, microbatch)
            ]
        stream = self.batches([row[0] for row in schedule], sparse=sparse)
        for (_, logical, first, last), batch in zip(schedule, stream, strict=True):
            yield batch[0], logical, first, last, *batch[1:]
