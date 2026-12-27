"""Pack WU minibatches on their collection devices.

The immutable rollout has its own row order per IPC bank. The learner uses
path order for GAE and PRISM. Carry both indices through the same shuffle.
"""

import os
from math import prod

import numpy as np
import torch

from . import hand_forecast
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


class _Shard:
    def __init__(self, bank, indices, columns, local):
        self.bank = bank
        device = bank.data.device

        def upload(x):
            return torch.from_numpy(x).to(device, non_blocking=True)

        slots = np.asarray(indices, dtype=np.int64)
        self.rows = upload(np.column_stack((slots, bank.rows[slots[:, 1], :2])))
        self.column = upload(columns)
        self.local = upload(local)
        sizes = upload(bank.layouts)
        self.offset = sizes.cumsum(1) - sizes
        self.sizes = sizes

    def take(self, selection, labels):
        ids, rows, base, layout = self.rows.index_select(0, selection).unbind(1)
        # Offsets into the complete bank can exceed 2**31 words. Never
        # index a short row's padding past the end of the final allocation.
        start = self.offset.index_select(0, layout).index_select(1, self.column)
        used = self.sizes.index_select(0, layout).index_select(1, self.column)
        padding = self.local >= used
        index = start.add_(base[:, None]).add_(self.local).masked_fill_(padding, 0)
        packet = self.bank.data.index_select(0, index.flatten()).view_as(index)
        result = (ids, packet.masked_fill_(padding, 0))
        if labels:
            result += (self.bank.truth.index_select(0, rows),)
        return result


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

    def _read(self, k, remaining, orders, cursors):
        # Proportional sampling without replacement keeps the amount of peer
        # traffic known before launch. Every row is used exactly once per epoch.
        left = k
        parts = []
        for i, shard in enumerate(self.shards):
            start = cursors[i]
            available = len(orders[i]) - start
            count = (left * available + remaining // 2) // remaining
            if count:
                piece = shard.take(orders[i][start : start + count], self.labels)
                parts.append(piece)
                cursors[i] += count
                left -= count
                if not left:
                    break
            remaining -= available
        # A replica on every collection device is the common case. Only
        # send small row IDs and supervision to the loss reduction device.
        # An empty worker, partial update or different number of learners
        # can use ordinary DataParallel scatter without dummy observations.
        local = tuple(t[1].device for t in parts) == self.replica_devices
        if local:
            inputs = LocalInputs(self._decode(part[1]) for part in parts)
            self.local_rows += k
            self.local_bytes += sum(p[1].nbytes for p in parts[1:])
        else:
            inputs = self._decode(self._join(parts, 1))
        return (
            self._join(parts, 0),
            inputs,
            self._join(parts, 2) if self.labels else None,
        )

    def _join(self, parts, index):
        tensors = [p[index].to(self.device, non_blocking=True) for p in parts]
        return torch.cat(tensors) if len(tensors) > 1 else tensors[0]

    def _decode(self, packed):
        return tuple(
            decode_field(field, *spec)
            for field, spec in zip(
                packed.split(self.words, dim=1), self.fields, strict=True
            )
        )

    def epoch(self, size, microbatch):
        orders = [
            torch.randperm(len(s.rows), device=s.bank.data.device) for s in self.shards
        ]
        cursors = [0] * len(orders)
        remaining = self.n
        if hasattr(self, "partition"):
            for k, logical, first, last in self.partition:
                ids, inputs, truth = self._read(k, remaining, orders, cursors)
                remaining -= k
                yield ids, logical, first, last, inputs, truth
            if remaining:
                raise RuntimeError("unconsumed WU DDP rows")
            return
        for logical, _, _ in _splits(self.n, size):
            for k, first, last in _splits(logical, microbatch):
                ids, inputs, truth = self._read(k, remaining, orders, cursors)
                remaining -= k
                yield ids, logical, first, last, inputs, truth
