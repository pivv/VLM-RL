"""Transfer mixed WU decisions and PPO replay with one bounded staging buffer."""

import torch

from . import decision_tokens as decisions
from . import wait_profiles


def _transfer(views, device):
    # One pinned allocation per minibatch. Torch's pinned allocator tracks
    # the stream until DMA finishes. All slices are aligned, including the
    # bool mask and integer tables on odd-sized tail minibatches.
    sizes = [a.nbytes for a in views]
    total = sum((s + 7) // 8 * 8 for s in sizes)
    staging = torch.empty(
        total, dtype=torch.uint8, pin_memory=torch.device(device).type == "cuda"
    )
    destination = staging.numpy()
    layout = []
    offset = 0
    for src, size in zip(views, sizes, strict=True):
        destination[offset : offset + size].view(src.dtype).reshape(src.shape)[:] = src
        layout.append((offset, size, torch.from_numpy(src).dtype, src.shape))
        offset += (size + 7) // 8 * 8
    data = staging.to(device, non_blocking=True)
    return [
        data[start : start + size].view(dtype).reshape(shape)
        for start, size, dtype, shape in layout
    ]


def upload(batch, inputs, codes, device):
    """Use the existing decision and wait logic for rollout and training."""
    base = [x.numpy() for x in inputs]
    if len(base) != 12:
        raise ValueError("unexpected WU transfer schema")
    _, tokens, choices, *_ = base
    outcomes = base[7]
    standing = wait_profiles.standing_inputs(batch, tokens, choices, outcomes)
    width, decisions_host = decisions.host_pack(batch, choices, outcomes.shape[1])
    arrays = (*base, codes, *standing, *decisions_host)
    packed = _transfer(arrays, device)
    # These four arrays are embedding indices. They can arrive from compressed
    # replay (uint8/int16) or an uncompressed policy/preview call (int64).
    for i in (1, 2, 6, 7):
        packed[i] = packed[i].long()
    codes = packed[12]
    shape_codes = codes[:, 4:]
    # int16 bit union over the 34 wait types, without expanding 34 x 15.
    while shape_codes.size(-1) > 1:
        half = (shape_codes.size(-1) + 1) // 2
        shape_codes = shape_codes[..., :half] | shape_codes[..., -half:]
    ref = wait_profiles.standing_table(packed[7], *packed[13:16])
    routes = decisions.route(packed[2], packed[7], width, *packed[16:])
    return (*packed[:12], shape_codes.squeeze(-1), ref, codes[:, :4], *routes)
