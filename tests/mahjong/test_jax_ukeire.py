"""Check accelerated discard widths against the independent CPU rules."""

from random import Random

import numpy as np
import pytest

jax = pytest.importorskip("jax")
pytest.importorskip("mahjax")


def test_batched_draw_masks_and_available_widths():
    from vlm_rl.envs.mahjong.hands import ORPHANS
    from vlm_rl.envs.mahjong.shape import _available, distance
    from vlm_rl.parallel.ukeire import discard_draws, tile_context

    rng = Random(1222)
    examples = [
        [*ORPHANS, 1],
        [0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 33],
        [3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 6, 7],
        [0, 0, 2, 2, 9, 9, 11, 11, 19, 19, 33, 33, 31, 5],
        [27, 27],
        [28] * 3 + [3, 4],
    ]
    for size in (14, 11, 8, 5, 2):
        for _ in range(42):
            examples.append([i // 4 for i in rng.sample(range(136), size)])
    hand = np.stack([np.bincount(h, minlength=34) for h in examples]).astype(np.int32)
    seen = np.array([[rng.randint(v, 4) for v in row] for row in hand], np.int32)

    def run(h, v):
        return *discard_draws(h), tile_context(h, v)

    sh, mask, local = jax.device_get(jax.jit(jax.vmap(run))(hand, seen))
    for i, h in enumerate(hand.tolist()):
        for k, c in enumerate(h):
            if c == 0:
                assert sh[i, k] == 14 and not mask[i, k].any()
                continue
            h[k] -= 1
            expected, m = distance(h)
            h[k] += 1
            assert sh[i, k] == expected, (h, k, sh[i, k], expected)
            assert np.array_equal(
                mask[i, k], [bool(m & (1 << j)) for j in range(34)]
            ), (h, k)
            kinds, copies = _available(m, seen[i].tolist())
            np.testing.assert_allclose(local[i, k, 5:7], [kinds / 10, copies / 32])
            for col, off in enumerate(range(-2, 3)):
                valid = off == 0 or (k < 27 and (k + off) // 9 == k // 9)
                assert local[i, k, col] == (1 - seen[i, k + off] / 4 if valid else -1)
