"""WQ CPU timing for the table-key ablation at initialization."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from experiments.mahjong_mixed import policy_from_config
from experiments.mahjong_observer_data import wk_config
from experiments.mahjong_observer_fit import samples
from vlm_rl.envs.mahjong import yaku_distance as yd
from vlm_rl.envs.mahjong.constants import PAD_HAND


def coverage(rows):
    # A candidate's wait can differ from all four neighbors of the *discard*.
    # Count only legal, physically possible ron quotes of the played discard.
    counts = {"actions": 0, "outside_cut": 0, "outside_inventory": 0, "unique_waits": 0}
    for obs, a, *_ in rows:
        if obs.choices[a, 0] != 1:
            continue
        r = obs.outcomes
        keep = (
            (r[:, yd.PARENT] == a + 1)
            & (r[:, yd.MODE] == yd.RON)
            & (r[:, yd.UNSEEN] > 0)
        )
        waits = set((r[keep, yd.WAIT] - 1) % 34)
        if not waits:
            continue

        def nearby(face):
            face = int(face)
            if face >= 27:
                return {face}
            return {f for f in range(face - 2, face + 3) if f // 9 == face // 9}

        cut = (obs.tokens[obs.choices[a, 2] - 1, 1] - 1) % 34
        union = set().union(
            *(nearby((f - 1) % 34) for f in obs.tokens[:PAD_HAND, 1] if f)
        )
        counts["actions"] += 1
        counts["outside_cut"] += int(bool(waits - nearby(cut)))
        counts["outside_inventory"] += int(bool(waits - union))
        counts["unique_waits"] += len(waits)
    return counts


@torch.inference_mode()
def run(folder, batch=32, loops=40):
    torch.set_num_threads(1)
    models = {}
    cfg = wk_config("WQ")
    cfg.pop("hand_table", None)
    cfg.pop("table_self", None)
    cfg.pop("table_reads", None)
    cfg.pop("draw_recovery", None)  # Archived observations precede the draw audit.
    for name, width, faces, compact in (
        ("old_table", 96, False, False),
        ("expanded", 96, True, False),
        ("wq", 96, True, True),
        ("wide", 128, True, True),
    ):
        torch.manual_seed(1222)
        models[name] = policy_from_config(
            dict(
                cfg,
                width=width,
                face_memory=faces,
                compact_waits=compact,
                table_details=faces,
            )
        ).eval()
    data = samples(folder, True)
    lengths = np.array([5 + len(o.tokens) - PAD_HAND for o, *_ in data])
    generator = np.random.default_rng(1222)
    selected = generator.choice(len(data), size=batch, replace=False)
    obs = [data[i][0] for i in selected]
    inputs = {key: policy._inputs(obs) for key, policy in models.items()}
    captured = {}
    for name, policy in models.items():

        def capture(_m, x, kwargs, key=name):
            captured[key] = x, kwargs

        with policy.actor_decoder.decoder.register_forward_pre_hook(
            capture, with_kwargs=True
        ):
            policy(inputs[name], actor_only=True)

    def bench(kind, n):
        times = {key: [] for key in models}
        for i in range(n + 4):
            for key in generator.permutation(list(times)):
                p = models[key]
                start = perf_counter()
                if kind == "prepare":
                    p._inputs(obs)
                elif kind == "decoder":
                    args, kwargs = captured[key]
                    p.actor_decoder.decoder(*args, **kwargs)
                else:
                    p(
                        inputs[key],
                        actor_only=kind == "actor",
                        action_values=kind == "both",
                    )
                if i >= 4:
                    times[key].append((perf_counter() - start) * 1000)
        return {key: float(np.median(values)) for key, values in times.items()}

    return {
        "scope": "CPU, one thread, inference only, encoded observations",
        "batch": batch,
        "loops": loops,
        "padded_keys": {k: v[0][2].memory.shape[1] for k, v in captured.items()},
        "parameters": {
            k: sum(p.numel() for p in m.parameters()) for k, m in models.items()
        },
        "keys_p10_p50_p90": np.percentile(lengths, [10, 50, 90]).tolist(),
        "median_ms": {
            k: bench(k, loops) for k in ("prepare", "decoder", "actor", "both")
        },
        "ron_coverage": coverage(data),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    args = parser.parse_args()
    print(json.dumps(run(args.folder), indent=2))
