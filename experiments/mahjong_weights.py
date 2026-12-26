"""Export policy and configuration for inference with mahjong_mixed.load."""

import argparse
from pathlib import Path

import torch

from experiments.mahjong_mixed import load
from experiments.run_storage import atomic


def export(checkpoint, out):
    if out.exists():
        raise FileExistsError(out)
    saved = torch.load(checkpoint, map_location="cpu", weights_only=True, mmap=True)
    out.parent.mkdir(exist_ok=True, parents=True)
    with atomic(out) as f:
        torch.save({"config": saved["config"], "policy": saved["policy"]}, f)
    # Ensure the exported model can actually be opened by the evaluation runner.
    policy = load(out)
    for k, v in policy.state_dict().items():
        torch.testing.assert_close(v, saved["policy"][k], rtol=0, atol=0)
    return sum(p.numel() for p in policy.parameters())


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("checkpoint", type=Path)
    ap.add_argument("out", type=Path)
    args = ap.parse_args()
    params = export(args.checkpoint, args.out)
    print(
        f"{args.out}  {params:,} parameters  {args.out.stat().st_size / 2**20:.3f} MiB"
    )
