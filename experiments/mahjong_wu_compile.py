"""Compile WU on a CPU node or check a shared image before allocating GPUs."""

import argparse
import os
import time


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--arch", type=int, default=90, help="90 for H100, 86 for RTX 3080 Ti"
    )
    parser.add_argument(
        "--check-only",
        action="store_true",
        help="fail on a cache miss without running NVRTC",
    )
    args = parser.parse_args()
    if not 50 <= args.arch <= 999:
        parser.error("expected a numeric architecture, e.g. --arch 90")
    if args.check_only:
        os.environ["WU_CUBIN_REQUIRED"] = "1"
    from vlm_rl.envs.mahjong import wt_kernels, wu_cubin

    print(f"WU sm_{args.arch}  cache {wu_cubin.cache_dir()}", flush=True)
    start = time.monotonic()
    image = wt_kernels.compile_cubin(args.arch)
    print(
        f"READY sm_{args.arch}  {len(image):,} bytes  {time.monotonic() - start:.2f}s",
        flush=True,
    )


if __name__ == "__main__":
    main()
