"""Small, disposable WU run using the production fleet and real log writer."""

import faulthandler
import gzip
import json
import sys
from contextlib import redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event, Thread
from time import perf_counter

import torch

from experiments import mahjong_recovery as recovery
from experiments import mahjong_wu_evaluation as evaluation
from experiments.mahjong_mixed import policy_from_config
from experiments.mahjong_wu_progress import probe_status
from experiments.mahjong_wu_sample import probe_snapshot
from experiments.run_storage import write_json


def _progress(out, stop, stream, trace=None):
    start = perf_counter()
    changed = start
    previous = None
    while not stop.wait(15):
        try:
            key, snapshot = probe_snapshot(out)
        except (OSError, ValueError, KeyError) as exc:
            print(f"WU E2E 진행 기록 확인 실패  {exc}", file=stream, flush=True)
            continue
        now = perf_counter()
        if key != previous:
            if previous is not None:
                changed = now
                if trace:
                    faulthandler.dump_traceback_later(120, file=trace)
            previous = key
        message = f"WU E2E +{now - start:.0f}s  {snapshot}"
        if now - changed >= 60:
            message += f"  진행 변화 없음 {now - changed:.0f}초  {out.parent / 'preflight.log'}"
        print(message, file=stream, flush=True)
        if (out.parent / "preflight.json").exists():
            probe_status(out.parent, message, scratch=out)


def check(args, train):
    if args.experiment != "WU" or not args.wu_tables or args.workers != args.shards:
        raise ValueError("WU probe needs one local worker per shard")
    started = perf_counter()
    args.until = 2
    with (
        TemporaryDirectory(prefix=".wu-e2e-", dir=args.out) as scratch,
        (args.out / "preflight.log").open("a") as trace,
    ):
        args.out = out = Path(scratch)
        message = f"WU E2E  검사 로그  {out / 'probe.log'}"
        print(message, flush=True)
        if (out.parent / "preflight.json").exists():
            probe_status(out.parent, message, scratch=out)
        write_json(
            out / "run.json", {"schedule": ["normal", "yaku"], "shards": args.shards}
        )
        stop = Event()
        reporter = Thread(
            target=_progress, args=(out, stop, sys.stdout, trace), daemon=True
        )
        faulthandler.dump_traceback_later(120, file=trace)
        reporter.start()
        try:
            with (out / "probe.log").open("w") as log, redirect_stdout(log):
                train(args)
        except BaseException:
            print((out / "probe.log").read_text()[-1800:], file=sys.stderr)
            raise
        finally:
            stop.set()
            reporter.join()
            faulthandler.cancel_dump_traceback_later()
        print("WU E2E  체크포인트·Adam 복원과 분석 파일 대조", flush=True)
        if (out.parent / "preflight.json").exists():
            probe_status(out.parent, "WU E2E  체크포인트·Adam 복원과 분석 파일 대조")
        state = recovery.recover(out)
        if state["iteration"] != 2 or not state["optimizer"]["state"]:
            raise RuntimeError("missing saved WU optimizer or update")
        policy = policy_from_config(state["config"])
        policy.load_state_dict(state["policy"], strict=True)
        opt = torch.optim.Adam(policy.parameters())
        opt.load_state_dict(state["optimizer"])
        for x in [
            *policy.parameters(),
            *(
                t
                for row in opt.state.values()
                for t in row.values()
                if torch.is_tensor(t)
            ),
        ]:
            if not torch.isfinite(x).all():
                raise ValueError("non-finite checkpoint")
        rows = [
            json.loads(x) for x in (out / "metrics.jsonl").read_bytes().splitlines()
        ]
        with gzip.open(evaluation.archive(out)) as stream:
            header, *data = map(json.loads, stream)
        if (
            header["commit"]["step"] != 2
            or [x["iteration"] for x in rows] != [1, 2]
            or [x["metrics"] for x in data] != rows
            or rows[0]["matches"] != args.shards
            or not all(row.get("ppo_steps", 0) > 0 for row in rows)
        ):
            raise ValueError("WU E2E metrics and archive disagree")
        if [(r["start"], r["iteration"]) for r in rows] != [("normal", 1), ("yaku", 2)]:
            raise ValueError("missing self-play or curriculum metrics")
        if not any(int(x["step"]) > 0 for x in opt.state.values()):
            raise ValueError("missing Adam step")
        print(
            json.dumps(
                {
                    "result": "PASS",
                    "check": "WU E2E",
                    "device": args.device,
                    "workers": args.workers,
                    "matches": rows[0]["matches"],
                    "ppo": [r["ppo_steps"] for r in rows],
                    "predictor_metrics": len(rows[0].get("predictor_metrics", {})),
                    "prism": rows[0].get("ppo_prism_pairs", 0),
                    "rollin": rows[0].get("prism_rollin_rows", 0),
                    "restored": state["iteration"],
                    "seconds": round(perf_counter() - started, 1),
                },
                ensure_ascii=False,
                allow_nan=False,
            ),
            flush=True,
        )
