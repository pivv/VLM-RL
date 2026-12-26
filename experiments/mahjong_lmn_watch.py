"""Read-only observer for a local L/M/N run. Independent of trainer lifetime."""

import argparse
import fcntl
import json
import subprocess
import sys
import time
from datetime import UTC, datetime
from pathlib import Path

ROOT = Path("runs/mj-lmn-1024")
INTERVAL = 15
TIMEOUT = 15 * 60


def locked(path):
    if not path.exists():
        return False
    with path.open() as f:
        try:
            fcntl.flock(f, fcntl.LOCK_SH | fcntl.LOCK_NB)
        except BlockingIOError:
            return True
    return False


def tail(path, size=131072):
    if not path.exists():
        return ""
    with path.open("rb") as f:
        f.seek(max(0, path.stat().st_size - size))
        return f.read().decode(errors="replace")


def latest(path, *, updates=False):
    # The last line may still be in flight when the worker flushes its log.
    for line in reversed(tail(path).split("\n")[:-1]):
        if line.startswith("{"):
            row = json.loads(line)
            if row["kind"] == "self_play":
                return (
                    row["iteration"] if updates else row["iteration"] * row["matches"]
                )
    return 0


def status(root, now):
    plan = json.loads((root / "plan.json").read_text())
    updates = plan.get("progress_unit") == "updates"
    target = plan["training_updates"] if updates else plan["training_matches_each"]
    active, failed, delayed, progress = [], [], [], {}
    for key, path in plan["paths"].items():
        folder = Path(path)
        metrics = folder / "metrics.jsonl"
        log = folder.with_suffix(".log")
        n = progress[key] = latest(metrics, updates=updates)
        if n >= plan.get("targets", {}).get(key, target):
            continue
        if locked(log):
            active.append(key)
            start = metrics if metrics.exists() else folder / "config.json"
            if start.exists() and now - start.stat().st_mtime >= TIMEOUT:
                delayed.append(key)
        elif n or (folder / "config.json").exists():
            failed.append(key)
    if (root / "summary.json").exists():
        phase, detail = "complete", "summary.json"
    elif not locked(root / "run.lock"):
        phase, detail = "stopped", "run.log"
    elif failed:
        # A parallel sibling can still be running after one trainer exits.
        phase, detail = "stopped", ", ".join(failed)
    elif delayed:
        phase, detail = "stalled", ", ".join(delayed)
    elif active:
        phase, detail = "training", ", ".join(active)
    else:
        # GRP fitting, learning probes, paired games and the call audit.
        # The watcher's own heartbeat must never count as evaluation progress.
        files = [
            root / "plan.json",
            *root.glob("*.log"),
            root / "learning.json",
            root / "duels.json",
            root / "grp.json",
            root / "calls.json",
        ]
        stamp = max(p.stat().st_mtime for p in files if p.exists())
        phase = "stalled" if now - stamp >= TIMEOUT else "running"
        detail = "GRP / 평가"
    return {
        "checked_at": datetime.fromtimestamp(now, UTC).isoformat(),
        "phase": phase,
        "detail": detail,
        **({"updates": progress} if updates else {"matches": progress}),
        "target": target,
        **({"targets": plan["targets"]} if "targets" in plan else {}),
    }


def message(row):
    heading = {
        "stopped": "학습 또는 평가가 중단됐습니다",
        "stalled": "15분 동안 진행 기록이 없습니다",
        "complete": "학습과 대결이 끝났습니다",
        "error": "상태 확인에 실패했습니다",
        "test": "로컬 알림 연결을 확인했습니다",
    }[row["phase"]]
    counts = "    ".join(
        f"{k}  {v:,}/{row.get('targets', {}).get(k, row['target']):,}"
        for k, v in row.get("updates", row.get("matches", {})).items()
    )
    return f"{heading}\n\n{counts}\n{row['detail']}\n{ROOT}"


def popup(text, test):
    import tkinter as tk

    window = tk.Tk()
    window.title("VLM-RL · 마작 학습과 평가")
    tk.Label(
        window,
        text=text,
        font=("NanumGothic", 13),
        padx=28,
        pady=22,
        justify="left",
        wraplength=640,
    ).pack()
    tk.Button(window, text="확인", command=window.destroy, width=12).pack(pady=(0, 18))
    window.update()
    print("Window mapped", bool(window.winfo_ismapped()), flush=True)
    if test:
        window.after(3500, window.destroy)
    window.mainloop()


def alert(row):
    text = message(row)
    try:
        subprocess.run([sys.executable, __file__, "--show", text], check=True)
    except subprocess.CalledProcessError:
        # WSL distributions without Tk may still supply X11's xmessage.
        subprocess.run(
            [
                "xmessage",
                "-center",
                "-title",
                "VLM-RL Mahjong",
                f"Mahjong {row['phase']} {row.get('updates', row.get('matches'))}\nSee {ROOT}/status.json",
            ],
            check=True,
        )


def watch(root, desktop):
    # Do not repeatedly notify while a single stall persists. A recovery
    # resets the alert, so a second stall on the same model is still visible.
    last = None
    with (root / "watch.lock").open("a") as guard:
        fcntl.flock(guard, fcntl.LOCK_EX | fcntl.LOCK_NB)
        while True:
            now = time.time()
            try:
                row = status(root, now)
            except (OSError, KeyError, ValueError) as exc:
                row = {
                    "phase": "error",
                    "detail": str(exc),
                    "matches": {},
                    "target": 0,
                    "checked_at": datetime.now(UTC).isoformat(),
                }
            phase = row["phase"]
            key = (phase, row["detail"])
            encoded = json.dumps(row, ensure_ascii=False)
            tmp = root / "status.tmp"
            tmp.write_text(encoded + "\n")
            tmp.replace(root / "status.json")
            if key != last:
                with (root / "events.jsonl").open("a") as stream:
                    stream.write(encoded + "\n")
                print(encoded, flush=True)
                if desktop and phase in ("complete", "stopped", "stalled", "error"):
                    # Keep the GUI alive at exit. During a stall, continue
                    # checking while the acknowledgement is pending.
                    if phase in ("complete", "stopped"):
                        # A restarted job needs a new observer even if the
                        # user hasn't dismissed this terminal message yet.
                        fcntl.flock(guard, fcntl.LOCK_UN)
                        alert(row)
                    else:
                        subprocess.Popen([sys.executable, __file__, "--alert", encoded])
            if phase in ("stopped", "complete"):
                return
            last = key
            time.sleep(INTERVAL)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--desktop", action="store_true")
    parser.add_argument("--test-alert", action="store_true")
    parser.add_argument("--show", help=argparse.SUPPRESS)
    parser.add_argument("--alert", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.show:
        popup(args.show, False)
    elif args.alert:
        alert(json.loads(args.alert))
    else:
        if args.test_alert:
            row = status(ROOT, time.time())
            popup(
                message(
                    {
                        **row,
                        "phase": "test",
                        "detail": "중단 · 15분 정체 · 완료 시 표시",
                    }
                ),
                True,
            )
        watch(ROOT, args.desktop)
