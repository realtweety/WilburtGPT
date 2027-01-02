"""Launch or resume the full v7 run in a detached local process."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--resume", action="store_true")
    a = p.parse_args()
    root = Path(__file__).resolve().parents[1]
    runs = root / "v7/runs"
    runs.mkdir(parents=True, exist_ok=True)
    run, log, pidfile = (runs / name for name in ("full_3b", "full_3b.log", "full_3b.pid.json"))
    if pidfile.exists():
        pid = json.loads(pidfile.read_text())["pid"]
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            pass
        else:
            p.error(f"Recorded process {pid} is still running")
    if a.resume and not (run / "last.pt").is_file():
        p.error("No checkpoint to resume")
    if not a.resume and (run.exists() or log.exists()):
        p.error("Run or log already exists")
    cmd = [sys.executable, "-u", "-m", "v6.train", "--model-config", "v7/configs/model.json",
           "--train-config", "v7/configs/train.json", "--data", "v7/data/general_3b",
           "--run", "v7/runs/full_3b"]
    if a.resume:
        cmd.append("--resume")
    env = dict(os.environ, OMP_NUM_THREADS="4", RAYON_NUM_THREADS="4")
    with log.open("ab" if a.resume else "xb") as stream:
        proc = subprocess.Popen(cmd, cwd=root, env=env, stdin=subprocess.DEVNULL,
                                stdout=stream, stderr=subprocess.STDOUT, start_new_session=True)
    pidfile.write_text(json.dumps({"pid": proc.pid, "started_unix": time.time(), "command": cmd}, indent=2) + "\n")
    print(f"Started PID {proc.pid}; log {log}")


if __name__ == "__main__":
    main()
