"""Run the existing experiment CLI with a wall-clock limit and saved timing."""

import argparse
import json
import os
import subprocess
import sys
import time
import uuid
from pathlib import Path


def run_command(command, log_path, seconds, cwd):
    started = time.perf_counter()
    with log_path.open("w", encoding="utf-8") as log:
        process = subprocess.Popen(command, cwd=cwd, stdout=log, stderr=subprocess.STDOUT,
                                   creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0)
        print('Experiment process ID:', process.pid, flush=True)
        try:
            code = process.wait(timeout=seconds)
        except subprocess.TimeoutExpired:
            if os.name == "nt":
                subprocess.run(["taskkill", "/PID", str(process.pid), "/T", "/F"],
                               stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=False)
            if process.poll() is None:
                process.kill()
            process.wait(timeout=15)
            code = 124
    return {"exit_code": code, "wall_seconds": time.perf_counter() - started,
            "limit_seconds": seconds, "command": command}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seconds", type=int, required=True)
    parser.add_argument("--jobs", type=int, default=4)
    args = parser.parse_args()
    if args.seconds < 1 or args.jobs < 1:
        parser.error("Positive time and worker limits are required")
    project = Path(__file__).resolve().parents[1]
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    before = {p for p in output.iterdir() if p.is_dir()}
    token = uuid.uuid4().hex[:8]
    command = [sys.executable, "-m", "src.cli", "run", str(args.config.resolve()),
               "--jobs", str(args.jobs), "--output", str(output)]
    print("START", args.config, "limit_seconds", args.seconds, "jobs", args.jobs, flush=True)
    result = run_command(command, output / f"command-{token}.log", args.seconds, project)
    result["runs"] = [p.relative_to(project).as_posix()
                      for p in output.iterdir() if p.is_dir() and p not in before]
    result["log"] = (output / f"command-{token}.log").relative_to(project).as_posix()
    (output / f"timing-{token}.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2), flush=True)
    raise SystemExit(result["exit_code"])


if __name__ == "__main__":
    main()
