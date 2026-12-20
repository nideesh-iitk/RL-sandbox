"""Bounded job controller for the existing chess policy/value trainer."""
import atexit
import json
import os
from pathlib import Path
import re
import secrets
import subprocess
import sys
import threading
import time
import uuid

ROOT = Path(__file__).resolve().parent
RUNS = ROOT / "runs" / "mcp-chess"
START = ROOT / "models/chess/selfplay-next.npz"
LOCK = threading.RLock()
ACTIVE = None
ID = re.compile(r"[0-9a-f]{32}")
MAX_SECONDS = 240


def write_status(folder, data):
    tmp = folder / "status.tmp"
    tmp.write_text(json.dumps(data, indent=2), encoding="utf-8")
    tmp.replace(folder / "status.json")


def folder_for(run_id):
    if not ID.fullmatch(run_id):
        raise ValueError("Invalid experiment ID")
    folder = RUNS / run_id
    if folder.is_symlink() or folder.resolve().parent != RUNS.resolve() or not (folder / "status.json").is_file():
        raise ValueError("Unknown experiment")
    return folder


def start(games, simulations, updates, pairs, limit, seed):
    global ACTIVE
    for name, value, low, high in (
        ("games", games, 4, 24), ("simulations", simulations, 4, 32),
        ("updates", updates, 1, 100), ("pairs", pairs, 1, 6),
        ("limit", limit, 12, 64), ("seed", seed, 0, 2**31-1),
    ):
        if type(value) is not int or not low <= value <= high:
            raise ValueError(f"{name} must be in [{low}, {high}]")
    with LOCK:
        if ACTIVE is not None:
            raise RuntimeError("One experiment at a time per server")
        if not START.is_file():
            raise FileNotFoundError("Missing repository selfplay-next checkpoint")
        run_id = uuid.uuid4().hex
        folder = RUNS / run_id
        folder.mkdir(parents=True, exist_ok=False)
        eval_seed = secrets.randbelow(2**31-1)
        args = [sys.executable, "-m", "rlsandbox.chess.selfplay", str(folder / "output"),
                "--rounds", "1", "--games", str(games), "--simulations", str(simulations),
                "--eval-simulations", str(simulations), "--updates", str(updates),
                "--pairs", str(pairs), "--full-limit", str(limit), "--end-limit", str(limit),
                "--seed", str(seed), "--eval-seed", str(eval_seed),
                "--checkpoint", str(START), "--close-curriculum"]
        data = dict(run_id=run_id, state="starting", seed=seed, eval_seed=eval_seed,
                    games=games, simulations=simulations, pairs=pairs, limit=limit,
                    updates=updates, timeout_seconds=MAX_SECONDS,
                    warm_start="models/chess/selfplay-next.npz",
                    started_at=time.time())
        write_status(folder, data)
        env = dict(os.environ, OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1",
                   MKL_NUM_THREADS="1")
        with (folder / "trainer.log").open("wb") as log:
            try:
                proc = subprocess.Popen(args, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT)
            except OSError:
                write_status(folder, dict(data, state="failed"))
                raise
        data["state"] = "running"
        ACTIVE = dict(proc=proc, folder=folder, data=data, stop=False)
        write_status(folder, data)
        threading.Thread(target=watch, args=(ACTIVE,), daemon=True).start()
        return dict(data)


def watch(job):
    global ACTIVE
    proc, folder, data = job["proc"], job["folder"], job["data"]
    timed_out = False
    try:
        code = proc.wait(timeout=MAX_SECONDS)
    except subprocess.TimeoutExpired:
        timed_out = True
        proc.kill()
        code = proc.wait()
    with LOCK:
        state = "timed_out" if timed_out else "cancelled" if job["stop"] else (
            "completed" if code == 0 and (folder / "output/report.json").is_file() else "failed")
        write_status(folder, dict(data, state=state, returncode=code, ended_at=time.time()))
        ACTIVE = None


def status(run_id):
    with LOCK:
        folder = folder_for(run_id)
        data = json.loads((folder / "status.json").read_text())
        if data["state"] in ("starting", "running") and (ACTIVE is None or ACTIVE["folder"] != folder):
            data["state"] = "unknown_after_server_restart"
        log = folder / "trainer.log"
        if log.is_file():
            with log.open("rb") as f:
                f.seek(max(0, log.stat().st_size - 2048))
                data["log_tail"] = f.read().decode("utf-8", errors="replace")
        return data


def list_runs():
    if not RUNS.exists():
        return []
    ids = sorted(p.name for p in RUNS.iterdir() if ID.fullmatch(p.name) and not p.is_symlink() and (p / "status.json").is_file())
    return [status(i) for i in ids[-50:]]


def stop(run_id):
    with LOCK:
        folder = folder_for(run_id)
        if ACTIVE is None or ACTIVE["folder"] != folder:
            raise ValueError("This experiment is not active in this server")
        proc = ACTIVE["proc"]
        if proc.poll() is not None:
            return "Already exited; poll status"
        ACTIVE["stop"] = True
        proc.kill()
        return "Cancellation requested; poll status"


def result(run_id):
    from rlsandbox.chess.verify_selfplay import verify
    state = status(run_id)
    if state["state"] != "completed":
        raise ValueError("Experiment has not completed successfully")
    out = folder_for(run_id) / "output"
    r = json.loads((out / "report.json").read_text())
    counts, outcomes = verify(out / "report.json", out / "manifest.json")
    row = r["rounds"][-1]
    arena = row["arena"]
    return dict(run_id=run_id, counts=counts, outcomes=outcomes,
                known_value_labels=row["known_value_labels"],
                replay_size=row["replay_size"], last_loss=row["losses"][-1],
                arena_score=arena["score"], by_kind=arena["by_kind"],
                paired_sign_p=arena["paired_sign_p"], gate_passed=arena["promoted"],
                champion=r["champion"], training_start_overlap=r["start_overlap"],
                manifest_sha256=r["manifest_sha256"],
                note="Recorded arena only; caps score neutral. No repository checkpoint is overwritten; no Elo or independent strength claim.")


def cleanup():
    with LOCK:
        if ACTIVE is not None and ACTIVE["proc"].poll() is None:
            ACTIVE["stop"] = True
            ACTIVE["proc"].kill()
            ACTIVE["proc"].wait()


atexit.register(cleanup)
