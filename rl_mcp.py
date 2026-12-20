import json
from pathlib import Path
from typing import Literal

from mcp.server.fastmcp import FastMCP
from pydantic import BaseModel

mcp = FastMCP("RL Sandbox")
REPORT = Path(__file__).resolve().parent / "results/chess/tactical-replay-next.json"
Stratum = Literal["all", "queen-mate-1", "rook-mate-1", "queen-mate-2", "rook-mate-2"]
GROUPS = {
    "queen-mate-1": "5-1", "rook-mate-1": "4-1",
    "queen-mate-2": "5-3", "rook-mate-2": "4-3",
}
CHECKPOINTS = {
    "initial": "models/chess/selfplay-initial.npz",
    "parent": "models/chess/selfplay-deeper.npz",
    "candidate": "models/chess/selfplay-next.npz",
}
NAMES = {value: key for key, value in CHECKPOINTS.items()}


class Counts(BaseModel):
    positions: int
    forced_hits: int
    immediate_hits: int


class Comparison(BaseModel):
    source: str
    simulations: int
    stratum: Stratum
    checkpoints: dict[str, Counts]
    candidate_minus_parent: int
    lost: int
    regained: int


@mcp.tool()
def compare_tactics(stratum: Stratum = "all") -> Comparison:
    """Compare recorded forced-mate picks on a fixed short-mate benchmark, not Elo."""
    runs = json.loads(REPORT.read_text(encoding="utf-8"))
    if len(runs) != 3 or {r["checkpoint"] for r in runs} != set(NAMES):
        raise ValueError("Expected the three checkpoints from the pinned replay")
    by_name = {}
    flags = {}
    layouts = None
    group = None if stratum == "all" else GROUPS[stratum]
    for run in runs:
        records = run["records"]
        keys = [(r["fen"], r["stratum"]) for r in records]
        if (len(keys) != 256 or len(set(keys)) != 256
                or run["simulations"] != 32 or (layouts is not None and keys != layouts)):
            raise ValueError("Replay must contain the same 256 boards at 32 simulations")
        layouts = keys
        selected = [r for r in records if group is None or r["stratum"] == group]
        if len(selected) != (256 if group is None else 64):
            raise ValueError("Short-mate group has an unexpected size")
        flags[NAMES[run["checkpoint"]]] = [r["forced"] for r in selected]
        by_name[NAMES[run["checkpoint"]]] = Counts(
            positions=len(selected),
            forced_hits=sum(r["forced"] for r in selected),
            immediate_hits=sum(r["immediate"] for r in selected),
        )
    return Comparison(
        source="results/chess/tactical-replay-next.json",
        simulations=32,
        stratum=stratum,
        checkpoints=by_name,
        lost=sum(p and not c for p, c in zip(flags["parent"], flags["candidate"])),
        regained=sum(c and not p for p, c in zip(flags["parent"], flags["candidate"])),
        candidate_minus_parent=by_name["candidate"].forced_hits - by_name["parent"].forced_hits,
    )


@mcp.tool()
def list_models() -> dict:
    """Read the repository model registry; this does not train, evaluate, or promote anything."""
    return json.loads((REPORT.parents[2] / "models/index.json").read_text(encoding="utf-8"))


from chess_mcp_jobs import start, status, list_runs, stop, result

@mcp.tool()
def start_training(games: int = 12, simulations: int = 16, updates: int = 40,
                   pairs: int = 3, limit: int = 48, seed: int = 20261220) -> dict[str, object]:
    """Start one bounded local self-play generation warm-started from selfplay-next; returns experiment ID. Never overwrites models."""
    return start(games, simulations, updates, pairs, limit, seed)

@mcp.tool()
def get_training_status(run_id: str) -> dict[str, object]:
    """Read the state and bounded log tail of a local MCP training experiment."""
    return status(run_id)

@mcp.tool()
def list_experiments() -> list[dict[str, object]]:
    """List up to 50 local MCP experiments, including failed or stopped runs."""
    return list_runs()

@mcp.tool()
def stop_training(run_id: str) -> str:
    """Cancel an active experiment owned by this server; preserve partial artifacts."""
    return stop(run_id)

@mcp.tool()
def evaluate_model(run_id: str) -> dict[str, object]:
    """Verify the recorded legal moves and summarize the already-run frozen arena; never reopen it for selection."""
    return result(run_id)


if __name__ == "__main__":
    mcp.run()
