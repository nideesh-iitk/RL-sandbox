"""Paired deterministic self-play throughput benchmark (not a strength test)."""
import argparse
import hashlib
import json
import platform
from pathlib import Path
from time import perf_counter

import numpy as np

from .rules import Position
from .search_cache import CachedNetwork
from .selfplay import Network, curriculum_position, play_game


def digest(samples, trace):
    h = hashlib.sha256(json.dumps(trace, sort_keys=True).encode())
    for x, actions, policy, value in samples:
        for array in (x, actions, policy):
            h.update(array.tobytes())
        h.update(repr(value).encode())
    return h.hexdigest()


def benchmark(checkpoint, games=8, simulations=48, limit=32, capacity=12000,
              seed=346151, trials=3):
    if min(games, simulations, limit, capacity, trials) < 1:
        raise ValueError("positive budgets required")
    model = Network.load(checkpoint)
    rng = np.random.default_rng(seed)
    starts = [Position.from_fen() if i % 4 == 0 else curriculum_position(rng, True)
              for i in range(games)]
    results = []
    for trial in range(trials):
        row = {}
        for name in (("uncached", "cached") if trial % 2 == 0 else ("cached", "uncached")):
            start = perf_counter()
            actor = CachedNetwork(model, capacity) if name == "cached" else model
            records = []
            for i, position in enumerate(starts):
                samples, trace = play_game(actor, actor, position,
                                           np.random.default_rng(seed+i),
                                           simulations, limit, training=True)
                records.append({"fen": position.fen(), "plies": len(trace["moves"]),
                                "outcome": trace["outcome"], "digest": digest(samples, trace)})
            row[name] = {"seconds": perf_counter()-start, "games": records}
            if name == "cached":
                row[name]["stats"] = actor.stats()
        if row["uncached"]["games"] != row["cached"]["games"]:
            raise RuntimeError("cache changed the trajectory or targets")
        results.append(row)
    med = {name: float(np.median([r[name]["seconds"] for r in results]))
           for name in ("uncached", "cached")}
    return {"checkpoint_sha256": hashlib.sha256(Path(checkpoint).read_bytes()).hexdigest(),
            "python": platform.python_version(), "numpy": np.__version__,
            "config": dict(games=games, simulations=simulations, limit=limit,
                           capacity=capacity, seed=seed, trials=trials),
            "median_seconds": med, "median_speedup": med["uncached"]/med["cached"],
            "trials": results}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint")
    parser.add_argument("output")
    for name, default in (("games", 8), ("simulations", 48), ("limit", 32),
                          ("capacity", 12000), ("seed", 346151), ("trials", 3)):
        parser.add_argument("--"+name, type=int, default=default)
    args = parser.parse_args()
    result = benchmark(args.checkpoint, args.games, args.simulations,
                       args.limit, args.capacity, args.seed, args.trials)
    with open(args.output, "x") as file:
        json.dump(result, file, indent=2)
    print(result["median_seconds"], "speedup", result["median_speedup"])


if __name__ == "__main__":
    main()
