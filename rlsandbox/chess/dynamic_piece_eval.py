"""Replay exposed tactical fixtures with dynamic piece groups and discounted wins."""
import argparse
import hashlib
import json
from multiprocessing import Pool
from pathlib import Path
from time import monotonic

import numpy as np

from .rules import Position, Game
from .selfplay import Network, search


def initialize(checkpoint):
    global model
    model = Network.load(checkpoint)


def evaluate(job):
    row, budget, grouped, discount = job
    details = {}
    start = monotonic()
    moves, visits = search(model, Game(Position.from_fen(row["fen"])),
                           np.random.default_rng(0), budget,
                           piece_priority=grouped, discount=discount, diagnostics=details)
    choice = moves[int(np.argmax(visits))].uci()
    return dict(fen=row["fen"], group=row["group"], budget=budget,
                grouped=grouped, discount=discount, move=choice,
                hit=choice in row["forced"], seconds=monotonic()-start,
                piece_scores=[{k:v for k,v in p.items() if k!="moves"} for p in details["pieces"]])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint",type=Path)
    parser.add_argument("output",type=Path)
    parser.add_argument("--workers",type=int,default=8)
    parser.add_argument("--fixture",type=Path,default=Path("results/chess/piece-prior-probe.json"))
    args = parser.parse_args()
    rows = json.loads(args.fixture.read_text())
    report = {"checkpoint_sha256":hashlib.sha256(args.checkpoint.read_bytes()).hexdigest(),
              "fixture":str(args.fixture),
              "fixture_sha256":hashlib.sha256(args.fixture.read_bytes()).hexdigest(),
              "records":[]}
    with Pool(args.workers, initialize, (args.checkpoint,)) as pool:
        for budget in (32, 512, 8192):
            subset = [row for row in rows if budget != 8192 or row["group"]=="mate-two"]
            jobs = [(row,budget,grouped,discount) for grouped in (False,True)
                    for discount in (1.,.99) for row in subset]
            records = pool.map(evaluate, jobs, chunksize=1)
            report["records"].extend(records)
            args.output.write_text(json.dumps(report,indent=2))
            for grouped in (False,True):
                for discount in (1.,.99):
                    selected = [r for r in records if r["grouped"]==grouped and r["discount"]==discount]
                    print(budget,grouped,discount,
                          {g:sum(r["hit"] for r in selected if r["group"]==g)
                           for g in sorted({r["group"] for r in selected})},flush=True)


if __name__=="__main__":
    main()
