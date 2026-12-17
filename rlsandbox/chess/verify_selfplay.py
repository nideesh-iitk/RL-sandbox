"""Replay self-play reports with checked legal moves and inspect outcomes."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
from .rules import Game, Position


def verify(report_path, manifest_path):
    report = json.loads(Path(report_path).read_text())
    manifest_bytes = Path(manifest_path).read_bytes()
    if hashlib.sha256(manifest_bytes).hexdigest() != report["manifest_sha256"]:
        raise ValueError("Arena manifest hash mismatch")
    manifest = json.loads(manifest_bytes)
    counts = Counter()
    outcomes = Counter()
    for index, round_ in enumerate(report["rounds"]):
        expected = [(kind, fen, color) for kind,fen in manifest[index] for color in (1,-1)]
        observed = [(g["kind"],g["fen"],g["candidate_color"]) for g in round_["arena"]["games"]]
        if observed != expected:
            raise ValueError("Arena does not match frozen manifest")
        for source, records in (("training",round_["training"]), ("arena",round_["arena"]["games"])):
            for record in records:
                game = Game(Position.from_fen(record["fen"]))
                for move in record["moves"]:
                    if game.outcome() is not None:
                        raise ValueError("Move after terminal outcome")
                    game.play(move)
                    counts["moves"] += 1
                outcome = game.outcome() or "cap"
                if outcome != record["outcome"]:
                    raise ValueError("Incorrect terminal outcome")
                if source == "arena":
                    score = .5 if outcome in ("draw","cap") else float(
                        outcome == ("white" if record["candidate_color"] == 1 else "black"))
                    if score != record["score"]:
                        raise ValueError("Incorrect arena score")
                counts[source+"_games"] += 1
                outcomes[source+"_"+outcome] += 1
    return dict(counts),dict(outcomes)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report")
    parser.add_argument("manifest")
    args=parser.parse_args()
    print(json.dumps(verify(args.report,args.manifest),indent=2))


if __name__=="__main__":
    main()
