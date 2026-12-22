"""CPU-sized AlphaZero-inspired self-play: rules, learned priors/value, and PUCT.

No material reward, expert demonstrations, engine or tablebase. The explicit
endgame curriculum changes only start positions, never targets.
"""
from collections import Counter, deque
from dataclasses import dataclass, field
from pathlib import Path
import argparse
import hashlib
import json
import math
import numpy as np
from .rules import Position, Game, WHITE, BLACK, KING, QUEEN, ROOK, KNIGHT, BISHOP
from .search_cache import CachedNetwork

INPUT = 768 + 4 + 64 + 2
OUTPUT = 64 + 64 + 5
PROMOTION = {0: 0, QUEEN: 1, ROOK: 2, BISHOP: 3, KNIGHT: 4}


def encode(p, repetitions):
    x = np.zeros(INPUT, dtype=np.float32)
    for sq, piece in enumerate(p.board):
        if piece:
            plane = abs(piece) - 1 + 6 * (piece * p.turn < 0)
            x[plane * 64 + (sq if p.turn == WHITE else sq ^ 56)] = 1
    rights = "KQkq" if p.turn == WHITE else "kqKQ"
    x[768:772] = [c in p.castle for c in rights]
    if p.ep >= 0:
        x[772 + (p.ep if p.turn == WHITE else p.ep ^ 56)] = 1
    x[-2:] = min(p.halfmove, 100) / 100, min(repetitions, 3) / 3
    return x


def actions(p, moves):
    flip = 0 if p.turn == WHITE else 56
    return np.array([(m.src ^ flip, 64 + (m.dst ^ flip), 128 + PROMOTION[m.promotion])
                     for m in moves], dtype=np.int64)


def softmax(logits):
    e = np.exp(logits - np.max(logits))
    return e / e.sum()


class Network:
    """Factorized legal-action policy plus scalar value on a shared MLP."""
    def __init__(self, seed=0, width=48):
        rng = np.random.default_rng(seed)
        self.params = {
            "w": rng.normal(0, 0.09, (INPUT, width)).astype(np.float32),
            "b": np.zeros(width, np.float32),
            "p": rng.normal(0, 0.1, (width, OUTPUT)).astype(np.float32),
            "pb": np.zeros(OUTPUT, np.float32),
            "v": rng.normal(0, 0.1, width).astype(np.float32),
            "vb": np.zeros(1, np.float32),
        }
        self.m = {k: np.zeros_like(v) for k,v in self.params.items()}
        self.s = {k: np.zeros_like(v) for k,v in self.params.items()}
        self.step = 0

    def forward(self, x, a):
        w = self.params
        h = np.tanh(x @ w["w"] + w["b"])
        prob = softmax((h @ w["p"] + w["pb"])[a].sum(axis=1))
        value = float(np.tanh(h @ w["v"] + w["vb"][0]))
        return h, prob, value

    def predict(self, p, legal, repetitions):
        _, prior, value = self.forward(encode(p, repetitions), actions(p, legal))
        return prior, value

    def train_batch(self, samples, lr=0.001):
        w = self.params
        g = {k: np.zeros_like(v) for k,v in w.items()}
        policy_loss = value_loss = 0.
        known = sum(z is not None for _,_,_,z in samples)
        for x, a, target, z in samples:
            h, prob, value = self.forward(x, a)
            policy_loss -= float(target @ np.log(np.maximum(prob, 1e-12)))
            # Capped games supply search targets, but no fabricated value label.
            dp = np.bincount(a.ravel(), weights=np.repeat(prob-target, 3),
                             minlength=OUTPUT).astype(np.float32) / len(samples)
            dv = 0.
            if z is not None:
                value_loss += (value-z)**2
                dv = 2*(value-z)*(1-value*value)/known
            g["p"] += np.outer(h, dp)
            g["pb"] += dp
            g["v"] += h*dv
            g["vb"] += dv
            dh = (w["p"] @ dp + w["v"]*dv)*(1-h*h)
            g["w"] += np.outer(x, dh)
            g["b"] += dh
        self.step += 1
        for k in w:
            g[k] += 1e-5*w[k] if k in ("w","p","v") else 0
            self.m[k] = .9*self.m[k] + .1*g[k]
            self.s[k] = .999*self.s[k] + .001*g[k]**2
            w[k] -= lr*(self.m[k]/(1-.9**self.step))/(np.sqrt(self.s[k]/(1-.999**self.step))+1e-8)
        return {"policy_loss": policy_loss/len(samples),
                "value_loss": value_loss/known if known else None, "value_labels": known}

    def save(self, path, optimizer=True):
        state = dict(self.params)
        if optimizer:
            state.update(step=np.array(self.step), **{"m_"+k:v for k,v in self.m.items()},
                         **{"s_"+k:v for k,v in self.s.items()})
        np.savez_compressed(path, **state)

    @classmethod
    def load(cls, path):
        with np.load(path, allow_pickle=False) as data:
            model = cls(width=data["w"].shape[1])
            for k in model.params:
                model.params[k] = data[k].copy()
                if "step" in data:
                    model.m[k] = data["m_"+k].copy()
                    model.s[k] = data["s_"+k].copy()
            if "step" in data:
                model.step = int(data["step"])
        return model


@dataclass
class Node:
    prior: float = 1.
    n: int = 0
    total: float = 0.
    children: dict = field(default_factory=dict)
    pieces: tuple = ()
    proof: int | None = None  # exact WDL from this node's side to move
    @property
    def q(self):
        return self.total/self.n if self.n else 0.


def terminal_value(outcome, turn):
    return 0. if outcome == "draw" else (1. if outcome == ("white" if turn == WHITE else "black") else -1.)


def expand(node, moves, priors, piece_priority):
    node.children = {m: Node(float(pr)) for m, pr in zip(moves, priors)}
    if piece_priority:
        groups = {}
        for move, child in node.children.items():
            groups.setdefault(move.src, []).append((move, child))
        # One group per physical piece, with mobility-independent initial weight.
        weights = [max(c.prior for _, c in group) for group in groups.values()]
        total = sum(weights)
        node.pieces = tuple((group, weight / total, sum(c.prior for _, c in group))
                            for group, weight in zip(groups.values(), weights))


def piece_value(group):
    """Best explored move for this piece, from the parent's perspective."""
    return max((-c.q for _, c in group if c.n), default=0.)


def update_proof(node):
    """Propagate exact WDL only from directly adjudicated descendants."""
    if not node.children:
        return
    children = [child.proof for child in node.children.values()]
    if -1 in children:
        node.proof = 1
    elif all(result is not None for result in children):
        node.proof = max(-result for result in children)


def proof_policy(root, legal, counts):
    """Prefer proven best moves; do not teach a proven loss if avoidable."""
    if root.proof is not None:
        allowed = np.array([root.children[m].proof == -root.proof for m in legal])
    else:
        allowed = np.array([root.children[m].proof != 1 for m in legal])
    weights = counts * allowed
    if not weights.sum():
        # A tiny budget may prove its only visited action loses. Fall back
        # to legal priors on the remaining moves rather than invent visits.
        weights = np.array([root.children[m].prior for m in legal], np.float32) * allowed
    if not weights.sum():
        weights = allowed.astype(np.float32)
    return weights / weights.sum()


def select_piece_move(node, cpuct, proof_search=False):
    # The group score is updated after each simulation through child statistics.
    def priority(entry):
        group, prior, _ = entry
        visits = sum(c.n for _, c in group)
        return piece_value(group) + cpuct * prior * math.sqrt(node.n + 1) / (1 + visits)
    groups = node.pieces
    if proof_search:
        groups = []
        for group, prior, _ in node.pieces:
            active = [(m, c) for m, c in group if c.proof is None]
            if active:
                groups.append((active, prior, sum(c.prior for _, c in active)))
    group, _, mass = max(groups, key=priority)
    visits = sum(c.n for _, c in group)
    return max(group, key=lambda item:
               -item[1].q + cpuct * item[1].prior / max(mass, 1e-12)
               * math.sqrt(visits + 1) / (1 + item[1].n))


def search(model, game, rng, simulations=24, explore=False, cpuct=1.5,
           *, piece_priority=False, discount=1., proof_search=False, diagnostics=None):
    if simulations < 1:
        raise ValueError("simulations must be positive")
    if not 0 < discount <= 1:
        raise ValueError("discount must be in (0, 1]")
    p = game.position
    legal_moves = model.legal if isinstance(model, CachedNetwork) else Position.legal
    legal = legal_moves(p)
    if game.outcome(legal) is not None:
        raise ValueError("cannot search a finished game")
    root = Node()
    priors, _ = model.predict(p, legal, game.history[p.repetition_key()])
    if explore:
        priors = .75*priors + .25*rng.dirichlet(np.full(len(legal), .3))
    expand(root, legal, priors, piece_priority)
    for _ in range(simulations):
        if proof_search and root.proof is not None:
            break
        pos, history, node = p, game.history.copy(), root
        path = [root]
        while node.children:
            if piece_priority:
                move, node = select_piece_move(node, cpuct, proof_search)
            else:
                candidates = node.children.items()
                if proof_search:
                    candidates = ((m, c) for m, c in candidates if c.proof is None)
                move, node = max(candidates, key=lambda item:
                    -item[1].q + cpuct*item[1].prior*math.sqrt(path[-1].n+1)/(1+item[1].n))
            pos = pos.push(move)
            history[pos.repetition_key()] += 1
            path.append(node)
        moves = legal_moves(pos)
        rep = history[pos.repetition_key()]
        outcome = pos.outcome(moves, rep)
        if outcome is None:
            prior, value = model.predict(pos, moves, rep)
            expand(node, moves, prior, piece_priority)
        else:
            value = terminal_value(outcome, pos.turn)
            if proof_search:
                node.proof = int(value)
                # Only a newly proved child can change its parent. A
                # still-unknown parent cannot change any ancestor's WDL.
                for parent in reversed(path[:-1]):
                    update_proof(parent)
                    if parent.proof is None:
                        break
        for item in reversed(path):
            item.n += 1
            item.total += value
            value = -discount * value
    if diagnostics is not None:
        if proof_search:
            diagnostics["proof"] = root.proof
            diagnostics["simulations_used"] = root.n
            diagnostics["move_proofs"] = {m.uci(): None if c.proof is None else -c.proof
                                          for m, c in root.children.items()}
        groups = {}
        for move, child in root.children.items():
            groups.setdefault(move.src, []).append((move, child))
        diagnostics["pieces"] = [
            {"square": group[0][0].uci()[:2], "piece": p.board[src],
             "visits": sum(c.n for _, c in group), "best_value": piece_value(group),
             "moves": [{"move": m.uci(), "visits": c.n, "value": -c.q if c.n else None}
                       for m,c in group]}
            for src, group in groups.items()]
    counts = np.array([root.children[m].n for m in legal], np.float32)
    return list(legal), proof_policy(root, legal, counts) if proof_search else counts/counts.sum()


def curriculum_position(rng, close=False):
    """Sample legal KQK/KRK, no solver or mate filter; defender favors edges."""
    while True:
        attacker = int(rng.choice([WHITE, BLACK]))
        defender = int(rng.choice([s for s in range(64) if s%8 in (0,7) or s//8 in (0,7)]))
        king, piece = (int(s) for s in rng.choice(64, size=2, replace=False))
        if close and max(abs(defender%8-king%8),abs(defender//8-king//8)) > 3:
            continue
        if defender in (king,piece):
            continue
        board = [0]*64
        board[defender], board[king], board[piece] = -attacker*KING, attacker*KING, attacker*int(rng.choice([QUEEN,ROOK]))
        p = Position(tuple(board), int(rng.choice([WHITE, BLACK])), "")
        if p.in_check(-p.turn) or p.outcome() is not None:
            continue
        return p


def play_game(white, black, position, rng, simulations, limit, training=False,
              *, piece_priority=False, discount=1., proof_search=False):
    game = Game(position)
    samples = []
    for ply in range(limit):
        if game.outcome() is not None:
            break
        p = game.position
        model = white if p.turn == WHITE else black
        moves, pi = search(model, game, rng, simulations, training,
                           piece_priority=piece_priority, discount=discount, proof_search=proof_search)
        if training:
            samples.append((encode(p, game.history[p.repetition_key()]), actions(p,moves), pi, p.turn))
        idx = int(rng.choice(len(moves), p=pi/pi.sum())) if training and ply < 20 else int(np.argmax(pi))
        game.play(moves[idx], checked=False)
    result = game.outcome()
    labeled = [(x,a,pi,None if result is None else
                terminal_value(result,turn)*discount**(len(samples)-i))
               for i,(x,a,pi,turn) in enumerate(samples)]
    return labeled, {"fen": position.fen(), "moves": game.moves, "outcome": result or "cap"}


def position_key(p):
    """Ignore clocks; retain side to move and complete board state."""
    return p.fen().rsplit(" ",2)[0]


def openings(seed, pairs, forbidden):
    rng = np.random.default_rng(seed)
    positions = []
    seen = set(forbidden)
    for kind in ("full", "endgame"):
        for _ in range(pairs):
            while True:
                if kind == "endgame":
                    p = curriculum_position(rng)
                else:
                    p = Position.from_fen()
                    for _ in range(6):
                        legal = p.legal()
                        p = p.push(legal[int(rng.integers(len(legal)))])
                key = position_key(p)
                if key not in seen and p.outcome() is None:
                    seen.add(key)
                    positions.append((kind,p))
                    break
    return positions


def arena(candidate, incumbent, manifest, seed, simulations, full_limit, end_limit,
          *, piece_priority=False, discount=1., proof_search=False):
    rng = np.random.default_rng(seed)
    games = []
    differences = []
    for kind,p in manifest:
        scores = []
        for color in (WHITE, BLACK):
            _, record = play_game(candidate if color == WHITE else incumbent,
                                  incumbent if color == WHITE else candidate, p, rng,
                                  simulations, full_limit if kind == "full" else end_limit,
                                  piece_priority=piece_priority, discount=discount, proof_search=proof_search)
            score = .5 if record["outcome"] in ("draw","cap") else float(
                record["outcome"] == ("white" if color == WHITE else "black"))
            scores.append(score)
            games.append(dict(record, kind=kind, candidate_color=color, score=score))
        differences.append(sum(scores)/2-.5)
    # Exact conservative paired sign test. Caps score neutral, not rule draws.
    positive = sum(d > 0 for d in differences)
    negative = sum(d < 0 for d in differences)
    n = positive + negative
    pvalue = sum(math.comb(n,k) for k in range(positive,n+1))/2**n if n else 1.
    by_kind = {kind: {"score": float(np.mean([g["score"] for g in games if g["kind"]==kind])),
                      "outcomes": dict(Counter(g["outcome"] for g in games if g["kind"]==kind))}
               for kind in ("full","endgame")}
    score = float(np.mean([g["score"] for g in games]))
    # Curriculum strength alone cannot promote a full-chess model.
    promoted = score >= .55 and pvalue < .05 and by_kind["full"]["score"] > .5
    return {"games":games, "score":score, "paired_positive":positive,"paired_negative":negative,
            "paired_sign_p":pvalue, "by_kind":by_kind,"promoted":promoted}


def run(args):
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=False)
    rng = np.random.default_rng(args.seed)
    model = Network.load(args.checkpoint) if args.checkpoint else Network(args.seed, args.width)
    model.save(out/"initial.npz")
    champion = Network.load(args.incumbent) if args.incumbent else Network.load(out/"initial.npz")
    champion_path = "incumbent.npz" if args.incumbent else "initial.npz"
    if args.incumbent:
        champion.save(out/champion_path)
    search_options = dict(piece_priority=getattr(args, "piece_priority", False),
                          discount=getattr(args, "discount", 1.),
                          proof_search=getattr(args, "proof_search", False))
    cache_entries = getattr(args, "cache_entries", 0)
    if cache_entries < 0:
        raise ValueError("cache entries must be nonnegative")
    replay = deque(maxlen=args.replay)
    training_starts = set()
    reserved = set()
    manifests = []
    # Freeze every arena before training, use each exactly once.
    for i in range(args.rounds):
        manifest = openings(args.eval_seed+i,args.pairs,reserved)
        reserved.update(position_key(p) for _,p in manifest)
        manifests.append(manifest)
    manifest_file = out/"manifest.json"
    manifest_file.write_text(json.dumps([[(k,p.fen()) for k,p in m] for m in manifests], indent=2))
    report = {"config": vars(args), "manifest_sha256":hashlib.sha256(manifest_file.read_bytes()).hexdigest(),
              "rounds":[]}
    for i in range(args.rounds):
        records = []
        labels = 0
        actor = CachedNetwork(model, cache_entries) if cache_entries else model
        for j in range(args.games):
            if args.full_only or j % 4 == 0:
                p = Position.from_fen()
                kind = "full"
            else:
                p = curriculum_position(rng, close=args.close_curriculum)
                while position_key(p) in reserved:
                    p = curriculum_position(rng, close=args.close_curriculum)
                kind = "endgame"
            training_starts.add(position_key(p))
            examples, record = play_game(actor,actor,p,rng,args.simulations,
                                         args.full_limit if kind=="full" else args.end_limit,True, **search_options)
            replay.extend(examples)
            labels += sum(e[-1] is not None for e in examples)
            records.append(dict(record, kind=kind))
        losses = []
        for _ in range(args.updates):
            idx = rng.integers(len(replay),size=min(args.batch,len(replay)))
            losses.append(model.train_batch([replay[int(k)] for k in idx]))
        path = f"round-{i+1:03d}.npz"
        model.save(out/path)
        candidate_actor = CachedNetwork(model, cache_entries) if cache_entries else model
        incumbent_actor = CachedNetwork(champion, cache_entries) if cache_entries else champion
        evaluated = arena(candidate_actor,incumbent_actor,manifests[i],args.eval_seed+i,args.eval_simulations,
                          args.full_limit,args.end_limit, **search_options)
        entry = {"candidate":path,"incumbent":champion_path,"training":records,"known_value_labels":labels,
                 "replay_size":len(replay),"losses":losses,"arena":evaluated}
        if cache_entries:
            entry["cache"] = {"training": actor.stats(), "candidate": candidate_actor.stats(),
                              "incumbent": incumbent_actor.stats()}
        if evaluated["promoted"]:
            champion = Network.load(out/path)
            champion_path = path
        report["rounds"].append(entry)
        report["champion"] = champion_path
        report["start_overlap"] = len(training_starts & reserved)
        (out/"report.json").write_text(json.dumps(report,indent=2,allow_nan=False))
        print(f"round {i+1}: {Counter(g['outcome'] for g in records)}; labels={labels}; "
              f"arena score={evaluated['score']:.3f}, paired p={evaluated['paired_sign_p']:.3f}; "
              f"champion={champion_path}",flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output")
    for key,default in (("seed",71),("eval-seed",90123),("rounds",3),("games",24),
                        ("simulations",24),("eval-simulations",24),("full-limit",100),
                        ("end-limit",60),("pairs",6),("width",48),("updates",80),
                        ("replay",12000),("batch",32)):
        p.add_argument("--"+key,type=int,default=default)
    p.add_argument("--checkpoint", help="Warm start model weights and Adam state when available (fresh replay)")
    p.add_argument("--incumbent", help="Separate frozen arena opponent; defaults to initial model")
    p.add_argument("--full-only",action="store_true",help="Train every game from the standard initial chess position")
    p.add_argument("--close-curriculum",action="store_true",help="Sample attacker king within three squares of defender")
    p.add_argument("--piece-priority", action="store_true",
                   help="Use position-dependent piece groups in search")
    p.add_argument("--discount", type=float, default=1.,
                   help="Per-ply outcome discount, e.g. .99 for faster wins")
    p.add_argument("--proof-search", action="store_true",
                   help="Propagate exact terminal WDL proofs and stop solved roots early")
    p.add_argument("--cache-entries", type=int, default=0,
                   help="Exact legal/prediction LRU entries per snapshot (0 disables)")
    args = p.parse_args()
    if args.cache_entries < 0:
        p.error("cache entries must be nonnegative")
    if not 0 < args.discount <= 1:
        p.error("discount must be in (0, 1]")
    if any(v<1 for k,v in vars(args).items() if type(v) is int and k not in ("seed","eval_seed","cache_entries")):
        p.error("budgets must be positive")
    run(args)


if __name__ == "__main__":
    main()
