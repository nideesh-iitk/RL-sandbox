"""Checkpoint-scoped position embeddings and exact cosine retrieval.

Experimental diagnostic memory; never supplies policy targets or arena priors.
"""
import hashlib
import sqlite3
import numpy as np
from .selfplay import encode

def encoder_id(model):
    h = hashlib.sha256(b"chess-encode-v1")
    for key in ("w", "b"):
        a = np.ascontiguousarray(model.params[key], dtype="<f4")
        h.update(str(a.shape).encode())
        h.update(a.tobytes())
    return h.hexdigest()

class PositionMemory:
    def __init__(self, path, model):
        self.model = model
        self.identity = encoder_id(model)
        self.db = sqlite3.connect(path)
        self.db.execute("""CREATE TABLE IF NOT EXISTS position_vectors (
            encoder TEXT NOT NULL, position TEXT NOT NULL, repetitions INTEGER NOT NULL,
            vector BLOB NOT NULL, PRIMARY KEY (encoder, position, repetitions))""")
        self.db.commit()

    def close(self):
        self.db.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def embedding(self, position, repetitions):
        if encoder_id(self.model) != self.identity:
            raise ValueError("Encoder changed; open a new memory namespace")
        if repetitions < 1:
            raise ValueError("repetitions must be positive")
        p = self.model.params
        v = np.tanh(encode(position, repetitions) @ p["w"] + p["b"])
        norm = np.linalg.norm(v)
        return np.asarray(v / norm if norm else v, dtype="<f4")

    def add(self, position, repetitions=1):
        v = self.embedding(position, repetitions)
        self.db.execute("INSERT OR REPLACE INTO position_vectors VALUES (?, ?, ?, ?)",
                        (self.identity, position.fen(), repetitions, v.tobytes()))
        self.db.commit()

    def nearest(self, position, repetitions=1, k=5, exclude_self=True):
        if k < 1:
            raise ValueError("k must be positive")
        v = self.embedding(position, repetitions)
        rows = self.db.execute(
            "SELECT position, repetitions, vector FROM position_vectors WHERE encoder=?",
            (self.identity,))
        import heapq
        def candidates():
            for fen, rep, blob in rows:
                if exclude_self and fen == position.fen() and rep == repetitions:
                    continue
                other = np.frombuffer(blob, dtype="<f4")
                yield (float(np.clip(v @ other, -1, 1)), fen, rep)
        return [{"similarity": score, "fen": fen, "repetitions": rep}
                for score, fen, rep in heapq.nlargest(k, candidates())]
