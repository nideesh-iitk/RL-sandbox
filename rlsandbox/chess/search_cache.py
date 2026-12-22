"""Bounded exact inference reuse for a frozen chess network.

No outcomes, backed-up values, visits or search targets are cached: those
depend on game history, search settings and exploration. No vector similarity
is involved. A new snapshot must be made after every training update.
"""
from collections import OrderedDict
from copy import deepcopy


class _LRU:
    def __init__(self, capacity):
        self.capacity = capacity
        self.data = OrderedDict()
        self.hits = self.misses = self.evictions = 0

    def get(self, key, compute):
        if key in self.data:
            self.hits += 1
            self.data.move_to_end(key)
            return self.data[key]
        self.misses += 1
        value = compute()
        self.data[key] = value
        if len(self.data) > self.capacity:
            self.data.popitem(last=False)
            self.evictions += 1
        return value

    def stats(self):
        return dict(hits=self.hits, misses=self.misses, evictions=self.evictions,
                    entries=len(self.data), capacity=self.capacity)


class CachedNetwork:
    """Immutable inference snapshot with independent LRU caches.

    The capacity is an entry count per cache, not a byte limit. The caller's
    model is never mutated and changes to it cannot stale this snapshot.
    """
    def __init__(self, model, capacity):
        if type(capacity) is not int or capacity < 1:
            raise ValueError("cache capacity must be a positive integer")
        self._model = deepcopy(model)
        self._legal = _LRU(capacity)
        self._predictions = _LRU(capacity)

    @staticmethod
    def _board_key(position):
        # RAW en passant is intentional: both the legal generator and encoder
        # use it. Fullmove number affects neither.
        return position.board, position.turn, position.castle, position.ep

    def legal(self, position):
        return self._legal.get(self._board_key(position),
                               lambda: tuple(position.legal()))

    def predict(self, position, legal, repetitions):
        # Halfmove and repetitions are network features. Ordered actions are
        # part of the key so a caller cannot receive misaligned probabilities.
        key = (self._board_key(position), position.halfmove, repetitions, tuple(legal))
        prior, value = self._predictions.get(
            key, lambda: self._model.predict(position, legal, repetitions))
        return prior.copy(), value

    def stats(self):
        return {"legal": self._legal.stats(), "prediction": self._predictions.stats()}
