"""Character/unit n-gram language model with interpolated absolute discounting.

Small, dependency-free and inspectable. Produces a dense log-probability table
for orders 2 and 3 so that solvers can score a candidate key with one
vectorised lookup.
"""

from __future__ import annotations

from collections import Counter
from typing import Sequence

import numpy as np

BOUNDARY = "#"


class NgramLM:
    def __init__(self, texts: Sequence[Sequence[str]], order: int = 3, discount: float = 0.75,
                 vocab: Sequence[str] | None = None):
        if order not in (2, 3):
            raise ValueError("order must be 2 or 3")
        self.order = order
        self.d = discount
        units = sorted(set(vocab) if vocab is not None else {u for t in texts for u in t} - {BOUNDARY})
        self.units = units
        self.symbols = units + [BOUNDARY]
        self.index = {s: i for i, s in enumerate(self.symbols)}
        self.V = len(self.symbols)
        self.B = self.index[BOUNDARY]
        V = self.V
        self._texts = texts
        self._runs: dict[tuple[int, int], np.ndarray] = {}
        c1 = np.zeros(V)
        c2 = np.zeros((V, V))
        c3 = np.zeros((V, V, V)) if order == 3 else None
        for t in texts:
            ids = [self.B] * (order - 1) + [self.index[u] for u in t if u in self.index] + [self.B]
            for i, x in enumerate(ids):
                if i >= order - 1:
                    c1[x] += 1
                if i >= 1:
                    c2[ids[i - 1], x] += 1
                if order == 3 and i >= 2:
                    c3[ids[i - 2], ids[i - 1], x] += 1
        p1 = (c1 + 0.5) / (c1.sum() + 0.5 * V)  # add-half unigram floor: unseen units keep mass
        self.logp1 = np.log(p1)
        p2 = self._interp(c2, p1[None, :])
        self.logp2 = np.log(p2)
        if order == 3:
            # row r = a*V + b of the flattened history uses lower-order P(.|b), b = r % V
            p3 = self._interp(c3.reshape(V * V, V), p2[np.tile(np.arange(V), V)])
            self.logp3 = np.log(p3.reshape(V, V, V))
        self.train_tokens = int(c1.sum())

    def frequent_runs(self, length: int, top: int) -> np.ndarray:
        """The ``top`` most frequent runs of ``length`` units in the training texts, one per row
        (symbol indices, most frequent first). Runs with a unit outside the vocabulary are left out.
        """
        if (length, top) not in self._runs:
            cnt: Counter = Counter()
            for t in self._texts:
                ids = [self.index.get(u) for u in t]
                cnt.update(tuple(ids[i:i + length]) for i in range(len(ids) - length + 1))
            ranked = sorted((r for r in cnt if None not in r), key=lambda r: (-cnt[r], r))[:top]
            self._runs[length, top] = np.array(ranked, dtype=np.int64).reshape(-1, length)
        return self._runs[length, top]

    def _interp(self, counts: np.ndarray, lower: np.ndarray) -> np.ndarray:
        """P(x|h) = max(c(h,x)-d,0)/c(h) + d*N1+(h)/c(h) * P_lower(x); unseen h -> P_lower."""
        tot = counts.sum(axis=-1, keepdims=True)
        n1 = (counts > 0).sum(axis=-1, keepdims=True)
        lower = np.broadcast_to(lower, counts.shape)
        with np.errstate(invalid="ignore", divide="ignore"):
            p = np.where(tot > 0, (np.maximum(counts - self.d, 0) + self.d * n1 * lower) / tot, lower)
        return p

    def score_units(self, texts: Sequence[Sequence[str]]) -> tuple[float, int]:
        """Total natural-log likelihood and number of predicted events."""
        ll = 0.0
        n = 0
        for t in texts:
            ids = [self.B] * (self.order - 1) + [self.index[u] for u in t] + [self.B]
            for i in range(self.order - 1, len(ids)):
                if self.order == 3:
                    ll += self.logp3[ids[i - 2], ids[i - 1], ids[i]]
                else:
                    ll += self.logp2[ids[i - 1], ids[i]]
                n += 1
        return ll, n
