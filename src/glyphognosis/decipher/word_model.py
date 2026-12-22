"""Reading rare signs with whole words (since 0.15).

The search (``substitution.py``) scores a key with a trigram model of units: a sign is judged by
its two neighbours on each side. That settles frequent signs. A sign seen once or twice is left
with several values that fit its neighbours about equally well, and the highest-scoring key is
then no better than the true one. Three kinds of evidence that the search does not use are added
here, once a key has been found:

1. *Words.* The reference text says which words exist and how frequent they are, not only which
   units follow each other. A word whose other signs are read often leaves one value for the rare
   sign. Words unknown to the reference stay possible, at a rate fitted on the cipher itself.
2. *How signs share values.* A second sign for a unit that a frequent sign already writes should
   appear with a certain share of its tokens, and in most scripts few units have two signs. Both
   are averaged over all rates instead of being fixed, so a script with many interchangeable
   signs shows it, and is not forced into one sign per unit.
3. *All good keys, not one.* Values are drawn from the posterior over keys (Gibbs sampling at
   temperature 1), and each sign gets the value it has most often. The single best key is a poor
   summary when many keys are about equally good.

There is nothing here about any particular script, and nothing to set per script: the rates are
inferred from the cipher and the reference.
"""

from __future__ import annotations

import math
import random
from collections import Counter
from dataclasses import dataclass
from typing import Sequence

import numpy as np
from scipy.special import gammaln

from .lm import NgramLM

NEW_WORD_GRID = (0.003, 0.01, 0.03, 0.1, 0.2, 0.35, 0.5, 0.7, 0.85, 1.0)
START_RATE = 0.1  # rate of new words before it is fitted
RUN_TRIES = 20  # runs of signs redrawn per sweep of the burn-in
RUN_MAX_TEXTS = 12  # runs of signs that stand in more texts are left to the single moves
RUN_OPTIONS = 1000  # the most frequent runs of the reference's words are the options
_HASH = np.uint64(1099511628211)


def _log_beta(a, b):
    return gammaln(a) + gammaln(b) - gammaln(a + b)


class WordModel:
    """Probability of a stretch of sound units as words of the reference.

    A word is one of the reference's (in proportion to its frequency) with probability 1 - r, else
    a new word drawn from the trigram model of single words. With word dividers a stretch is one
    word. Without, it is a sequence of words, summed over every way to cut it.
    """

    def __init__(self, texts: Sequence[Sequence[Sequence[str]]], units: Sequence[str], dividers: bool, order: int = 3):
        words = [tuple(w) for t in texts for w in t if w]
        self.lm = NgramLM(words, order=order, vocab=units)
        self.U, self.B, self.dividers = len(self.lm.units), self.lm.B, dividers
        ix = self.lm.index
        cnt = Counter(tuple(ix[u] for u in w) for w in words if all(u in ix for u in w))
        self.max_len = max((len(w) for w in cnt), default=1)
        total = sum(cnt.values())
        h = {self._hash_word(w): math.log(c / total) for w, c in cnt.items()}
        self.words = {w: math.log(c / total) for w, c in cnt.items()}
        self.keys = np.array(sorted(h), dtype=np.uint64)
        self.logp = np.array([h[k] for k in sorted(h)])
        n_texts = sum(1 for t in texts if any(t))
        self.log_stop = math.log(n_texts / len(words))  # a text ends after a word
        self.log_go = math.log(max(1.0 - n_texts / len(words), 1e-9))
        self.new_rate = START_RATE

    @staticmethod
    def _hash_word(w: Sequence[int]) -> int:
        h = 0
        for x in w:
            h = (h * int(_HASH) + int(x) + 1) & 0xFFFFFFFFFFFFFFFF
        return h

    def _known(self, h: np.ndarray) -> np.ndarray:
        pos = np.minimum(np.searchsorted(self.keys, h), len(self.keys) - 1)
        return np.where(self.keys[pos] == h, self.logp[pos], -np.inf)

    def components(self, X: np.ndarray) -> list[tuple[int, int, np.ndarray, np.ndarray]]:
        """For every span (s, e) that may be a word: its log-probability as a known and as a new word.

        ``X`` holds one stretch per row (unit indices), all of the same length.
        """
        n = X.shape[1]
        three = self.lm.order == 3
        t = self.lm.logp3 if three else self.lm.logp2
        B = self.B
        if three:
            inner = np.zeros((X.shape[0], n + 1))
            if n > 2:
                inner[:, 3:] = np.cumsum(t[X[:, :-2], X[:, 1:-1], X[:, 2:]], axis=1)
        else:
            inner = np.zeros((X.shape[0], n + 1))
            inner[:, 2:] = np.cumsum(t[X[:, :-1], X[:, 1:]], axis=1)
        out = []
        starts = [0] if self.dividers else range(n)
        for s in starts:
            h = np.zeros(X.shape[0], dtype=np.uint64)
            for e in range(s + 1, n + 1):
                h = h * _HASH + X[:, e - 1].astype(np.uint64) + np.uint64(1)
                if self.dividers and e < n:
                    continue
                if not self.dividers and e - s > self.max_len + 2:
                    break
                last = X[:, e - 1]
                if three:
                    new = t[B, B, X[:, s]]
                    if e - s == 1:
                        new = new + t[B, last, B]
                    else:
                        new = new + t[B, X[:, s], X[:, s + 1]] + inner[:, e] - inner[:, s + 2] + t[X[:, e - 2], last, B]
                else:
                    new = t[B, X[:, s]] + inner[:, e] - inner[:, s + 1] + t[last, B]
                known = self._known(h) if e - s <= self.max_len else np.full(X.shape[0], -np.inf)
                out.append((s, e, known, new))
        return out

    def combine(self, comp: list, n: int, rate: float) -> np.ndarray:
        """Log-probability of each row from its span components, given the rate of new words."""
        a = math.log1p(-rate) if rate < 1 else -np.inf
        b = math.log(rate)
        if self.dividers:
            _, _, known, new = comp[0]
            return np.logaddexp(a + known, b + new)
        rows = len(comp[0][2])
        # log-forward over cut points; scaled per unit so that plain probabilities do not underflow
        scale = math.log(self.U + 1)
        F = np.zeros((n + 1, rows))
        F[0] = 1.0
        by_end: dict[int, list] = {}
        for s, e, known, new in comp:
            p = np.exp(a + known + (e - s) * scale) + np.exp(b + new + (e - s) * scale)
            by_end.setdefault(e, []).append((s, p))
        go, stop = math.exp(self.log_go), math.exp(self.log_stop)
        for e in range(1, n + 1):
            for s, p in by_end[e]:
                F[e] += F[s] * p * (go if s else 1.0)
        with np.errstate(divide="ignore"):
            return np.log(F[n]) + math.log(stop) - n * scale

    def logprob_one(self, v: tuple[int, ...]) -> float:
        """``logprob`` of a single stretch, without arrays (much faster for one row)."""
        r, n, B = self.new_rate, len(v), self.B
        t = self.lm.logp3 if self.lm.order == 3 else self.lm.logp2
        path = (B,) * (self.lm.order - 1) + v
        if self.lm.order == 3:
            start1 = [t.item(B, B, x) for x in v]
            start2 = [0.0] + [t.item(B, path[j + 1], path[j + 2]) for j in range(1, n)]
            inner = [0.0, 0.0] + [t.item(v[j - 2], v[j - 1], v[j]) for j in range(2, n)]
            end = lambda s, e: t.item(B if e - s == 1 else v[e - 2], v[e - 1], B)
        else:
            start1 = [t.item(B, x) for x in v]
            start2 = [0.0] + [t.item(v[j - 1], v[j]) for j in range(1, n)]
            inner = start2
            end = lambda s, e: t.item(v[e - 1], B)
        F = [0.0] * (n + 1)  # probability of the first e units, scaled per unit
        F[0] = 1.0
        scale = self.U + 1.0
        go = math.exp(self.log_go)
        for s in ([0] if self.dividers else range(n)):
            if not F[s]:
                continue
            f = F[s] * (go if s else 1.0)
            new, power = start1[s], 1.0
            for e in range(s + 1, n + 1):
                power *= scale
                if e - s == 2:
                    new += start2[e - 1]
                elif e - s > 2:
                    new += inner[e - 1]
                if self.dividers and e < n:
                    continue
                if not self.dividers and e - s > self.max_len + 2:
                    break
                known = self.words.get(v[s:e])
                F[e] += f * power * ((1 - r) * math.exp(known) if known is not None else 0.0)
                F[e] += f * power * r * math.exp(new + end(s, e))
        stop = 0.0 if self.dividers else self.log_stop
        return math.log(F[n]) + stop - n * math.log(scale)

    def logprob(self, X: np.ndarray, rate: float | None = None) -> np.ndarray:
        return self.combine(self.components(X), X.shape[1], self.new_rate if rate is None else rate)


@dataclass
class RareSignResult:
    key: np.ndarray  # most frequent value of each sign over the samples (solver symbol indices)
    probability: np.ndarray  # share of the samples with that value, over *all* chains
    new_word_rate: float
    chain_scores: list[float]


class KeySampler:
    """Gibbs sampling of keys given the cipher, under the word model."""

    def __init__(self, solver, units: Sequence[Sequence[str | None]], model: WordModel):
        self.solver, self.model = solver, model
        self.S, self.W = solver.S, solver.W
        self.U = model.U
        ix = solver.sign_index
        pieces: Counter = Counter()
        self.ends = np.zeros(self.S)
        self.n_events = 0
        for u in units:
            seq = [ix.get(s) if s is not None else None for s in u]
            self.n_events += len(seq) + 1
            if seq and seq[-1] is not None:
                self.ends[seq[-1]] += 1
            piece: list[int] = []
            for x in seq + [None]:  # a gap or an unknown sign ends the piece
                if x is None:
                    if piece:
                        pieces[tuple(piece)] += 1
                    piece = []
                else:
                    piece.append(x)
        self.texts: list[tuple[tuple[int, ...], int]] = sorted(pieces.items())  # distinct texts and counts
        self.count = np.zeros(self.S)
        self.of_sign: list[list[int]] = [[] for _ in range(self.S)]
        for t, (p, c) in enumerate(self.texts):
            for i in set(p):
                self.of_sign[i].append(t)
            for i in p:
                self.count[i] += c
        self._whole: dict[tuple, float] = {}
        self._options: dict[tuple, np.ndarray] = {}

    def forget(self) -> None:
        self._whole.clear()
        self._options.clear()

    # -- text -----------------------------------------------------------
    def _stretch(self, v: tuple[int, ...]) -> float:
        if not v:
            return 0.0
        if v not in self._whole:
            self._whole[v] = self.model.logprob_one(v)
        return self._whole[v]

    def _split(self, v: Sequence[int]) -> list[tuple[int, ...]]:
        out, cur = [], []
        for x in v:
            if x == self.W:
                out.append(tuple(cur))
                cur = []
            else:
                cur.append(x)
        return out + [tuple(cur)]

    def text_ll(self, v: Sequence[int]) -> float:
        return sum(self._stretch(s) for s in self._split(v))

    def option_ll(self, v: tuple[int, ...]) -> np.ndarray:
        """Log-probability of a text for every value of the sign marked -1 (units, then word-sign)."""
        if v not in self._options:
            out = np.zeros(self.U + (self.W is not None))
            for s in self._split(v):
                if -1 not in s:
                    out[: self.U] += self._stretch(s)
                    continue
                X = np.repeat(np.array([s]), self.U, axis=0)
                X[X == -1] = np.repeat(np.arange(self.U), s.count(-1))
                out[: self.U] += self.model.logprob(X)
            if self.W is not None:
                out[self.U] = self.text_ll([self.W if x == -1 else x for x in v])
            self._options[v] = out
        return self._options[v]

    def total_ll(self, key: np.ndarray) -> float:
        return sum(c * self.text_ll([int(key[i]) for i in p]) for p, c in self.texts)

    # -- signs given values ----------------------------------------------
    def _state(self, key: np.ndarray, skip: int | None = None):
        keep = np.arange(self.S) != (-1 if skip is None else skip)
        k = key[: self.S][keep]
        size = np.bincount(k, minlength=self.solver.V).astype(float)
        tokens = np.bincount(k, weights=self.count[keep], minlength=self.solver.V)
        ends = float(self.ends[keep][k == self.W].sum()) if self.W is not None else 0.0
        return size, tokens, ends

    def _value_prior(self, i: int, key: np.ndarray) -> np.ndarray:
        """Change in log P(signs, key) of adding sign i with each value, the other signs given.

        Shares of the signs of one unit: uniform over all shares, integrated out. A sign is an
        extra sign for a unit already written with probability h, a word-sign with probability g;
        h and g are uniform and integrated out.
        """
        size, tokens, ends = self._state(key, i)
        c = self.count[i]
        idx = np.append(np.arange(self.U), self.W) if self.W is not None else np.arange(self.U)
        k, C = size[idx], tokens[idx]
        out = (gammaln(k + 1) - gammaln(C + c + k + 1) + gammaln(c + 1)) - np.where(
            k > 0, gammaln(np.maximum(k, 1)) - gammaln(C + np.maximum(k, 1)), 0.0)
        ku = size[: self.U]
        distinct, sound = float((ku > 0).sum()), float(ku.sum())
        extra = sound - distinct
        add_extra = _log_beta(extra + 2, distinct + 1) - _log_beta(extra + 1, distinct + 1)
        add_new = _log_beta(extra + 1, distinct + 2) - _log_beta(extra + 1, distinct + 1)
        out[: self.U] += np.where(ku > 0, add_extra, add_new) - math.log(self.U)
        if self.W is not None:
            nw, cw, n, e = size[self.W], tokens[self.W], self.n_events, self.ends[i]
            place = lambda w, x: _log_beta(w + 1, n - w + 1) + _log_beta(x + 1, w - x + 1)
            out[self.U] += (_log_beta(nw + 2, sound + 1) + place(cw + c, ends + e))
            out[: self.U] += (_log_beta(nw + 1, sound + 2) + place(cw, ends))
        return out

    def log_prior(self, key: np.ndarray) -> float:
        """log P(signs, key) up to a constant: the terms of ``_value_prior``, for a whole key."""
        size, tokens, ends = self._state(key)
        used = size > 0
        s = float((gammaln(size[used]) - gammaln(tokens[used] + size[used])).sum())
        ku = size[: self.U]
        distinct, sound = float((ku > 0).sum()), float(ku.sum())
        s += _log_beta(sound - distinct + 1, distinct + 1) - sound * math.log(self.U)
        if self.W is not None:
            nw, cw = size[self.W], tokens[self.W]
            s += _log_beta(nw + 1, sound + 1)
            s += _log_beta(cw + 1, self.n_events - cw + 1) + _log_beta(ends + 1, cw - ends + 1)
        return float(s)

    # -- sampling ----------------------------------------------------------
    def fit_new_word_rate(self, key: np.ndarray) -> float:
        best = (-np.inf, self.model.new_rate)
        stretches: Counter = Counter()
        for p, c in self.texts:
            for s in self._split([int(key[i]) for i in p]):
                if s:
                    stretches[s] += c
        comps = [(self.model.components(np.array([s])), len(s), c) for s, c in stretches.items()]
        for r in NEW_WORD_GRID:
            ll = sum(c * float(self.model.combine(comp, n, r)[0]) for comp, n, c in comps)
            best = max(best, (ll, r))
        if best[1] != self.model.new_rate:
            self.model.new_rate = best[1]
            self.forget()
        return best[1]

    def options(self, i: int, key: np.ndarray) -> np.ndarray:
        """Log-probability (up to a constant) of each value of sign i, the other signs given."""
        z = self._value_prior(i, key)
        for t in self.of_sign[i]:
            p, c = self.texts[t]
            z = z + c * self.option_ll(tuple(-1 if x == i else int(key[x]) for x in p))
        return z

    def run(self, init: np.ndarray, rng: random.Random, sweeps: int, burn_in: int,
            t_start: float = 4.0) -> tuple[np.ndarray, float]:
        """Counts of each value of each sign over the sweeps after ``burn_in``, and their mean score.

        During the burn-in the temperature falls from ``t_start`` to 1, and runs of neighbouring
        signs are redrawn together (``_run_move``), so that a chain can leave the key it starts from.
        """
        nrng = np.random.default_rng(rng.randrange(2 ** 32))
        key = init.copy()
        seen = np.zeros((self.S, self.solver.V))
        values = np.append(np.arange(self.U), self.W) if self.W is not None else np.arange(self.U)
        order = [i for i in range(self.S) if self.of_sign[i]]
        total = 0.0
        for sweep in range(sweeps):
            temp = t_start ** max(0.0, 1.0 - sweep / max(1.0, 0.75 * burn_in))
            if sweep < burn_in:
                self._run_moves(key, nrng, temp)
            if sweep <= burn_in and sweep % 10 == 0:
                self.fit_new_word_rate(key)
            rng.shuffle(order)
            for i in order:
                z = self.options(i, key)
                p = np.exp((z - z.max()) / temp)
                if sweep >= burn_in:  # average the conditional, not the draw: less noise
                    seen[i, values] += p / p.sum()
                cdf = p.cumsum()
                key[i] = values[int(cdf.searchsorted(nrng.random() * cdf[-1], side="right"))]
            self._swaps(key, order, nrng, temp)
            if sweep >= burn_in:
                total += self.total_ll(key) + self.log_prior(key)
        self.last_key = key
        return seen, total / max(1, sweeps - burn_in)

    def _run_moves(self, key: np.ndarray, nrng: np.random.Generator, temp: float) -> None:
        """Redraw runs of two to four neighbouring signs, with the runs found in the reference's words as options.

        Two rare signs that stand together support each other's wrong values; no change of one of
        them leaves such a reading. The run is drawn by the probability of the text, then accepted
        by the change in the prior of the key.
        """
        for _ in range(RUN_TRIES):
            p, _ = self.texts[int(nrng.integers(len(self.texts)))]
            n = int(nrng.integers(2, 5))
            if len(p) < n:
                continue
            a = int(nrng.integers(len(p) - n + 1))
            run = p[a:a + n]
            signs = sorted(set(run))
            texts = {t for i in signs for t in self.of_sign[i]}
            if len(texts) > RUN_MAX_TEXTS or (self.W is not None and any(key[i] == self.W for i in signs)):
                continue
            ref = self.model.lm.frequent_runs(n, RUN_OPTIONS)
            if not len(ref):
                continue
            same = np.all([ref[:, q] == ref[:, run.index(i)] for q, i in enumerate(run)], axis=0)
            opts = np.vstack([key[signs][None], ref[same][:, [run.index(i) for i in signs]]])
            z = np.zeros(len(opts))
            col = {i: c for c, i in enumerate(signs)}
            for t in texts:
                q, c = self.texts[t]
                z += c * self._rows_ll(q, key, opts, col)
            pr = np.exp((z - z.max()) / temp).cumsum()
            j = int(pr.searchsorted(nrng.random() * pr[-1], side="right"))
            if j:
                before, old = self.log_prior(key), key[signs].copy()
                key[signs] = opts[j]
                d = (self.log_prior(key) - before) / temp
                if d < 0 and nrng.random() >= math.exp(d):
                    key[signs] = old

    def _rows_ll(self, piece: tuple[int, ...], key: np.ndarray, opts: np.ndarray, col: dict[int, int]) -> np.ndarray:
        """Log-probability of a text for each row of values of the signs in ``col``."""
        out = np.zeros(len(opts))
        cur: list[int] = []
        for i in list(piece) + [None]:
            if i is None or (i not in col and key[i] == self.W):
                if any(x in col for x in cur):
                    out += self.model.logprob(np.stack([opts[:, col[x]] if x in col else np.full(len(opts), key[x])
                                                        for x in cur], axis=1))
                else:
                    out += self._stretch(tuple(int(key[x]) for x in cur))
                cur = []
            else:
                cur.append(i)
        return out

    def _swaps(self, key: np.ndarray, order: list[int], nrng: np.random.Generator, temp: float) -> None:
        """Offer exchanges of two signs' values, which single draws reach only through a shared value."""
        for _ in range(len(order)):
            i, j = (order[int(x)] for x in nrng.integers(0, len(order), 2))
            if i == j or key[i] == key[j]:
                continue
            texts = set(self.of_sign[i]) | set(self.of_sign[j])
            before = self._pair_score(key, texts)
            key[i], key[j] = key[j], key[i]
            d = (self._pair_score(key, texts) - before) / temp
            if d < 0 and nrng.random() >= math.exp(d):
                key[i], key[j] = key[j], key[i]

    def _pair_score(self, key: np.ndarray, texts: set[int]) -> float:
        s = sum(self.texts[t][1] * self.text_ll([int(key[x]) for x in self.texts[t][0]]) for t in texts)
        size, tokens, ends = self._state(key)
        used = size > 0  # an exchange leaves the number of signs per value as it is
        s -= float(gammaln(tokens[used] + size[used]).sum())
        if self.W is not None:
            cw = tokens[self.W]
            s += _log_beta(cw + 1, self.n_events - cw + 1) + _log_beta(ends + 1, cw - ends + 1)
        return s


def read_rare_signs(solver, keys: Sequence[np.ndarray], units: Sequence[Sequence[str | None]], model: WordModel,
                    seed: int = 0, chains: int = 6, sweeps: int = 100, burn_in: int = 40,
                    within_nats: float = 10.0) -> RareSignResult:
    """Values of every sign from samples of keys.

    ``chains`` chains start from ``keys`` in turn, each with a hot burn-in. Chains whose mean score
    is more than ``within_nats`` below the best one are stuck in a worse region and are left out.
    The bound is loose on purpose: a region with a slightly lower mean score but more keys in it is
    as likely as the best one.

    The probability of a value, on which claims rest, is taken over all chains, those left out
    included. A chain can settle on a wrong word whose signs stand nowhere else and be sure of
    every one of them; that chains started elsewhere do not agree is the only sign of it.
    """
    sampler = KeySampler(solver, units, model)
    runs = []
    for c in range(chains):
        model.new_rate = START_RATE
        sampler.forget()
        seen, score = sampler.run(keys[c % len(keys)], random.Random(f"{seed}-rare-{c}"), sweeps, burn_in)
        runs.append((score, model.new_rate, seen))
    best = max(r[0] for r in runs)
    seen = sum(r[2] for r in runs if best - r[0] <= within_nats)
    every = sum(r[2] for r in runs)
    key = keys[0].copy()
    prob = np.zeros(solver.S)
    for i in range(solver.S):
        if seen[i].sum():
            key[i] = int(seen[i].argmax())
            prob[i] = every[i, key[i]] / every[i].sum()
    return RareSignResult(key=key, probability=prob, new_word_rate=max(runs, key=lambda r: r[0])[1],
                          chain_scores=[r[0] for r in runs])
