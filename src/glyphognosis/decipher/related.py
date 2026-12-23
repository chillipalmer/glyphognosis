"""Reading through a related language (since 0.16).

``word_model.py`` reads a cipher with the words of the reference as if both were the same
language. When the reference is only a relative, that goes wrong in ways of its own:

* **Replaced words.** The relative has other words for some things. If such a word is frequent
  in the cipher, every one of its occurrences counted as separate evidence that its signs must
  spell something the reference knows, and they were forced onto wrong values with great
  confidence. Here a word of the cipher is *coined once*: the cipher's own lexicon is drawn from
  the reference's words and from new words, and a word seen forty times is evidence for its
  reading once, plus the evidence of its frequency (``LexiconSampler``).
* **Replaced endings.** If the relative has another ending, the sign of the old ending is read
  as the new one in every word it closes. A value that rests only on the words in which the sign
  stands at one edge is therefore not supported (``support``).
* **Merged sounds.** Where the reference has merged two sounds, a syllabary has two whole rows
  (or columns) of signs with the same reading. Rows and columns can have a multiplicity, so such
  doubles are expected together instead of one by one (``_draw_grid``).
* **Changed sounds.** Where the cipher's language merged, lost or changed sounds, everywhere or
  in some surroundings, the reference's words must be changed likewise before they match.
  ``find_sound_change`` looks for the one regular change that explains the cipher's words best.

Nothing here is set per script or per language. Without word dividers the division into words is
sampled along with the key.
"""

from __future__ import annotations

import math
import random
from collections import Counter
from dataclasses import dataclass, field
from typing import Callable, Collection, Sequence

import numpy as np
from scipy.special import gammaln

from .lm import NgramLM
from .substitution import CipherText, SubstitutionSolver
from .word_model import (NEW_WORD_GRID, RUN_MAX_TEXTS, RUN_OPTIONS, RUN_TRIES, START_RATE, KeySampler, WordModel,
                         _log_beta)

LEXICON_GRID = (10, 30, 100, 300, 1000, 3000, 10000, 1e6)  # weight of the reference's word frequencies
START_LEXICON = 1000.0
DOUBLE_ROW = 0.15  # prior odds of each further copy of a row or column of syllables
MAX_COPIES = 3
NAMING_COST = 10.0  # nats by which a sound change must raise the probability of the cipher as a whole
EDGE_WORDS = 4  # from this many words with a sign at the same edge, the edge counts as productive
SMALL = 1e-7  # below this, Gamma(b + n) / Gamma(b) is b Gamma(n)
PLACES = ("everywhere", "first", "last", "between vowels", "before a consonant")

Word = tuple[str, ...]


def _coin(log_b: np.ndarray, n: int) -> np.ndarray:
    """log Gamma(b + n) / Gamma(b): the weight of a word seen n times whose prior weight is b."""
    if n == 1:
        return log_b
    b = np.exp(np.minimum(log_b, 600))
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(b < SMALL, log_b + math.lgamma(n), gammaln(b + n) - gammaln(b))


def _coin_one(log_b: float, n: int) -> float:
    b = math.exp(min(log_b, 600))
    return log_b + math.lgamma(n) if b < SMALL else math.lgamma(b + n) - math.lgamma(b)


class LexiconSampler(KeySampler):
    """Gibbs sampling of keys when every word of the cipher is coined once and then reused.

    The words (as sequences of signs) are draws from an urn: a word drawn before is drawn again in
    proportion to its count, a new entry in proportion to ``size``. A new entry is a word of the
    reference, in proportion to its frequency there, or with probability ``rate`` a new word from
    the trigram model. ``size`` says how far word frequencies in the cipher follow the reference's
    (very large: exactly). Both are fitted on the cipher. How signs share a unit is likewise
    counted once per word, since a word keeps its spelling.
    """

    def __init__(self, solver, units: Sequence[Sequence[str | None]], model: WordModel, dividers: bool,
                 word_signs: np.ndarray | None = None, vowels: Collection[str] = ()):
        super().__init__(solver, units, model)
        self.dividers = dividers
        self.word = WordModel.__new__(WordModel)  # the same words and trigrams, scored one word at a time
        self.word.__dict__.update(model.__dict__)
        self.word.dividers = True
        self.tokens = [p for p, c in self.texts for _ in range(c)]
        self.order = sorted({i for p in self.tokens for i in p})
        self.cuts: list[list[int] | None] = [None] * len(self.tokens)
        # A word-sign says nothing about sounds, so a sign of a replaced word would always be one more.
        # Only signs that the search already read as word-signs may be word-signs here.
        self.may_be_word_sign = np.ones(self.S, bool) if word_signs is None else word_signs
        self._parts: dict[tuple, tuple[float, float]] = {}
        self._part_options: dict[tuple, tuple[np.ndarray, np.ndarray]] = {}
        self._coins: dict[tuple, float] = {}
        self._set_grid(vowels)
        self.reset()

    def reset(self) -> None:
        self.size, self.rate = START_LEXICON, START_RATE
        self.rows[:], self.columns[:], self.slots[:] = 1, 1, 1
        self.cuts = [None] * len(self.tokens)
        self.forget()

    def forget(self) -> None:
        super().forget()
        self._coins = {}

    def set_reference(self, words: dict[tuple[int, ...], float]) -> None:
        """Replace the reference's words (unit indices -> probability); the trigram model stays."""
        self.word.words = {w: math.log(p) for w, p in words.items()}
        h = {self.word._hash_word(w): lp for w, lp in self.word.words.items()}
        self.word.keys = np.array(sorted(h), dtype=np.uint64)
        self.word.logp = np.array([h[k] for k in sorted(h)])
        self.word.max_len = max(len(w) for w in words)
        self._parts.clear()
        self._part_options.clear()
        self.forget()

    # -- the lexicon ---------------------------------------------------------
    def _part(self, v: tuple[int, ...]) -> tuple[float, float]:
        """Log-probability of a stretch of units as a word of the reference, and as a new word."""
        if v not in self._parts:
            _, _, known, new = self.word.components(np.array([v]))[0]
            self._parts[v] = (float(known[0]), float(new[0]))
        return self._parts[v]

    def _mix(self, known, new):
        a = math.log1p(-self.rate) if self.rate < 1 else -np.inf
        return np.logaddexp(a + known, math.log(self.rate) + new)

    def _mix_one(self, v: tuple[int, ...]) -> float:
        known, new = self._part(v)
        p = self.rate * math.exp(new) + ((1 - self.rate) * math.exp(known) if known > -1e300 else 0.0)
        return math.log(p) if p > 0 else -700.0

    def log_weight(self, v: tuple[int, ...]) -> float:
        """Prior weight of a decoded word. A word written partly with word-signs is one new word:
        its stretches of sounds are paid for together, once."""
        out = math.log(self.size)
        if self.W is not None and self.W in v:
            out += math.log(self.rate)
        return out + sum(self._mix_one(s) for s in self._split(v) if s)

    def word_ll(self, v: tuple[int, ...], n: int) -> float:
        if (v, n) not in self._coins:
            self._coins[v, n] = _coin_one(self.log_weight(v), n)
        return self._coins[v, n]

    def word_options(self, v: tuple[int, ...], n: int) -> np.ndarray:
        """``word_ll`` for every value of the sign marked -1 (units, then word-sign)."""
        if (v, n) not in self._options:
            out = np.zeros(self.U + (self.W is not None))
            lb = np.full(self.U, math.log(self.size))
            if self.W is not None and self.W in v:
                lb += math.log(self.rate)
            for s in self._split(v):
                if -1 not in s:
                    lb += self._mix_one(s) if s else 0.0
                    continue
                if s not in self._part_options:
                    X = np.repeat(np.array([s]), self.U, axis=0)
                    X[X == -1] = np.repeat(np.arange(self.U), s.count(-1))
                    self._part_options[s] = self.word.components(X)[0][2:]
                lb += self._mix(*self._part_options[s])
            out[: self.U] = _coin(lb, n)
            if self.W is not None:
                out[self.U] = self.word_ll(tuple(self.W if x == -1 else x for x in v), n)
            self._options[v, n] = out
        return self._options[v, n]

    def total_ll(self, key: np.ndarray) -> float:
        n = sum(c for _, c in self.texts)
        s = sum(self.word_ll(tuple(int(key[i]) for i in p), c) for p, c in self.texts)
        s += math.lgamma(self.size) - math.lgamma(self.size + n)
        return s if self.dividers else s + (n - len(self.tokens)) * self.model.log_go

    def evidence(self, key: np.ndarray) -> float:
        """log P(cipher, key, division into words), comparable between spellings of the reference.

        ``total_ll + log_prior`` charges for the choice of signs once per word, since a word keeps
        its spelling. That is right within one spelling, but not between them: with a large ``size``
        every occurrence is a new entry, and a reading that explains nothing (every sign its own
        word-sign) would get its repeated words for free. Here a new entry pays for its signs each
        time it is drawn, with each sign's share of its value estimated from the words. What the
        shares cost to estimate is the difference between the two forms of the same terms.
        """
        size, tokens, _ = self._state(key)
        value = key[: self.S]
        share = np.log(self.count + 1) - np.log(np.maximum(tokens[value] + size[value], 1.0))  # 1: a sign in no word
        in_words = -float(share @ self.count)
        cost = 0.0
        if self.W is not None:
            g = (tokens[self.W] + 1) / (self.n_events + 2)
            as_word_sign, as_sound = math.log(g), math.log1p(-g)
        for p, c in self.texts:
            v = tuple(int(key[i]) for i in p)
            signs = float(sum(share[i] for i in p))
            if self.W is not None:
                k = v.count(self.W)
                place = k * as_word_sign + (len(v) + 1 - k) * as_sound
                in_words -= place
                signs += place
            cost += _coin_one(self.log_weight(v) + signs, c)
        n = sum(c for _, c in self.texts)
        cost += math.lgamma(self.size) - math.lgamma(self.size + n)
        if not self.dividers:
            cost += (n - len(self.tokens)) * self.model.log_go
        return cost + in_words + self.log_prior(key)

    def set_words(self, words: Counter) -> None:
        """The words of the cipher (sign sequences) and their counts."""
        self.texts = sorted(words.items())
        self.of_sign = [[] for _ in range(self.S)]
        self.count, self.ends, self.n_events = np.zeros(self.S), np.zeros(self.S), 0
        for t, (p, _) in enumerate(self.texts):
            self.n_events += len(p) + 1
            self.ends[p[-1]] += 1
            for i in p:
                self.count[i] += 1
            for i in set(p):
                self.of_sign[i].append(t)

    def divide(self, key: np.ndarray, rng: random.Random) -> None:
        """Draw the division of every text into words, given the key and the other texts' words."""
        if self.dividers:
            self.set_words(Counter(self.tokens))
            return
        words: Counter = Counter()
        for p, cuts in zip(self.tokens, self.cuts):
            for a, e in zip([0] + (cuts or []), cuts or []):
                words[p[a:e]] += 1
        n = sum(words.values())
        go, longest, scale = math.exp(self.model.log_go), self.word.max_len + 2, float(self.U)
        weights: dict[tuple[int, ...], float] = {}
        for t, p in enumerate(self.tokens):
            for a, e in zip([0] + (self.cuts[t] or []), self.cuts[t] or []):
                words[p[a:e]] -= 1
                n -= 1
                if not words[p[a:e]]:
                    del words[p[a:e]]
            v = tuple(int(key[i]) for i in p)
            F, back = [1.0] + [0.0] * len(p), [None] * (len(p) + 1)
            for e in range(1, len(p) + 1):
                starts, probs, power = [], [], 1.0 / (n + self.size)
                for s in range(e - 1, max(-1, e - longest - 1), -1):
                    if v[s] == self.W:  # a word-sign is a word of its own
                        if s < e - 1:
                            break
                        starts, probs = [s], [F[s] * scale * power * (go if s else 1.0)]
                        break
                    power *= scale  # keeps long texts from underflowing
                    if F[s]:
                        d = v[s:e]
                        if d not in weights:
                            weights[d] = self.size * math.exp(self._mix_one(d))
                        starts.append(s)
                        probs.append(F[s] * power * (words.get(p[s:e], 0) + weights[d]) * (go if s else 1.0))
                back[e], F[e] = (starts, probs), sum(probs)
            cuts, e = [], len(p)
            while e:
                cuts.append(e)
                starts, probs = back[e]
                e = starts[0] if len(starts) == 1 else rng.choices(starts, probs)[0]
            self.cuts[t] = cuts[::-1]
            for a, e in zip([0] + self.cuts[t], self.cuts[t]):
                words[p[a:e]] += 1
                n += 1
        self.set_words(words)

    def fit_lexicon(self, key: np.ndarray) -> None:
        """The most likely ``size`` and ``rate`` for the present reading."""
        cnt = Counter((tuple(int(key[i]) for i in p), c) for p, c in self.texts)
        rows = list(cnt)
        n, m = np.array([c for _, c in rows], float), np.array([cnt[r] for r in rows], float)
        parts = [(j, s) for j, (v, _) in enumerate(rows) for s in self._split(v) if s]
        if not parts:
            return
        own, scores = np.array([j for j, _ in parts]), np.array([self._part(s) for _, s in parts])
        partly = np.array([self.W is not None and self.W in v for v, _ in rows])
        tokens, best = float((n * m).sum()), None
        for rate in NEW_WORD_GRID:
            a = math.log1p(-rate) if rate < 1 else -np.inf
            lp = np.bincount(own, weights=np.logaddexp(a + scores[:, 0], math.log(rate) + scores[:, 1]),
                             minlength=len(rows)) + partly * math.log(rate)
            for size in LEXICON_GRID:
                lb = lp + math.log(size)
                b = np.exp(lb)
                ll = np.where(b < SMALL, lb + gammaln(n), gammaln(b + n) - gammaln(np.maximum(b, 1e-300)))
                total = float((ll * m).sum()) + math.lgamma(size) - math.lgamma(size + tokens)
                if best is None or total > best[0]:
                    best = (total, size, rate)
        if best[1:] != (self.size, self.rate):
            self.size, self.rate = best[1:]
            self.forget()

    # -- signs given values ----------------------------------------------------
    def _set_grid(self, vowels: Collection[str]) -> None:
        """Rows (consonants) and columns (vowels) of the units, if they are syllables."""
        by_len = sorted(vowels, key=len, reverse=True)
        cells = []
        for u in self.model.lm.units:
            v = next((x for x in by_len if u.endswith(x)), None)
            cells.append(None if v is None else (u[: len(u) - len(v)], v))
        self.has_grid = bool(cells) and None not in cells and any(c for c, _ in cells)
        rows = sorted({c[0] for c in cells}) if self.has_grid else [None]
        cols = sorted({c[1] for c in cells}) if self.has_grid else [None]
        self.row_of = np.array([rows.index(c[0]) for c in cells]) if self.has_grid else np.zeros(self.U, int)
        self.column_of = np.array([cols.index(c[1]) for c in cells]) if self.has_grid else np.zeros(self.U, int)
        self.rows, self.columns, self.slots = np.ones(len(rows)), np.ones(len(cols)), np.ones(self.U)

    def _grid_ll(self, signs: np.ndarray, slots: np.ndarray) -> float:
        """Signs per unit, given places for them: a sign fills a free place, or it is an extra sign."""
        filled = np.minimum(signs, slots)
        extra, inside = float((signs - filled).sum()), float(filled.sum())
        return float((gammaln(slots + 1) - gammaln(slots - filled + 1)).sum() - inside * math.log(slots.sum())
                     - extra * math.log(self.U) + _log_beta(extra + 1, inside + 1))

    def _draw_grid(self, key: np.ndarray, nrng: np.random.Generator) -> None:
        """Draw how many copies each row and column of syllables has: 1, or more where the
        reference has merged sounds that the script still keeps apart."""
        if not self.has_grid:
            return
        signs = np.bincount(key[: self.S][self.count > 0], minlength=self.solver.V)[: self.U].astype(float)
        for copies in (self.rows, self.columns):
            for j in nrng.permutation(len(copies)):
                z = np.zeros(MAX_COPIES)
                for x in range(MAX_COPIES):
                    copies[j] = x + 1
                    z[x] = x * math.log(DOUBLE_ROW) + self._grid_ll(
                        signs, self.rows[self.row_of] * self.columns[self.column_of])
                cdf = np.exp(z - z.max()).cumsum()
                copies[j] = 1 + int(cdf.searchsorted(nrng.random() * cdf[-1], side="right"))
        self.slots = self.rows[self.row_of] * self.columns[self.column_of]

    def _state(self, key: np.ndarray, skip: int | None = None):
        keep = self.count > 0  # signs that stand in some word
        if skip is not None:
            keep[skip] = False
        k = key[: self.S][keep]
        size = np.bincount(k, minlength=self.solver.V).astype(float)
        tokens = np.bincount(k, weights=self.count[keep], minlength=self.solver.V)
        return size, tokens, float(self.ends[keep][k == self.W].sum()) if self.W is not None else 0.0

    def _value_prior(self, i: int, key: np.ndarray) -> np.ndarray:
        """As in ``KeySampler``, with places for the signs of doubled rows and columns."""
        out = super()._value_prior(i, key)
        signs = self._state(key, i)[0][: self.U]
        # replace the parent's term for "a unit already written" by places in the grid
        distinct, sound = float((signs > 0).sum()), float(signs.sum())
        old = _log_beta(sound - distinct + 1, distinct + 1)
        out[: self.U] -= np.where(signs > 0, _log_beta(sound - distinct + 2, distinct + 1),
                                  _log_beta(sound - distinct + 1, distinct + 2)) - old - math.log(self.U)
        free = self.slots - signs
        extra = float(np.maximum(-free, 0).sum())
        inside = sound - extra
        out[: self.U] += np.where(free > 0, _log_beta(extra + 1, inside + 2)
                                  + np.log(np.maximum(free, SMALL) / self.slots.sum()),
                                  _log_beta(extra + 2, inside + 1) - math.log(self.U))
        out[: self.U] -= _log_beta(extra + 1, inside + 1)
        return out

    def log_prior(self, key: np.ndarray) -> float:
        """log P(spelling of the words, key), comparable between divisions into words."""
        size, tokens, ends = self._state(key)
        used = size > 0
        s = float((gammaln(size[used]) - gammaln(tokens[used] + size[used])).sum() + gammaln(self.count + 1).sum())
        s += self._grid_ll(size[: self.U], self.slots)
        s += float((self.rows - 1).sum() + (self.columns - 1).sum()) * math.log(DOUBLE_ROW)
        if self.W is not None:
            cw = tokens[self.W]
            s += _log_beta(size[self.W] + 1, size[: self.U].sum() + 1)
            s += _log_beta(cw + 1, self.n_events - cw + 1) + _log_beta(ends + 1, cw - ends + 1)
        return s

    # -- sampling --------------------------------------------------------------
    def options(self, i: int, key: np.ndarray) -> np.ndarray:
        z = self._value_prior(i, key)
        for t in self.of_sign[i]:
            p, c = self.texts[t]
            z = z + self.word_options(tuple(-1 if x == i else int(key[x]) for x in p), c)
        if self.W is not None and not self.may_be_word_sign[i]:
            z[self.U] = -np.inf
        return z

    def support(self, i: int, key: np.ndarray, z: np.ndarray) -> np.ndarray:
        """Probability of each value of sign i without the words in which it stands at a productive edge.

        An ending that the relative has replaced makes one sign look like another in every word it
        closes. The other places of the sign are the test. Beginnings are treated like endings.
        """
        words = [(t, self.texts[t][0]) for t in self.of_sign[i] if len(self.texts[t][0]) > 1]
        out = np.ones(len(z))
        for edge in (0, -1):
            at_edge = [t for t, p in words if p[edge] == i]
            y = z
            if len(at_edge) >= EDGE_WORDS and 2 * len(at_edge) >= len(self.of_sign[i]):
                for t in at_edge:
                    p, c = self.texts[t]
                    y = y - self.word_options(tuple(-1 if x == i else int(key[x]) for x in p), c)
            q = np.exp(y - y.max())
            out = np.minimum(out, q / q.sum())
        return out

    def _rows_ll(self, piece, key, opts, col, n: int = 1) -> np.ndarray:
        lb = np.full(len(opts), math.log(self.size))
        if any(i not in col and key[i] == self.W for i in piece):
            lb += math.log(self.rate)
        cur: list[int] = []
        for i in list(piece) + [None]:
            if i is None or (i not in col and key[i] == self.W):
                if any(x in col for x in cur):
                    X = np.stack([opts[:, col[x]] if x in col else np.full(len(opts), key[x]) for x in cur], axis=1)
                    lb += self._mix(*self.word.components(X)[0][2:])
                elif cur:
                    lb += self._mix_one(tuple(int(key[x]) for x in cur))
                cur = []
            else:
                cur.append(i)
        return _coin(lb, n)

    def _run_moves(self, key: np.ndarray, nrng: np.random.Generator, temp: float) -> None:
        for _ in range(RUN_TRIES):
            p, _ = self.texts[int(nrng.integers(len(self.texts)))]
            n = int(nrng.integers(2, 5))
            if len(p) < n:
                continue
            a = int(nrng.integers(len(p) - n + 1))
            run = p[a:a + n]
            signs = sorted(set(run))
            words = {t for i in signs for t in self.of_sign[i]}
            if len(words) > RUN_MAX_TEXTS or (self.W is not None and any(key[i] == self.W for i in signs)):
                continue
            ref = self.model.lm.frequent_runs(n, RUN_OPTIONS)
            if not len(ref):
                continue
            same = np.all([ref[:, q] == ref[:, run.index(i)] for q, i in enumerate(run)], axis=0)
            opts = np.vstack([key[signs][None], ref[same][:, [run.index(i) for i in signs]]])
            col = {i: c for c, i in enumerate(signs)}
            z = sum(self._rows_ll(self.texts[t][0], key, opts, col, self.texts[t][1]) for t in words)
            cdf = np.exp((z - z.max()) / temp).cumsum()
            j = int(cdf.searchsorted(nrng.random() * cdf[-1], side="right"))
            if j:
                before, old = self.log_prior(key), key[signs].copy()
                key[signs] = opts[j]
                d = (self.log_prior(key) - before) / temp
                if d < 0 and nrng.random() >= math.exp(d):
                    key[signs] = old

    def _swaps(self, key, order, nrng, temp) -> None:
        order = [i for i in order if key[i] != self.W]
        if len(order) > 1:
            super()._swaps(key, order, nrng, temp)

    def _pair_score(self, key: np.ndarray, texts: set[int]) -> float:
        s = sum(self.word_ll(tuple(int(key[x]) for x in self.texts[t][0]), self.texts[t][1]) for t in texts)
        size, tokens, _ = self._state(key)
        used = size > 0  # an exchange leaves the number of signs per value as it is
        return s - float(gammaln(tokens[used] + size[used]).sum())

    def sample(self, init: np.ndarray, rng: random.Random, sweeps: int, burn_in: int, t_start: float) -> "Chain":
        """One chain from ``init``. The temperature falls from ``t_start`` to 1 during the burn-in."""
        nrng = np.random.default_rng(rng.randrange(2 ** 32))
        key, order = init.copy(), self.order[:]
        values = np.append(np.arange(self.U), self.W) if self.W is not None else np.arange(self.U)
        seen, support = np.zeros((self.S, self.solver.V)), np.zeros((self.S, self.solver.V))
        total, evidence = 0.0, []
        self.reset()
        for sweep in range(sweeps):
            temp = t_start ** max(0.0, 1.0 - sweep / max(1.0, 0.75 * burn_in))
            if sweep == 0 or not self.dividers:
                self.divide(key, rng)
            if sweep < burn_in:
                self._run_moves(key, nrng, temp)
            if sweep <= burn_in and sweep % 5 == 0:
                self.fit_lexicon(key)
            self._draw_grid(key, nrng)
            rng.shuffle(order)
            for i in order:
                z = self.options(i, key)
                if sweep >= burn_in and (sweep - burn_in) % 4 == 0:
                    support[i, values] += self.support(i, key, z)
                p = np.exp((z - z.max()) / temp)
                if sweep >= burn_in:
                    seen[i, values] += p / p.sum()
                cdf = p.cumsum()
                key[i] = values[int(cdf.searchsorted(nrng.random() * cdf[-1], side="right"))]
            self._swaps(key, order, nrng, temp)
            if len(self._options) > 200000:
                self.forget()
            if sweep >= burn_in:
                total += self.total_ll(key) + self.log_prior(key)
                if (sweep - burn_in) % 4 == 0:
                    evidence.append(self.evidence(key))
        q = seen / np.maximum(seen.sum(axis=1, keepdims=True), 1e-300)
        spread = -float((q * np.log(np.maximum(q, 1e-300))).sum())  # many keys that read alike count together
        return Chain(total / max(1, sweeps - burn_in), key, seen, support, self.texts, self.size, self.rate,
                     float(np.mean(evidence)) + spread if evidence else -math.inf)


@dataclass
class Chain:
    score: float
    key: np.ndarray  # the last key
    seen: np.ndarray  # summed probabilities of each value of each sign
    support: np.ndarray  # the same without productive edges
    words: list[tuple[tuple[int, ...], int]]
    size: float
    rate: float
    evidence: float = -math.inf  # see LexiconSampler.evidence


# ---------------------------------------------------------------------------
# regular sound changes between the reference and the cipher's language
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class SoundChange:
    """In the cipher's language, ``source`` of the reference has become ``target`` ("" = lost) in ``place``."""

    source: str
    target: str
    place: str = "everywhere"  # one of PLACES, or "before X" for a vowel X

    def apply(self, w: Word, vowels: Collection[str]) -> Word:
        out = []
        for i, p in enumerate(w):
            before, after = w[i - 1] if i else None, w[i + 1] if i + 1 < len(w) else None
            here = p == self.source and (
                self.place == "everywhere" or (self.place == "first" and before is None)
                or (self.place == "last" and after is None)
                or (self.place == "between vowels" and before in vowels and after in vowels)
                or (self.place == "before a consonant" and after is not None and after not in vowels)
                or self.place == f"before {after}")
            if not here:
                out.append(p)
            elif self.target:
                out.append(self.target)
        return tuple(out) or w

    def to_dict(self) -> dict[str, str]:
        return {"reference": self.source, "cipher": self.target, "place": self.place}


def possible_changes(words: Collection[Word], vowels: Collection[str]) -> list[SoundChange]:
    sounds = sorted({p for w in words for p in w})
    cons, vows = [p for p in sounds if p not in vowels], [p for p in sounds if p in vowels]
    out = [SoundChange(a, b, place) for a in cons for place in (*PLACES, *(f"before {v}" for v in vows))
           for b in ["", *cons] if a != b]
    return out + [SoundChange(a, b, place) for a in vows for place in ("everywhere", "last", "before a consonant")
                  for b in vows if a != b]


@dataclass
class ReferenceWords:
    """The reference's words as sounds, with their weights, and how the script writes them."""

    words: dict[Word, float]
    spell: Callable[[Sequence[str]], list[str]]
    vowels: frozenset[str]
    changes: list[tuple[SoundChange, float]] = field(default_factory=list)  # found so far, with their gain in nats

    def units(self, index: dict[str, int], w: Word) -> tuple[int, ...] | None:
        u = self.spell(w)
        return tuple(index[x] for x in u) if u and all(x in index for x in u) else None

    def with_change(self, c: SoundChange, gain: float) -> "ReferenceWords":
        """Every word that ``c`` changes is kept in both forms: changes have exceptions, and the
        search may have the surroundings wrong."""
        out: dict[Word, float] = {}
        for w, p in self.words.items():
            r = c.apply(w, self.vowels)
            for x in (w, r):
                out[x] = out.get(x, 0.0) + p / 2
        return ReferenceWords(out, self.spell, self.vowels, [*self.changes, (c, gain)])

    def by_units(self, index: dict[str, int]) -> dict[tuple[int, ...], float]:
        total, out = sum(self.words.values()), {}
        for w, p in self.words.items():
            u = self.units(index, w)
            if u:
                out[u] = out.get(u, 0.0) + p / total
        return out


def find_sound_change(sampler: LexiconSampler, chain: Chain, ref: ReferenceWords,
                      min_gain: float = 10.0, once: bool = True) -> tuple[SoundChange, float] | None:
    """The regular change of the reference's words that raises the probability of the cipher's words most.

    The key and the words of ``chain`` are held fixed. A change must gain ``min_gain`` nats more than
    the cost of naming it, log(number of changes possible).
    """
    index = sampler.model.lm.index
    read = Counter((tuple(int(chain.key[i]) for i in p), c) for p, c in chain.words)
    counts: dict[tuple[int, ...], list[tuple[int, int]]] = {}
    for (v, c), m in read.items():
        if sampler.W is None or sampler.W not in v:
            counts.setdefault(v, []).append((c, m))
    new = {v: chain.rate * math.exp(sampler._part(v)[1]) for v in counts}
    known = ref.by_units(index)

    def score(v: tuple[int, ...], p: float) -> float:
        lb = math.log(max(chain.size * ((1 - chain.rate) * p + new[v]), 1e-300))
        return sum(m * _coin_one(lb, c) for c, m in counts[v])

    now = {v: score(v, known.get(v, 0.0)) for v in counts}
    units = {w: ref.units(index, w) for w in ref.words}
    containing: dict[str, list[Word]] = {}
    for w in ref.words:
        for p in set(w):
            containing.setdefault(p, []).append(w)
    total, best = sum(ref.words.values()), (0.0, None)
    done = {c for c, _ in ref.changes}
    # A sound that has changed everywhere is gone and cannot change again (since 0.17). Without this
    # rule one sound became several others in turn, which makes unlike words alike.
    gone = {c.source for c in done if c.place == "everywhere"} if once else set()
    options = [c for c in possible_changes(ref.words, ref.vowels) if c not in done and c.source not in gone]
    for change in options:
        moved: dict[tuple[int, ...], float] = {}
        for w in containing[change.source]:
            r = change.apply(w, ref.vowels)
            if r == w:
                continue
            if r not in units:
                units[r] = ref.units(index, r)
            if units[r] != units[w]:
                for u, sign in ((units[r], 0.5), (units[w], -0.5)):
                    if u in counts:
                        moved[u] = moved.get(u, 0.0) + sign * ref.words[w] / total
        gain = sum(score(v, max(0.0, known.get(v, 0.0) + d)) - now[v] for v, d in moved.items())
        if gain > best[0]:
            best = (gain, change)
    return (best[1], best[0]) if best[1] is not None and best[0] > math.log(len(options)) + min_gain else None


# ---------------------------------------------------------------------------

@dataclass
class RelatedResult:
    key: np.ndarray  # most frequent value of each sign (solver symbol indices)
    probability: np.ndarray  # its share over all chains; 0 where the value has no support of its own
    new_word_rate: float
    chain_scores: list[float]
    sound_changes: list[tuple[SoundChange, float]]


def _start_keys(solver: SubstitutionSolver, words: Collection[tuple[str | None, ...]], lm: NgramLM,
                unit_freq: dict[str, int], params: dict, seed: int, n: int) -> list[np.ndarray]:
    """Keys from the usual search, on a text in which every word (or text) stands only once."""
    s = SubstitutionSolver(lm, solver.signs, seed=seed, word_signs=solver.word_signs, moves=solver.moves,
                           run_moves=solver.run_moves)
    cipher = CipherText(units=[list(w) for w in sorted(words, key=lambda w: [x or "" for x in w])])
    return [k for k, _ in s.solve(cipher, restarts=n, iters=params["iters"], t_start=params["t_start"],
                                  t_end=params["t_end"], unit_freq=unit_freq)]


def _checked_changes(sampler: LexiconSampler, best: Chain, reference: ReferenceWords,
                     chain: Callable[[np.ndarray, int, int, float], Chain], max_changes: int) -> tuple[Chain, ReferenceWords]:
    """Sound changes, one at a time, as long as each makes the cipher as a whole more probable.

    ``find_sound_change`` reckons the gain of a change with the key held fixed, a key that may have
    been bent to fit. Here the cipher is then read afresh with the change, and the change stays only
    if the evidence rises by ``NAMING_COST``. Leaves the sampler with the words so changed.
    """
    index = sampler.model.lm.index
    while len(reference.changes) < max_changes:
        hit = find_sound_change(sampler, best, reference)
        if hit is None:
            break
        trial = reference.with_change(*hit)
        sampler.set_reference(trial.by_units(index))
        after = chain(best.key, 30, 15, 1.5)
        if after.evidence - best.evidence < NAMING_COST:
            sampler.set_reference(reference.by_units(index))
            break
        reference, best = trial, after
    return best, reference


class SpellingTrial:
    """How probable the cipher is if the script writes the reference's language, or a relative, in one way.

    The evidence is that of the best chain, less ``NAMING_COST`` for every sound change that it needs.
    ``search_more`` runs further chains from fresh searches, for spellings that come out close.
    """

    def __init__(self, solver: SubstitutionSolver, keys: Sequence[np.ndarray], units: Sequence[Sequence[str | None]],
                 texts: Sequence[Sequence[Sequence[str]]], params: dict, reference: ReferenceWords, seed: int = 0):
        self.solver, self.units, self.texts, self.params = solver, units, texts, params
        self.reference, self.seed, self.n_chain = reference, seed, 0
        self.model = WordModel(texts, solver.lm.units, params["use_dividers"], order=params["lm_order"])
        self.sampler = LexiconSampler(solver, units, self.model, params["use_dividers"],
                                      keys[0][: solver.S] == solver.W, reference.vowels)
        self.best = max((self._chain(k, 30, 15, 2.0) for k in keys), key=lambda c: c.evidence)
        self._look_for_changes()

    def _chain(self, key: np.ndarray, sweeps: int, burn_in: int, t_start: float) -> Chain:
        self.n_chain += 1
        return self.sampler.sample(key, random.Random(f"{self.seed}-spelling-{self.n_chain}"), sweeps, burn_in, t_start)

    def _look_for_changes(self) -> None:
        end, changed = _checked_changes(self.sampler, self.best, self.reference, self._chain, 5)
        self.changes = changed.changes
        self.evidence = end.evidence - NAMING_COST * len(self.changes)
        self.sampler.set_reference({w: math.exp(lp) for w, lp in self.model.words.items()})

    def search_more(self, starts: int = 4) -> None:
        distinct = {tuple(u) for u in self.units if any(x is not None for x in u)}
        unit_freq, word_lm = _words_once(self.texts, self.solver.lm.units, self.params)
        lm = word_lm if self.params["use_dividers"] else self.solver.lm
        fresh = _start_keys(self.solver, distinct, lm, unit_freq, self.params, self.seed, starts)
        best = max((self._chain(k, 50, 35, 4.0) for k in fresh), key=lambda c: c.evidence)
        if best.evidence > self.best.evidence:
            before, changes, self.best = self.evidence, self.changes, best
            self._look_for_changes()
            if self.evidence < before:
                self.evidence, self.changes = before, changes


def _words_once(texts: Sequence[Sequence[Sequence[str]]], units: Sequence[str], params: dict) -> tuple[Counter, NgramLM]:
    """Unit frequencies of the reference, and a model of its words weighted by the logarithm of their
    frequency: a middle way between words and tokens."""
    word_count = Counter(tuple(w) for t in texts for w in t if w)
    unit_freq = Counter(u for w, c in word_count.items() for u in w for _ in range(c))
    return unit_freq, NgramLM([w for w, c in sorted(word_count.items()) for _ in range(1 + int(math.log2(c)))],
                              order=params["lm_order"], vocab=units)


def read_through_relative(solver: SubstitutionSolver, search_key: np.ndarray, units: Sequence[Sequence[str | None]],
                          texts: Sequence[Sequence[Sequence[str]]], params: dict, seed: int = 0,
                          reference: ReferenceWords | None = None, vowels: Collection[str] = (),
                          rounds: int = 2, starts: int = 4, keep: int = 4, max_changes: int = 6) -> RelatedResult:
    """Values of every sign when the reference looks like a relative of the cipher's language.

    ``rounds`` times, short chains start from the search's key and from fresh searches in which
    each word counts once (from the second round on, the words found by the best chain). Sound
    changes are then looked for with the best chain, one at a time. The best ``keep`` keys start
    longer chains, half of them with the reference's words changed accordingly, half without; a
    value is as probable as all of them together find it. ``reference`` (words as sounds) is
    needed for sound changes only.
    """
    dividers = params["use_dividers"]
    model = WordModel(texts, solver.lm.units, dividers, order=params["lm_order"])
    sampler = LexiconSampler(solver, units, model, dividers, search_key[: solver.S] == solver.W, vowels)
    unit_freq, word_lm = _words_once(texts, solver.lm.units, params)
    n_chain, chains = 0, []

    def chain(key: np.ndarray, sweeps: int, burn_in: int, t_start: float) -> Chain:
        nonlocal n_chain
        n_chain += 1
        return sampler.sample(key, random.Random(f"{seed}-relative-{n_chain}"), sweeps, burn_in, t_start)

    distinct = {tuple(u) for u in units if any(x is not None for x in u)}
    pool = [search_key, search_key] + _start_keys(solver, distinct, word_lm if dividers else solver.lm, unit_freq,
                                                 params, seed, starts)
    for r in range(rounds):
        chains += [chain(k, 50, 35, 4.0) for k in pool]
        chains.sort(key=lambda c: -c.score)
        if r < rounds - 1:
            words = {tuple(solver.signs[i] for i in p) for p, _ in chains[0].words}
            pool = _start_keys(solver, words, word_lm, unit_freq, params, seed + r + 1, starts)
    best = chains[0]
    plain, changed = [c.key for c in chains[:keep]], reference
    check = params.get("check_sound_changes", False)
    if check and changed is not None:
        best = chain(best.key, 30, 15, 1.5)
        best, changed = _checked_changes(sampler, best, changed, chain, max_changes)
    while not check and changed is not None and len(changed.changes) < max_changes:  # as in 0.16
        hit = find_sound_change(sampler, best, changed, once=False)
        if hit is None:
            break
        changed = changed.with_change(*hit)
        sampler.set_reference(changed.by_units(model.lm.index))
        best = chain(best.key, 25, 15, 1.5)
    changes = changed.changes if changed is not None else []
    final = []
    if changes:
        sampler.set_reference(changed.by_units(model.lm.index))
        final = [chain(k, 60, 20, 2.0) for k in [best.key, *plain][: keep // 2]]
    sampler.set_reference({w: math.exp(lp) for w, lp in model.words.items()})
    unchanged = [chain(k, 60, 20, 2.0) for k in plain[: keep - len(final)]]
    # chains stuck in a worse region do not decide the reading, but they count in its probability
    group = final or unchanged
    if check and final and max(c.evidence for c in final) - max(c.evidence for c in unchanged) < NAMING_COST:
        group, changes = unchanged, []
    top = max(c.score for c in group)
    seen = sum(c.seen for c in group if top - c.score <= 10.0)
    final += unchanged
    every, support = sum(c.seen for c in final), sum(c.support for c in final)
    rate = float(np.median([c.rate for c in unchanged]))
    key, prob = search_key.copy(), np.zeros(solver.S)
    for i in range(solver.S):
        if not seen[i].sum():
            continue
        key[i] = int(seen[i].argmax())
        supported = 2 * support[i, key[i]] >= support[i].sum() and not (key[i] == solver.W and rate > 0.5)
        prob[i] = every[i, key[i]] / every[i].sum() if supported else 0.0
    return RelatedResult(key, prob, rate, [c.score for c in final], changes)
