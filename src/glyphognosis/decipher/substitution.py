"""Substitution decipherment (one sign -> one unit; many signs may share a unit).

Handles alphabetic, abjad and CV-syllabic scripts given a hypothesised spelling
convention and a reference language model. Homophony is native (many-to-one
keys). Polyvalence, logograms and determinatives are *not* modelled here: such
signs are forced onto a single unit and will show up as low-stability or
contradictory assignments. That limitation is reported, not hidden.

Search: simulated annealing with multiple restarts. The scored quantity is the
total natural-log likelihood of the decoded n-grams under the reference LM.
"""

from __future__ import annotations

import math
import random
from collections import Counter
from dataclasses import dataclass
from typing import Sequence

import numpy as np

from ..hypotheses.model import Evidence, Hypothesis
from .lm import NgramLM

Seq = Sequence[str | None]


def _xlogx(x: float) -> float:
    return x * math.log(x) if x > 0 else 0.0


def _xlogx_v(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=float)
    out = np.zeros_like(x)
    nz = x > 0
    out[nz] = x[nz] * np.log(x[nz])
    return out


@dataclass
class CipherText:
    """Cipher sign sequences split at true boundaries (inscription edges, attested dividers)."""

    units: list[list[str | None]]

    @classmethod
    def from_corpus(cls, corpus, use_dividers: bool = True) -> "CipherText":
        out: list[list[str | None]] = []
        for ins in corpus.inscriptions:
            out.extend(ins.words() if use_dividers else [ins.sequence()])
        return cls(units=out)

    def signs(self) -> list[str]:
        return sorted({s for u in self.units for s in u if s is not None})


class NgramTable:
    """Distinct cipher n-grams (boundary-padded, never spanning a gap) and counts."""

    def __init__(self, cipher: CipherText, sign_index: dict[str, int], boundary: int, order: int):
        cnt: Counter = Counter()
        for u in cipher.units:
            ids: list[int | None] = [boundary] * (order - 1) + [sign_index.get(s) if s is not None else None
                                                                for s in u] + [boundary]
            for i in range(order - 1, len(ids)):
                g = tuple(ids[i - order + 1:i + 1])
                if None not in g:
                    cnt[g] += 1
        grams = sorted(cnt)
        self.grams = np.array(grams, dtype=np.int64).reshape(-1, order)
        self.counts = np.array([cnt[g] for g in grams], dtype=float)
        self.events = float(self.counts.sum())
        sc = Counter(sign_index[x] for u in cipher.units for x in u if x is not None and x in sign_index)
        self.sign_counts = np.array([sc.get(i, 0) for i in range(boundary)], dtype=float)
        # how often each sign is the last of its unit (followed by a boundary)
        ec = Counter(sign_index[u[-1]] for u in cipher.units if u and u[-1] is not None and u[-1] in sign_index)
        self.end_counts = np.array([ec.get(i, 0) for i in range(boundary)], dtype=float)
        self._sequences = [[sign_index.get(s) if s is not None else None for s in u] for u in cipher.units]
        n_signs = boundary + 1
        self.by_sign: list[np.ndarray] = [np.nonzero((self.grams == s).any(axis=1))[0] for s in range(n_signs)]

    def recurring_runs(self, lengths: Sequence[int]) -> list[tuple[tuple[int, ...], int]]:
        """Runs of signs of the given lengths found at least twice, with their counts (no gaps inside)."""
        cnt: Counter = Counter()
        for ids in self._sequences:
            for n in lengths:
                cnt.update(tuple(ids[i:i + n]) for i in range(len(ids) - n + 1))
        return sorted((r, c) for r, c in cnt.items() if c > 1 and None not in r)


WORD_SIGN = "<word-sign>"


def word_sign_table(lm: NgramLM, edges: NgramLM | None = None) -> np.ndarray:
    """The language model's log-probability table with one extra value, a word-sign.

    A sign with this value writes a word (or part of one) as a whole, with no sound
    value. Nothing is assumed about which words are written so. In the decoded text:

    * a word-sign ends the stretch of sound units before it, which pays the language
      model's probability of a boundary there (so a word-sign inside a stretch of
      sounds is not free);
    * after a word-sign, the word (or text) either ends or a new stretch of sound
      units starts, scored as from a boundary. Which of the two happens is charged
      by ``SubstitutionSolver.word_sign_ll``, not here, so the table entries for
      both are 0 and the first unit of the new stretch pays its language-model cost;
    * the word-sign token itself costs nothing here: its probability (share of events
      written with word-signs, and which word-sign) is charged by ``word_sign_ll`` and
      the channel term.

    ``edges``: when the cipher has no word dividers, ``lm`` models whole texts, and its
    boundary is the edge of a text. A word-sign stands for a word, so the stretch
    before it ends at a word end and the one after it starts at a word start: those
    edges are scored with ``edges``, a model of single words of the same reference
    over the same units (with dividers, ``lm`` itself).

    Index layout: the language model's symbols (units, then the boundary), then the
    word-sign at index ``lm.V``.
    """
    V, B = lm.V, lm.B
    W = V
    e = edges if edges is not None else lm
    if e.order != lm.order or e.symbols != lm.symbols:
        raise ValueError("edges model must have the same order and symbols as the language model")
    if lm.order == 2:
        t = np.zeros((V + 1, V + 1))
        t[:V, :V] = lm.logp2
        t[:V, W] = e.logp2[:, B]  # a word-sign closes the stretch of sound units before it
        t[B, W] = 0.0  # nothing to close
        t[W, :V] = e.logp2[B, :]  # after it, a new stretch starts afresh ...
        t[W, B] = 0.0  # ... or the word ends (both charged in word_sign_ll)
        t[W, W] = 0.0
        return t
    t = np.zeros((V + 1, V + 1, V + 1))
    t[:V, :V, :V] = lm.logp3
    # c = W: close the stretch ending in b (nothing to close if b is a boundary or a word-sign)
    t[:V, :V, W] = e.logp3[:, :, B]
    t[W, :V, W] = e.logp3[B, :, B]
    t[:, B, W] = 0.0
    t[:, W, W] = 0.0
    # b = W: the word ends, or the next unit starts a new stretch
    t[:, W, :V] = e.logp3[B, B, :][None, :]
    t[:, W, B] = 0.0
    # a = W, b a unit: history reaches back only to the word-sign (a word start); the
    # end of the whole text right after it is scored by lm
    t[W, :V, :V] = e.logp3[B, :, :]
    t[W, :V, B] = lm.logp3[B, :, B]
    return t


class SubstitutionSolver:
    def __init__(self, lm: NgramLM, sign_inventory: Sequence[str], seed: int = 0, channel: bool = True,
                 word_signs: bool = False, moves: str = "proposals", heat_bath_share: float = 1 / 6,
                 run_moves: bool = False):
        self.lm = lm
        # channel=True scores log P(cipher) = log P(plain) + log P(signs | units), where
        # P(sign | unit) is the share of the unit's tokens written with that sign. Without
        # the channel term, many-to-one keys can collapse every sign onto a few units whose
        # strings the language model finds highly predictable ("bububu..."), which can score
        # better than the true key.
        self.channel = channel
        self.fit_counts: np.ndarray | None = None
        self.fit_events: float | None = None
        self.fit_end_counts: np.ndarray | None = None
        self.signs = list(sign_inventory)
        self.sign_index = {s: i for i, s in enumerate(self.signs)}
        self.S = len(self.signs)  # boundary pseudo-sign index
        self.seed = seed
        self.order = lm.order
        if word_signs and not channel:
            raise ValueError("word_signs needs the channel term")
        # Since 0.11 a sign may also be given the value "word-sign" (no sound value); see
        # word_sign_table. Without it, a word-sign can only be forced onto a sound.
        self.word_signs = word_signs
        self.tiered = word_signs  # frequent-signs-first search (0.12); see sign_tiers
        # Search moves (0.13): "proposals" proposes one random value (or a swap) per step
        # and accepts or rejects it; "heat_bath" gives one sign per step a value drawn from
        # all its values at once, in proportion to exp(score change / temperature). A step
        # of the second kind costs about as much as six of the first, so it gets
        # heat_bath_share of the steps. See anneal_heat_bath.
        if moves not in ("proposals", "heat_bath"):
            raise ValueError(f"unknown moves {moves!r}")
        if moves == "heat_bath" and not channel:
            raise ValueError("heat_bath moves need the channel term")
        self.moves = moves
        self.heat_bath_share = heat_bath_share
        # Run moves (0.14): some heat-bath steps give a recurring run of signs the values of one
        # of the reference's frequent runs of units, all at once. See RunMoves.
        if run_moves and moves != "heat_bath":
            raise ValueError("run_moves need heat_bath moves")
        self.run_moves = run_moves
        self.units = list(lm.units) + ([WORD_SIGN] if word_signs else [])
        self.symbols = list(lm.symbols) + ([WORD_SIGN] if word_signs else [])
        self.index = {u: i for i, u in enumerate(self.symbols)}
        self.V = len(self.symbols)
        self.B = lm.B
        self.W = self.index.get(WORD_SIGN)
        if word_signs:
            self.table = word_sign_table(lm, getattr(lm, "word_lm", None))
        else:
            self.table = lm.logp3 if lm.order == 3 else lm.logp2

    # ------------------------------------------------------------------
    def _lp(self, key: np.ndarray, grams: np.ndarray) -> np.ndarray:
        mapped = key[grams]
        if self.order == 3:
            return self.table[mapped[:, 0], mapped[:, 1], mapped[:, 2]]
        return self.table[mapped[:, 0], mapped[:, 1]]

    def channel_ll(self, key: np.ndarray, nt: NgramTable, fit_counts: np.ndarray | None = None,
                   smoothing: float = 0.5) -> float:
        """Sum over cipher tokens of log P(sign | unit assigned by key).

        With ``fit_counts`` None the probabilities are estimated on ``nt`` itself
        (maximum likelihood, used during fitting). Otherwise they come from
        ``fit_counts`` with additive smoothing, for held-out scoring.
        """
        if not self.channel:
            return 0.0
        c_eval = nt.sign_counts
        k = key[: self.S]
        if fit_counts is None:
            tot = np.bincount(k, weights=c_eval, minlength=self.V)
            nz = c_eval > 0
            return float((c_eval[nz] * np.log(c_eval[nz])).sum() - (tot[tot > 0] * np.log(tot[tot > 0])).sum())
        n_u = np.bincount(k, minlength=self.V)
        tot = np.bincount(k, weights=fit_counts, minlength=self.V)
        p = (fit_counts + smoothing) / (tot[k] + smoothing * n_u[k])
        return float((c_eval * np.log(p)).sum())

    def word_sign_ll(self, key: np.ndarray, nt: NgramTable, fit_counts: np.ndarray | None = None) -> float:
        """Log-probability of where word-signs stand, summed over the cipher.

        Two parts, both zero for a key without word-signs during fitting (such keys
        score as before 0.11):

        * each event (sign token or boundary) is a word-sign with probability pi, else
          a sound unit or boundary that the language model predicts;
        * after a word-sign, the word ends with probability q, else it goes on.

        With ``fit_counts`` None, pi and q are maximum-likelihood estimates on ``nt``
        itself; otherwise they come from the fitting data (add-half smoothing), for
        held-out scoring. Fitting q, rather than fixing it, keeps the model honest both
        ways: a boundary after a word-sign is never free (reading every sign as a
        word-sign must still predict where words end, so it cannot fit scrambled text as
        well as real text), and a script whose word-signs stand alone pays little for it.
        """
        if not self.word_signs:
            return 0.0
        c, e = nt.sign_counts, nt.end_counts
        is_w = key[: self.S] == self.W
        n, cw, ew = float(nt.events), float(c[is_w].sum()), float(e[is_w].sum())
        if fit_counts is None:
            return (_xlogx(cw) + _xlogx(n - cw) - _xlogx(n)
                    + _xlogx(ew) + _xlogx(cw - ew) - _xlogx(cw))
        nf = float(self.fit_events if self.fit_events is not None else fit_counts.sum())
        fw = float(fit_counts[is_w].sum())
        fe = float(self.fit_end_counts[is_w].sum()) if self.fit_end_counts is not None else fw / 2
        pi = (fw + 0.5) / (nf + 1.0)
        q = (fe + 0.5) / (fw + 1.0)
        return cw * math.log(pi) + (n - cw) * math.log1p(-pi) + ew * math.log(q) + (cw - ew) * math.log1p(-q)

    def score(self, key: np.ndarray, nt: NgramTable, held_out: bool = False) -> float:
        lm_part = float((nt.counts * self._lp(key, nt.grams)).sum()) if len(nt.counts) else 0.0
        fit = self.fit_counts if held_out else None
        if held_out and fit is None:
            raise ValueError("held-out scoring needs fit_counts; call solve() or set fit_counts first")
        return lm_part + self.channel_ll(key, nt, fit) + self.word_sign_ll(key, nt, fit)

    def key_array(self, mapping: dict[str, str]) -> np.ndarray:
        k = np.full(self.S + 1, self.B, dtype=np.int64)
        for s, u in mapping.items():
            if s in self.sign_index:
                k[self.sign_index[s]] = self.index[u]
        return k

    def key_dict(self, key: np.ndarray) -> dict[str, str]:
        return {s: self.symbols[key[i]] for i, s in enumerate(self.signs)}

    def table_for(self, cipher: CipherText) -> NgramTable:
        return NgramTable(cipher, self.sign_index, self.S, self.order)

    # ------------------------------------------------------------------
    def frequency_key(self, cipher: CipherText, unit_freq: dict[str, int]) -> np.ndarray:
        """Baseline: match the sign frequency ranking to the unit frequency ranking."""
        sf = Counter(s for u in cipher.units for s in u if s is not None)
        signs_ranked = sorted(self.signs, key=lambda s: (-sf.get(s, 0), s))
        units_ranked = sorted(self.units, key=lambda u: (-unit_freq.get(u, 0), u))
        key = np.full(self.S + 1, self.B, dtype=np.int64)
        for r, s in enumerate(signs_ranked):
            key[self.sign_index[s]] = self.index[units_ranked[min(r, len(units_ranked) - 1)]]
        return key

    def random_key(self, rng: random.Random) -> np.ndarray:
        key = np.full(self.S + 1, self.B, dtype=np.int64)
        for i in range(self.S):
            key[i] = self.index[rng.choice(self.units)]
        return key

    def anneal(self, nt: NgramTable, init: np.ndarray, rng: random.Random, iters: int,
               t_start: float, t_end: float, locked: set[int] | None = None) -> tuple[np.ndarray, float]:
        key = init.copy()
        free = [i for i in range(self.S) if not locked or i not in locked]
        if not free:
            return key, self.score(key, nt)
        U = [self.index[u] for u in self.units]
        cur = self.score(key, nt)
        # Incremental channel term: it depends on unit totals C_u only, via -C_u log C_u.
        cnt = nt.sign_counts
        tot = np.bincount(key[: self.S], weights=cnt, minlength=self.V) if self.channel else None
        xlogx = lambda x: x * math.log(x) if x > 0 else 0.0

        n_ev = float(nt.events)
        W = self.W
        ends = nt.end_counts
        e_w = [float(ends[key[: self.S] == W].sum())] if W is not None else [0.0]

        def ws_ll(cw: float, ew: float) -> float:  # see word_sign_ll
            return xlogx(n_ev - cw) + xlogx(ew) + xlogx(cw - ew)  # up to a constant

        def ch_delta(changes: dict[int, float], end_change: float = 0.0) -> float:
            if not self.channel:
                return 0.0
            d = -sum(xlogx(tot[u] + du) - xlogx(tot[u]) for u, du in changes.items())
            if W is not None and W in changes:
                d += ws_ll(tot[W] + changes[W], e_w[0] + end_change) - ws_ll(tot[W], e_w[0])
            return d
        best, best_key = cur, key.copy()
        for it in range(iters):
            t = t_start * (t_end / t_start) ** (it / max(1, iters - 1))
            if rng.random() < 0.5 or len(free) < 2:
                i = rng.choice(free)
                old = key[i]
                new = rng.choice(U)
                if new == old:
                    continue
                idx = nt.by_sign[i]
                before = float((nt.counts[idx] * self._lp(key, nt.grams[idx])).sum())
                key[i] = new
                after = float((nt.counts[idx] * self._lp(key, nt.grams[idx])).sum())
                chg = {int(old): -cnt[i], int(new): cnt[i]}
                de = float(ends[i]) * (int(new == W) - int(old == W)) if W is not None else 0.0
                delta = after - before + ch_delta(chg, de)
                if delta >= 0 or rng.random() < math.exp(delta / t):
                    cur += delta
                    e_w[0] += de
                    if self.channel:
                        tot[old] -= cnt[i]
                        tot[new] += cnt[i]
                else:
                    key[i] = old
            else:
                i, j = rng.sample(free, 2)
                if key[i] == key[j]:
                    continue
                idx = np.union1d(nt.by_sign[i], nt.by_sign[j])
                a, b = int(key[i]), int(key[j])
                before = float((nt.counts[idx] * self._lp(key, nt.grams[idx])).sum())
                key[i], key[j] = key[j], key[i]
                after = float((nt.counts[idx] * self._lp(key, nt.grams[idx])).sum())
                d_ab = cnt[j] - cnt[i]
                # sign j takes a's value, sign i takes b's value
                de = float((ends[j] - ends[i]) * int(a == W) + (ends[i] - ends[j]) * int(b == W)) if W is not None else 0.0
                delta = after - before + ch_delta({a: d_ab, b: -d_ab}, de)
                if delta >= 0 or rng.random() < math.exp(delta / t):
                    cur += delta
                    e_w[0] += de
                    if self.channel:
                        tot[a] += d_ab
                        tot[b] -= d_ab
                else:
                    key[i], key[j] = key[j], key[i]
            if cur > best:
                best, best_key = cur, key.copy()
        return best_key, self.score(best_key, nt)

    def _conditional_offsets(self, nt: NgramTable, U: np.ndarray):
        """Lookup of the flat language-model table for "sign i takes each value of U".

        For a sign i with n-grams G, the table index of every (value, n-gram) pair is a part
        that depends on the value only (``value_offsets``) plus a part that depends on the other
        signs' current values only (``key[G] * stride``, summed over positions). The first part
        never changes, so it is computed once per sign and table.
        """
        strides = np.array([self.V ** (self.order - 1 - p) for p in range(self.order)], dtype=np.int64)
        cache: dict[int, tuple] = {}

        def get(i: int) -> tuple:
            if i not in cache:
                G = nt.grams[nt.by_sign[i]].T
                mine = G == i
                cache[i] = (G, np.where(mine, 0, strides[:, None]),
                            U[:, None] * (mine * strides[:, None]).sum(axis=0)[None], nt.counts[nt.by_sign[i]])
            return cache[i]
        return get

    def anneal_heat_bath(self, nt: NgramTable, init: np.ndarray, rng: random.Random, steps: int,
                         t_start: float, t_end: float, locked: set[int] | None = None) -> tuple[np.ndarray, float]:
        """Anneal by full conditionals (a heat bath), the search used since 0.13.

        Signs are visited in random order, sweep after sweep. At each step one sign's value is
        drawn from *all* values (every unit, and word-sign if allowed) with probability in
        proportion to exp(change in score / temperature), the other signs held fixed. The score
        is the same as in ``anneal`` (language model, channel and word-sign terms), and the
        temperature falls on the same geometric schedule.

        Why: with one random value proposed per step, a sign in a syllabary of a hundred values
        is offered its right value about once in a hundred steps, and in a small corpus most of
        those offers come while other signs are still wrong. On development cases of
        syllabaries with 80 to 120 signs and under 1,000 tokens of fitting text, the
        proposal search stopped at keys reading about a sixth of the signs right, scoring far
        below the true key; the consonant-only reading, with five times fewer values, was
        searched better and fitted held-out text better, so the wrong kind of spelling was
        chosen. Nothing here depends on the script: it is how each step picks a value.

        With ``run_moves`` (0.14), every tenth step redraws a whole recurring run of signs
        instead of one sign; see ``RunMoves``.
        """
        key = init.copy()
        lock = locked or set()
        free = [i for i in range(self.S) if i not in lock]
        if not free or steps <= 0:
            return key, self.score(key, nt)
        U = np.array([self.index[u] for u in self.units], dtype=np.int64)
        row = {int(u): j for j, u in enumerate(U)}
        cnt, ends = nt.sign_counts, nt.end_counts
        tot = np.bincount(key[: self.S], weights=cnt, minlength=self.V).astype(float)
        xl_tot = _xlogx_v(tot)  # kept up to date below
        W = self.W
        n_ev = float(nt.events)
        e_w = float(ends[key[: self.S] == W].sum()) if W is not None else 0.0
        table = self.table.ravel()
        offs = self._conditional_offsets(nt, U)

        def ws_ll(cw: float, ew: float) -> float:  # see word_sign_ll; up to a constant, as in anneal
            return _xlogx(n_ev - cw) + _xlogx(ew) + _xlogx(cw - ew)

        nrng = np.random.default_rng(rng.randrange(2 ** 32))
        cur = self.score(key, nt)
        best, best_key = cur, key.copy()
        runs = RunMoves(self, nt, set(free)) if self.run_moves else None
        order: list[int] = []
        for step in range(steps):
            if not order:
                order = free[:]
                rng.shuffle(order)
            i = order.pop()
            t = t_start * (t_end / t_start) ** (step / max(1, steps - 1))
            if runs is not None and step % RUN_MOVE_EVERY == 0 and i in runs.of_sign:
                signs, options, delta = runs.conditional(runs.pick(i, nrng), key, tot, e_w)
                z = np.append(delta, 0.0) / t  # last: keep the present values
                cdf = np.exp(z - z.max()).cumsum()
                j = int(cdf.searchsorted(nrng.random() * cdf[-1], side="right"))
                if j < len(options):
                    old_values, c_run = key[signs], cnt[signs]
                    cur += float(delta[j])
                    e_w -= float(ends[signs][old_values == W].sum()) if W is not None else 0.0
                    np.subtract.at(tot, old_values, c_run)
                    np.add.at(tot, options[j], c_run)
                    xl_tot = _xlogx_v(tot)
                    key[signs] = options[j]
                    if cur > best:
                        best, best_key = cur, key.copy()
                continue
            G, stride, value_offsets, c = offs(i)
            lm_v = table.take(value_offsets + (key[G] * stride).sum(axis=0)) @ c
            old = int(key[i])
            j_old = row[old]
            ci = float(cnt[i])
            # channel term: -sum_u C_u log C_u changes for the old and the new value only
            ch = -(_xlogx(float(tot[old]) - ci) - xl_tot[old]) - (_xlogx_v(tot[U] + ci) - xl_tot[U])
            if W is not None:
                cw, ew_i = float(tot[W]), float(ends[i])
                if old == W:
                    ch += ws_ll(cw - ci, e_w - ew_i) - ws_ll(cw, e_w)
                else:
                    ch[row[W]] += ws_ll(cw + ci, e_w + ew_i) - ws_ll(cw, e_w)
            ch[j_old] = 0.0
            delta = lm_v - lm_v[j_old] + ch
            z = delta / t
            cdf = np.exp(z - z.max()).cumsum()
            j = int(cdf.searchsorted(nrng.random() * cdf[-1], side="right"))
            new = int(U[j])
            if new != old:
                cur += float(delta[j])
                if W is not None:
                    e_w += float(ends[i]) * (int(new == W) - int(old == W))
                tot[old] -= ci
                tot[new] += ci
                xl_tot[old], xl_tot[new] = _xlogx(float(tot[old])), _xlogx(float(tot[new]))
                key[i] = new
                if cur > best:
                    best, best_key = cur, key.copy()
        self.last_tracked = (key.copy(), cur)  # the running score, for tests of the incremental terms
        return best_key, self.score(best_key, nt)

    def _anneal(self, nt: NgramTable, init: np.ndarray, rng: random.Random, iters: int,
                t_start: float, t_end: float, locked: set[int] | None = None) -> tuple[np.ndarray, float]:
        if self.moves == "heat_bath":
            return self.anneal_heat_bath(nt, init, rng, max(1, int(round(iters * self.heat_bath_share))),
                                         t_start, t_end, locked)
        return self.anneal(nt, init, rng, iters, t_start, t_end, locked)

    def sign_tiers(self, nt: NgramTable) -> list[set[int]]:
        """Signs held as word-signs at each stage of a frequent-signs-first search.

        Since 0.12, when word-signs are allowed and there are more signs than the language
        has units, each restart first searches only the most frequent signs (as many as
        the language model has units), with every other sign held as a word-sign; then
        twice as many, and so on until every sign is free. Later stages start from the
        previous key at a low temperature (1/30 of the first), so the reading of the
        frequent signs is refined, not thrown away. With every sign free from the start,
        rare signs (most of them word-signs in a script with hundreds of signs) were
        given sound values early and pulled the search into readings far worse than the
        true one: on development cases of short texts without dividers, the found key
        read 13% to 62% of the sound signs right while the true key scored much better.
        Nothing here depends on the script: it is the order in which signs are searched.
        Returns one set per stage (the first for the first stage); [set()] = no stages.
        """
        k = len(self.lm.units)
        if not self.word_signs or self.S <= k:
            return [set()]
        order = [int(i) for i in np.argsort(-nt.sign_counts[: self.S], kind="stable")]
        out, size = [], k
        while size < self.S:
            out.append(set(order[size:]))
            size *= 2
        return out + [set()]

    def solve(self, dev: CipherText, restarts: int = 8, iters: int = 50000, t_start: float = 30.0,
              t_end: float = 0.1, unit_freq: dict[str, int] | None = None,
              locked: dict[str, str] | None = None, first_restart: int = 0) -> list[tuple[np.ndarray, float]]:
        """Return all restart results sorted by dev score (best first).

        Temperatures are in nats per 1000 cipher events, so the schedule behaves
        the same across corpus sizes.
        """
        nt = self.table_for(dev)
        self.fit_counts = nt.sign_counts.copy()
        self.fit_events = nt.events
        self.fit_end_counts = nt.end_counts.copy()
        scale = max(nt.events, 1.0) / 1000.0
        lock_idx = {self.sign_index[s] for s in (locked or {}) if s in self.sign_index}
        results = []
        for r in range(first_restart, first_restart + restarts):
            rng = random.Random(f"{self.seed}-restart-{r}")
            if r % 2 == 0 and unit_freq:
                init = self.frequency_key(dev, unit_freq)
                # perturb so restarts differ
                for _ in range(max(1, self.S // 4)):
                    i, j = rng.sample(range(self.S), 2) if self.S > 1 else (0, 0)
                    init[i], init[j] = init[j], init[i]
            else:
                init = self.random_key(rng)
            if locked:
                for s, u in locked.items():
                    if s in self.sign_index:
                        init[self.sign_index[s]] = self.index[u]
            tiers = self.sign_tiers(nt) if self.tiered else [set()]
            for i in tiers[0]:  # signs outside the first tier start (and stay) as word-signs
                if i not in lock_idx:
                    init[i] = self.W
            key, sc = self._anneal(nt, init, rng, iters, t_start * scale, t_end * scale, lock_idx | tiers[0])
            for held in tiers[1:]:
                key, sc = self._anneal(nt, key, rng, max(1, iters // 2), t_start * scale / 30, t_end * scale,
                                      lock_idx | held)
            results.append((key, sc))
        return sorted(results, key=lambda kv: -kv[1])


RUN_MOVE_EVERY = 10  # one step in this many redraws a run
RUN_LENGTHS = (2, 3, 4)
RUN_CACHE_BYTES = 100_000_000  # lookup tables of runs kept at a time; dropped and rebuilt beyond this
REFERENCE_RUNS = 1000  # the reference's most frequent runs of each length are the options


class RunMoves:
    """Joint moves for signs that stand together (since 0.14).

    A run of signs that recurs in the cipher (two to four signs, seen at least twice) is given
    the values of one of the reference's most frequent runs of the same length, drawn from all
    of them (and the present values) in proportion to exp(score change / temperature), the
    other signs held fixed.

    Why: the signs of a frequent word support each other. Once a frequent word is read as a wrong
    one, putting any single sign right leaves it among wrong neighbours and scores far worse, so
    moves of one sign cannot leave such a reading at low temperature. On development cases of
    syllabaries of 80 to 110 signs, most restarts ended this way: nearly all signs right, the
    three or four signs of one frequent word wrong together, hundreds of nats below the true key.
    No restart agreed with another, and the reading stayed *partial*.

    Only the cipher's own repetitions and the reference's own frequent runs are used, so nothing
    depends on the script, and null and decoy fits get the same moves.
    """

    def __init__(self, solver: SubstitutionSolver, nt: NgramTable, free: set[int]):
        self.solver, self.nt = solver, nt
        by_sign: dict[int, list] = {}
        for run, count in nt.recurring_runs(RUN_LENGTHS):
            if free.issuperset(run) and len(self._options(run)[1]):
                for i in set(run):
                    by_sign.setdefault(i, []).append((run, count - 1))
        # per sign: its runs, and the cumulated weights (repetitions) with which they are picked
        self.of_sign = {i: ([r for r, _ in v], np.cumsum([w for _, w in v])) for i, v in by_sign.items()}
        self._prepared: dict[tuple[int, ...], tuple] = {}
        self._prepared_bytes = 0

    def pick(self, sign: int, nrng: np.random.Generator) -> tuple[int, ...]:
        """A recurring run containing ``sign``, in proportion to its repetitions."""
        runs, cum = self.of_sign[sign]
        return runs[int(cum.searchsorted(nrng.random() * cum[-1], side="right"))]

    def _options(self, run: tuple[int, ...]) -> tuple[np.ndarray, np.ndarray]:
        """Distinct signs of the run, and the values each reference run would give them.

        A sign that occurs twice in the run needs the same unit in both places.
        """
        ref = self.solver.lm.frequent_runs(len(run), REFERENCE_RUNS)
        signs = sorted(set(run))
        first = [run.index(i) for i in signs]
        same = np.all([ref[:, p] == ref[:, run.index(i)] for p, i in enumerate(run)], axis=0)
        return np.array(signs), ref[same][:, first]

    def _prepare(self, run: tuple[int, ...]) -> tuple:
        if run not in self._prepared:
            signs, options = self._options(run)
            s, nt = self.solver, self.nt
            idx = np.unique(np.concatenate([nt.by_sign[i] for i in signs]))
            G = nt.grams[idx].T
            strides = np.array([s.V ** (s.order - 1 - p) for p in range(s.order)], dtype=np.int64)[:, None]
            others = np.where(np.isin(G, signs), 0, strides)
            per_sign = np.array([((G == i) * strides).sum(axis=0) for i in signs])
            offsets = options @ per_sign
            if self._prepared_bytes + offsets.nbytes > RUN_CACHE_BYTES:
                self._prepared.clear()
                self._prepared_bytes = 0
            self._prepared_bytes += offsets.nbytes
            self._prepared[run] = (signs, options, G, others, per_sign, offsets, nt.counts[idx])
        return self._prepared[run]

    def conditional(self, run: tuple[int, ...], key: np.ndarray, tot: np.ndarray,
                    e_w: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """The run's signs, the options for their values, and the score change of each option.

        ``tot`` holds the tokens per value and ``e_w`` the word-signs at unit ends, under ``key``.
        """
        s, nt = self.solver, self.nt
        signs, options, G, others, per_sign, option_offsets, c = self._prepare(run)
        table = s.table.ravel()
        old, cnt = key[signs], nt.sign_counts[signs]
        base = (key[G] * others).sum(axis=0)
        delta = table.take(option_offsets + base) @ c - table.take(old @ per_sign + base) @ c
        rest = tot.copy()  # tokens per value without the run's signs
        np.subtract.at(rest, old, cnt)

        def channel(values: np.ndarray) -> np.ndarray:  # -sum_u C_u log C_u, less that of the rest
            same = values[:, :, None] == values[:, None, :]
            added = rest[values] + same @ cnt
            return -((_xlogx_v(added) - _xlogx_v(rest[values])) / same.sum(axis=2)).sum(axis=1)

        delta += channel(options) - channel(old[None])
        if s.W is not None and (old == s.W).any():
            n, cw, ew = float(nt.events), float(tot[s.W]), float(nt.end_counts[signs][old == s.W].sum())
            ll = lambda w, e: _xlogx(n - w) + _xlogx(e) + _xlogx(w - e)  # see word_sign_ll
            delta += ll(float(rest[s.W]), e_w - ew) - ll(cw, e_w)
        return signs, options, delta


def sign_margins(solver: SubstitutionSolver, key: np.ndarray, nt: NgramTable,
                 top_k: int = 3, swaps: bool = True) -> dict[str, dict]:
    """Per-sign log-likelihood margin of the assigned value over its best alternative.

    Alternatives are (a) giving the sign any other value with all other signs
    fixed and (b) exchanging its value with any other sign's value. A small
    margin means the data barely prefer the assignment: the sign is
    underdetermined. Longer permutation cycles are not checked, so a large
    margin is necessary but not sufficient for a sign to be determined.
    Margins are log-likelihood ratios in nats on the fitting data, not
    probabilities.
    """
    out: dict[str, dict] = {}
    U = [solver.index[u] for u in solver.units]
    k = key.copy()
    held_out = solver.fit_counts is not None and not np.array_equal(nt.sign_counts, solver.fit_counts)
    fit = solver.fit_counts if held_out else None

    def local(idx):
        return (float((nt.counts[idx] * solver._lp(k, nt.grams[idx])).sum()) + solver.channel_ll(k, nt, fit)
                + solver.word_sign_ll(k, nt, fit))

    swap_deficit = np.full((solver.S, solver.S), np.inf)
    if swaps:
        for i in range(solver.S):
            for j in range(i + 1, solver.S):
                if k[i] == k[j]:
                    continue
                idx = np.union1d(nt.by_sign[i], nt.by_sign[j])
                before = local(idx)
                k[i], k[j] = k[j], k[i]
                after = local(idx)
                k[i], k[j] = k[j], k[i]
                swap_deficit[i, j] = swap_deficit[j, i] = before - after
    for i, s in enumerate(solver.signs):
        idx = nt.by_sign[i]
        orig = k[i]
        cur = local(idx)
        alts = []
        for u in U:
            if u == orig:
                continue
            k[i] = u
            alts.append((solver.symbols[u], cur - local(idx), "reassign"))
        k[i] = orig
        if swaps and solver.S > 1:
            j = int(np.argmin(swap_deficit[i]))
            if np.isfinite(swap_deficit[i, j]):
                alts.append((solver.symbols[k[j]], float(swap_deficit[i, j]), f"swap with {solver.signs[j]}"))
        alts.sort(key=lambda a: a[1])
        out[s] = {"value": solver.symbols[orig], "margin": alts[0][1] if alts else float("inf"),
                  "alternatives": [{"value": v, "deficit": d, "move": m} for v, d, m in alts[:top_k]],
                  "occurrences": int(sum(nt.counts[j] for j in idx))}
    return out


def converged(results: list[tuple[np.ndarray, float]], events: float, tol: float = 0.005,
              min_nats: float = 0.0) -> list[tuple[np.ndarray, float]]:
    """Restarts whose dev score per event is within ``tol`` nats of the best, or whose total
    score is within ``min_nats``.

    The second bound (since 0.14) matters for small corpora: with 400 events, 0.005 nats per
    event are 2 nats in all, less than the evidence asked for a single sign value (3 nats), so
    keys that the data cannot tell apart were counted as failed searches.

    Restarts outside this set failed to search well; their disagreement says
    nothing about the evidence. Disagreement *within* the set is genuine
    underdetermination.
    """
    best = results[0][1]
    return [r for r in results if best - r[1] <= max(tol * max(events, 1.0), min_nats)]


def stability(results: list[tuple[np.ndarray, float]], n_signs: int, top: int | None = None) -> np.ndarray:
    """Per-sign share of the given restarts that agree with the first (best) one."""
    sel = results[:top] if top else results
    best = sel[0][0]
    agree = np.zeros(n_signs)
    for key, _ in sel:
        agree += key[:n_signs] == best[:n_signs]
    return agree / len(sel)


def to_hypothesis(solver: SubstitutionSolver, key: np.ndarray, scores: dict[str, float],
                  stab: np.ndarray | None, script_type: str, hid: str) -> Hypothesis:
    kd = solver.key_dict(key)
    used = len(set(kd.values()))
    h = Hypothesis(
        hypothesis_id=hid,
        script_type=script_type,
        language="reference_language",
        sign_values={s: [u] for s, u in kd.items()},
        assumptions=[
            f"script uses the '{script_type}' spelling convention",
            ("each sign has exactly one value: a sound unit or 'word-sign' (a whole word, no sound value); "
             "no polyvalence or determinatives") if solver.word_signs else
            "each sign has exactly one value (no polyvalence, logograms or determinatives)",
            "the cipher text is in the reference language",
            "reading order as stored",
        ],
        scores=scores,
        score_definitions={
            "dev_ll_per_event": "(LM log-likelihood of decoded text + log P(signs | units)) on dev cipher, divided by the number of LM n-gram events",
            "val_ll_per_event": "same, on held-out validation cipher, key fitted on dev only",
        },
        complexity={"signs": solver.S, "distinct_values_used": used},
        sign_stability={s: float(stab[i]) for i, s in enumerate(solver.signs)} if stab is not None else {},
    )
    if "val_ll_per_event" in scores:
        h.evidence.append(Evidence(kind="statistical_inference",
                                   statement="held-out likelihood under reference LM",
                                   supports=True, metric="val_ll_per_event",
                                   value=scores["val_ll_per_event"], data_split="val"))
    return h
