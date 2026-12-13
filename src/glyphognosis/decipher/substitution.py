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
        n_signs = boundary + 1
        self.by_sign: list[np.ndarray] = [np.nonzero((self.grams == s).any(axis=1))[0] for s in range(n_signs)]


class SubstitutionSolver:
    def __init__(self, lm: NgramLM, sign_inventory: Sequence[str], seed: int = 0, channel: bool = True):
        self.lm = lm
        # channel=True scores log P(cipher) = log P(plain) + log P(signs | units), where
        # P(sign | unit) is the share of the unit's tokens written with that sign. Without
        # the channel term, many-to-one keys can collapse every sign onto a few units whose
        # strings the language model finds highly predictable ("bububu..."), which can score
        # better than the true key.
        self.channel = channel
        self.fit_counts: np.ndarray | None = None
        self.signs = list(sign_inventory)
        self.sign_index = {s: i for i, s in enumerate(self.signs)}
        self.S = len(self.signs)  # boundary pseudo-sign index
        self.seed = seed
        self.order = lm.order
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
            tot = np.bincount(k, weights=c_eval, minlength=self.lm.V)
            nz = c_eval > 0
            return float((c_eval[nz] * np.log(c_eval[nz])).sum() - (tot[tot > 0] * np.log(tot[tot > 0])).sum())
        n_u = np.bincount(k, minlength=self.lm.V)
        tot = np.bincount(k, weights=fit_counts, minlength=self.lm.V)
        p = (fit_counts + smoothing) / (tot[k] + smoothing * n_u[k])
        return float((c_eval * np.log(p)).sum())

    def score(self, key: np.ndarray, nt: NgramTable, held_out: bool = False) -> float:
        lm_part = float((nt.counts * self._lp(key, nt.grams)).sum()) if len(nt.counts) else 0.0
        fit = self.fit_counts if held_out else None
        if held_out and fit is None:
            raise ValueError("held-out scoring needs fit_counts; call solve() or set fit_counts first")
        return lm_part + self.channel_ll(key, nt, fit)

    def key_array(self, mapping: dict[str, str]) -> np.ndarray:
        k = np.full(self.S + 1, self.lm.B, dtype=np.int64)
        for s, u in mapping.items():
            if s in self.sign_index:
                k[self.sign_index[s]] = self.lm.index[u]
        return k

    def key_dict(self, key: np.ndarray) -> dict[str, str]:
        return {s: self.lm.symbols[key[i]] for i, s in enumerate(self.signs)}

    def table_for(self, cipher: CipherText) -> NgramTable:
        return NgramTable(cipher, self.sign_index, self.S, self.order)

    # ------------------------------------------------------------------
    def frequency_key(self, cipher: CipherText, unit_freq: dict[str, int]) -> np.ndarray:
        """Baseline: match the sign frequency ranking to the unit frequency ranking."""
        sf = Counter(s for u in cipher.units for s in u if s is not None)
        signs_ranked = sorted(self.signs, key=lambda s: (-sf.get(s, 0), s))
        units_ranked = sorted(self.lm.units, key=lambda u: (-unit_freq.get(u, 0), u))
        key = np.full(self.S + 1, self.lm.B, dtype=np.int64)
        for r, s in enumerate(signs_ranked):
            key[self.sign_index[s]] = self.lm.index[units_ranked[min(r, len(units_ranked) - 1)]]
        return key

    def random_key(self, rng: random.Random) -> np.ndarray:
        key = np.full(self.S + 1, self.lm.B, dtype=np.int64)
        for i in range(self.S):
            key[i] = self.lm.index[rng.choice(self.lm.units)]
        return key

    def anneal(self, nt: NgramTable, init: np.ndarray, rng: random.Random, iters: int,
               t_start: float, t_end: float, locked: set[int] | None = None) -> tuple[np.ndarray, float]:
        key = init.copy()
        free = [i for i in range(self.S) if not locked or i not in locked]
        if not free:
            return key, self.score(key, nt)
        U = [self.lm.index[u] for u in self.lm.units]
        cur = self.score(key, nt)
        # Incremental channel term: it depends on unit totals C_u only, via -C_u log C_u.
        cnt = nt.sign_counts
        tot = np.bincount(key[: self.S], weights=cnt, minlength=self.lm.V) if self.channel else None
        xlogx = lambda x: x * math.log(x) if x > 0 else 0.0

        def ch_delta(changes: dict[int, float]) -> float:
            if not self.channel:
                return 0.0
            return -sum(xlogx(tot[u] + d) - xlogx(tot[u]) for u, d in changes.items())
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
                delta = after - before + ch_delta(chg)
                if delta >= 0 or rng.random() < math.exp(delta / t):
                    cur += delta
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
                delta = after - before + ch_delta({a: d_ab, b: -d_ab})
                if delta >= 0 or rng.random() < math.exp(delta / t):
                    cur += delta
                    if self.channel:
                        tot[a] += d_ab
                        tot[b] -= d_ab
                else:
                    key[i], key[j] = key[j], key[i]
            if cur > best:
                best, best_key = cur, key.copy()
        return best_key, self.score(best_key, nt)

    def solve(self, dev: CipherText, restarts: int = 8, iters: int = 50000, t_start: float = 30.0,
              t_end: float = 0.1, unit_freq: dict[str, int] | None = None,
              locked: dict[str, str] | None = None, first_restart: int = 0) -> list[tuple[np.ndarray, float]]:
        """Return all restart results sorted by dev score (best first).

        Temperatures are in nats per 1000 cipher events, so the schedule behaves
        the same across corpus sizes.
        """
        nt = self.table_for(dev)
        self.fit_counts = nt.sign_counts.copy()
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
                        init[self.sign_index[s]] = self.lm.index[u]
            key, sc = self.anneal(nt, init, rng, iters, t_start * scale, t_end * scale, lock_idx)
            results.append((key, sc))
        return sorted(results, key=lambda kv: -kv[1])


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
    U = [solver.lm.index[u] for u in solver.lm.units]
    k = key.copy()
    held_out = solver.fit_counts is not None and not np.array_equal(nt.sign_counts, solver.fit_counts)
    fit = solver.fit_counts if held_out else None

    def local(idx):
        return float((nt.counts[idx] * solver._lp(k, nt.grams[idx])).sum()) + solver.channel_ll(k, nt, fit)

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
            alts.append((solver.lm.symbols[u], cur - local(idx), "reassign"))
        k[i] = orig
        if swaps and solver.S > 1:
            j = int(np.argmin(swap_deficit[i]))
            if np.isfinite(swap_deficit[i, j]):
                alts.append((solver.lm.symbols[k[j]], float(swap_deficit[i, j]), f"swap with {solver.signs[j]}"))
        alts.sort(key=lambda a: a[1])
        out[s] = {"value": solver.lm.symbols[orig], "margin": alts[0][1] if alts else float("inf"),
                  "alternatives": [{"value": v, "deficit": d, "move": m} for v, d, m in alts[:top_k]],
                  "occurrences": int(sum(nt.counts[j] for j in idx))}
    return out


def converged(results: list[tuple[np.ndarray, float]], events: float, tol: float = 0.005) -> list[tuple[np.ndarray, float]]:
    """Restarts whose dev score per event is within ``tol`` nats of the best.

    Restarts outside this set failed to search well; their disagreement says
    nothing about the evidence. Disagreement *within* the set is genuine
    underdetermination.
    """
    best = results[0][1]
    return [r for r in results if (best - r[1]) / max(events, 1.0) <= tol]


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
