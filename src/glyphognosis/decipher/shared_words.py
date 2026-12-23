"""Do the words of the reference occur in the cipher, as it is read? (since 0.18)

The reading test of 0.8 (``reading_adds_information`` in ``experiments.solver_phase``) asks whether
a reading predicts held-out text better than a model of the signs. It takes the reference for the
cipher's own language: every occurrence of a word that a relative has replaced counts against the
reading, and only the held-out part of the cipher is used. Readings that were entirely right were
refused for that reason.

Here the reading is tested in the terms of ``related.py``. Every text of the cipher is held out
once: the cipher is read ``folds`` times from scratch without a share of its texts, and those texts
are then predicted twice, with the same key and the same lexicon of the other texts.

* *With the reference's words*: a word not met before is one of the reference's words, or a new word
  that merely sounds like them.
* *With its sound patterns only*: every word not met before is such a new word.

The first is better only if held-out words, read with a key fitted without them, turn out to be words
that the reference has. A wrong key gives strings that may sound right but are not its words, however
well it groups the signs. A word met before is predicted alike by both, so a replaced word counts
once, however frequent it is. How many words are new is not known, so the first model is averaged
over all rates of new words. The outcome is a log-probability ratio in nats: of texts that hold none
of the reference's words, at most one in e^x would reach x if the second model were true.
"""

from __future__ import annotations

import math
import random
from collections import Counter
from dataclasses import dataclass
from typing import Callable, Collection, Sequence

import numpy as np
from scipy.special import logsumexp

from .related import LEXICON_GRID, Chain, LexiconSampler, _coin_one, _start_keys, _words_once
from .substitution import SubstitutionSolver
from .word_model import NEW_WORD_GRID, WordModel

RATES = tuple(r for r in NEW_WORD_GRID if r < 1.0)
MIN_TEXTS = 20  # with fewer texts nothing is tested

Signs = tuple[int, ...]


class _Lexicon:
    """The words met so far and their counts; a word not met before is drawn from ``base``."""

    def __init__(self, words: Counter, base: Callable[[Signs], float]):
        self.base, self.counts, self.n = base, Counter(words), sum(words.values())
        self._new: dict[Signs, float] = {}
        lb = {p: base(p) for p in words}

        def fit(size: float) -> float:
            return (math.lgamma(size) - math.lgamma(size + self.n)
                    + sum(_coin_one(math.log(size) + lb[p], c) for p, c in words.items()))
        self.size = max(LEXICON_GRID, key=fit)

    def probability(self, p: Signs) -> float:
        if p not in self._new:
            self._new[p] = self.size * math.exp(self.base(p))
        return (self.counts.get(p, 0) + self._new[p]) / (self.n + self.size)

    def add(self, p: Signs) -> None:
        self.counts[p] += 1
        self.n += 1


def _text_probability(lexicon: _Lexicon, p: Signs, model: WordModel) -> tuple[float, list[Signs]]:
    """log P(text), summed over every way to cut it into words, and its most probable words."""
    if model.dividers:
        return math.log(max(lexicon.probability(p), 1e-300)), [p]
    n, go, longest, scale = len(p), math.exp(model.log_go), model.max_len + 2, float(model.U)
    total, best, back = [1.0] + [0.0] * n, [1.0] + [0.0] * n, [0] * (n + 1)
    for e in range(1, n + 1):
        power = 1.0  # keeps long texts from underflowing
        for s in range(e - 1, max(-1, e - longest - 1), -1):
            power *= scale
            q = lexicon.probability(p[s:e]) * power * (go if s else 1.0)
            total[e] += total[s] * q
            if best[s] * q > best[e]:
                best[e], back[e] = best[s] * q, s
    words, e = [], n
    while e:
        words.append(p[back[e]:e])
        e = back[e]
    return math.log(max(total[n], 1e-300)) - n * math.log(scale) + model.log_stop, words[::-1]


def _stretches(units: Sequence[Sequence[str | None]], index: dict[str, int], known: set[int],
               dividers: bool) -> list[Signs]:
    """Held-out texts as signs that the key gives a value. A word with any other sign is left out;
    a text without word dividers is cut there."""
    out: list[Signs] = []
    for u in units:
        ids = [index.get(s) if s is not None else None for s in u]
        ids = [i if i in known else None for i in ids]
        if dividers and None in ids:
            continue
        piece: list[int] = []
        for i in ids + [None]:
            if i is not None:
                piece.append(i)
            elif piece:
                out.append(tuple(piece))
                piece = []
    return out


def _held_out(sampler: LexiconSampler, chain: Chain, model: WordModel, texts: Sequence[Signs]) -> np.ndarray:
    """log P of all ``texts`` in turn, for every rate of new words in ``RATES`` and then for rate 1."""
    key, words = chain.key, Counter(dict(chain.words))
    sampler.set_words(words)
    size, tokens, _ = sampler._state(key)
    value = key[: sampler.S]
    # a sign's share of its value, as in LexiconSampler.evidence
    share = np.log(sampler.count + 1) - np.log(np.maximum(tokens[value] + size[value], 1.0))
    W = sampler.W
    g = (tokens[W] + 1) / (sampler.n_events + 2) if W is not None else 0.0
    spelled: dict[Signs, tuple[tuple[int, ...], float]] = {}

    def base(rate: float) -> Callable[[Signs], float]:
        def f(p: Signs) -> float:
            if p not in spelled:
                v = tuple(int(key[i]) for i in p)
                signs = float(sum(share[i] for i in p))
                if W is not None:
                    k = v.count(W)
                    signs += k * math.log(g) + (len(v) + 1 - k) * math.log1p(-g)
                spelled[p] = v, signs
            v, signs = spelled[p]
            sampler.size, sampler.rate = 1.0, rate
            return sampler.log_weight(v) + signs
        return f

    lexicons = [_Lexicon(words, base(r)) for r in (*RATES, 1.0)]
    middle = min(range(len(RATES)), key=lambda j: abs(RATES[j] - chain.rate))
    out = np.zeros(len(lexicons))
    for p in texts:
        scored = [_text_probability(x, p, model) for x in lexicons]
        out += [lp for lp, _ in scored]
        for w in scored[middle][1]:  # both models have met the same words
            for x in lexicons:
                x.add(w)
    return out


@dataclass
class SharedWords:
    nats: float  # log P(held-out texts | the reference's words) - log P(... | its sound patterns only)
    by_fold: list[float]
    texts: int
    applicable: bool = True

    def to_dict(self) -> dict:
        return {"applicable": self.applicable, "nats": self.nats, "by_fold": self.by_fold, "texts": self.texts,
                "definition": "log-probability ratio of held-out texts, each read with a key fitted without them: "
                              "with the reference's words, averaged over the rates of new words, against new words "
                              "with the reference's sound patterns only"}


def shared_words(solver: SubstitutionSolver, units: Sequence[Sequence[str | None]],
                 texts: Sequence[Sequence[Sequence[str]]], params: dict, seed: int = 0,
                 vowels: Collection[str] = (), folds: int = 4, starts: int = 4) -> SharedWords:
    """How much more probable held-out texts are if the reference's words occur in them.

    ``units`` are the cipher's texts (words, with word dividers), ``texts`` the reference in the
    spelling chosen. No key fitted before is used, since it has seen the held-out texts.
    """
    dividers = params["use_dividers"]
    units = [u for u in units if any(s is not None for s in u)]
    if len(units) < MIN_TEXTS:
        return SharedWords(0.0, [], 0, applicable=False)
    order = list(range(len(units)))
    random.Random(f"folds-{seed}").shuffle(order)
    model = WordModel(texts, solver.lm.units, dividers, order=params["lm_order"])
    unit_freq, word_lm = _words_once(texts, solver.lm.units, params)
    total, by_fold, n = np.zeros(len(RATES) + 1), [], 0

    def ratio(ll: np.ndarray) -> float:
        return float(logsumexp(ll[:-1]) - math.log(len(RATES)) - ll[-1])

    for k in range(folds):
        held = set(order[k::folds])
        train = [u for i, u in enumerate(units) if i not in held]
        keys = _start_keys(solver, {tuple(u) for u in train}, word_lm if dividers else solver.lm, unit_freq, params,
                           seed * 100 + k, starts)
        sampler = LexiconSampler(solver, train, model, dividers, keys[0][: solver.S] == solver.W, vowels)
        chains = [sampler.sample(x, random.Random(f"{seed * 100 + k}-{j}"), 50, 35, 4.0) for j, x in enumerate(keys)]
        best = max(chains, key=lambda c: c.score)
        known = {i for p, _ in best.words for i in p}
        held_texts = _stretches([units[i] for i in sorted(held)], solver.sign_index, known, dividers)
        ll = _held_out(sampler, best, model, held_texts)
        total += ll
        n += len(held_texts)
        by_fold.append(ratio(ll))
    return SharedWords(ratio(total), by_fold, n)
