"""Surrogate corpora and baseline comparison.

A statistic on its own says little. Each surrogate below destroys a specific kind
of structure while preserving others, so a real-vs-surrogate comparison tells
you *which* structure the statistic is detecting:

* ``shuffle_within``  keeps each inscription's sign multiset and length; destroys order.
* ``shuffle_global``  keeps overall frequencies and lengths; destroys order and
  per-inscription composition.
* ``iid_unigram``     samples i.i.d. from the corpus unigram distribution.
* ``iid_uniform``     samples i.i.d. uniformly over the observed inventory.
* ``chain1``         samples from the fitted first-order chain (keeps bigram
  structure, destroys longer-range structure). Run lengths are kept.
* ``chain1_edges``   a first-order chain that includes start and end states,
  sampled until it ends: keeps bigram structure *and* what happens at the
  edges of each run (which signs start and end, typical run length).
  Run lengths become random.

Caution: first-order statistics such as conditional entropy can fall in the
same range for non-linguistic symbol systems as for writing. Matching a
language baseline is necessary, not sufficient (see the negative controls in
``synth.script.control_corpus``).
"""

from __future__ import annotations

import random
from collections import Counter
from typing import Callable

import numpy as np

from .core import Seqs, ngram_counts, runs, unigram_counts

SURROGATES = ("shuffle_within", "shuffle_global", "iid_unigram", "iid_uniform", "chain1", "chain1_edges")

_START, _END = "\x00start", "\x00end"


def _mask(seq, values):
    """Reinsert gaps at their original positions."""
    it = iter(values)
    return [None if s is None else next(it) for s in seq]


def surrogate(seqs: Seqs, kind: str, rng: random.Random) -> list[list[str | None]]:
    if kind == "shuffle_within":
        out = []
        for seq in seqs:
            vals = [s for s in seq if s is not None]
            rng.shuffle(vals)
            out.append(_mask(seq, vals))
        return out
    if kind == "shuffle_global":
        pool = [s for seq in seqs for s in seq if s is not None]
        rng.shuffle(pool)
        it = iter(pool)
        return [[None if s is None else next(it) for s in seq] for seq in seqs]
    uni = unigram_counts(seqs)
    signs = sorted(uni)
    if kind == "iid_unigram":
        weights = [uni[s] for s in signs]
        return [_mask(seq, rng.choices(signs, weights, k=sum(s is not None for s in seq))) for seq in seqs]
    if kind == "iid_uniform":
        return [_mask(seq, rng.choices(signs, k=sum(s is not None for s in seq))) for seq in seqs]
    if kind == "chain1":
        bi = ngram_counts(seqs, 2)
        nxt: dict[str, tuple[list[str], list[int]]] = {}
        tmp: dict[str, Counter] = {}
        for (a, b), c in bi.items():
            tmp.setdefault(a, Counter())[b] += c
        for a, cnt in tmp.items():
            ks = sorted(cnt)
            nxt[a] = (ks, [cnt[k] for k in ks])
        starts = Counter()
        for seq in seqs:
            for i, s in enumerate(seq):
                if s is not None and (i == 0 or seq[i - 1] is None):
                    starts[s] += 1
        sk = sorted(starts)
        sw = [starts[k] for k in sk]
        uw = [uni[s] for s in signs]
        out = []
        for seq in seqs:
            new: list[str | None] = []
            prev: str | None = None
            for s in seq:
                if s is None:
                    new.append(None)
                    prev = None
                    continue
                if prev is None:
                    cur = rng.choices(sk, sw)[0]
                elif prev in nxt:
                    cur = rng.choices(*nxt[prev])[0]
                else:
                    cur = rng.choices(signs, uw)[0]
                new.append(cur)
                prev = cur
            out.append(new)
        return out
    if kind == "chain1_edges":
        trans: dict[str, Counter] = {}
        for seq in seqs:
            for run in runs([seq]):
                path = [_START, *run, _END]
                for a, b in zip(path, path[1:]):
                    trans.setdefault(a, Counter())[b] += 1
        table = {a: (sorted(c), [c[k] for k in sorted(c)]) for a, c in trans.items()}
        max_len = 4 * max((len(r) for seq in seqs for r in runs([seq])), default=1)
        out = []
        for seq in seqs:
            new: list[str | None] = []
            for r_i, _ in enumerate(runs([seq])):
                if r_i:
                    new.append(None)
                cur, n = _START, 0
                while n < max_len:
                    cur = rng.choices(*table[cur])[0]
                    if cur == _END:
                        break
                    new.append(cur)
                    n += 1
            out.append(new)
        return out
    raise ValueError(f"unknown surrogate {kind!r}; choose from {SURROGATES}")


def compare_to_baselines(seqs: Seqs, stat: Callable[[Seqs], float], kinds=SURROGATES, n: int = 200,
                         seed: int = 0) -> dict[str, dict]:
    """Empirical comparison of ``stat`` against surrogate distributions.

    Returns, per surrogate: observed value, surrogate mean/sd, z-score, and a
    two-sided empirical p-value with the +1 correction (never exactly 0).
    No multiple-comparison correction is applied here; callers comparing many
    statistics must correct themselves (see ``stepdown_adjust``).
    """
    observed = stat(seqs)
    out: dict[str, dict] = {}
    for k_i, kind in enumerate(kinds):
        rng = random.Random(seed * 1000 + k_i)
        vals = np.array([stat(surrogate(seqs, kind, rng)) for _ in range(n)])
        mu, sd = float(vals.mean()), float(vals.std(ddof=1)) if n > 1 else 0.0
        ge = int((vals >= observed).sum())
        le = int((vals <= observed).sum())
        p = min(1.0, 2 * (min(ge, le) + 1) / (n + 1))
        out[kind] = {
            "observed": observed,
            "surrogate_mean": mu,
            "surrogate_sd": sd,
            "z": (observed - mu) / sd if sd > 0 else float("nan"),
            "p_two_sided": p,
            "n_surrogates": n,
        }
    return out


def stepdown_adjust(pvalues: dict[str, float]) -> dict[str, float]:
    """Step-down family-wise adjusted p-values (sorted p_i times remaining count, made monotone)."""
    items = sorted(pvalues.items(), key=lambda kv: kv[1])
    m = len(items)
    adj: dict[str, float] = {}
    running = 0.0
    for i, (k, p) in enumerate(items):
        running = max(running, min(1.0, (m - i) * p))
        adj[k] = running
    return adj
